import argparse
import lzma
import os
import pickle
import sys
from typing import Optional
import urllib.request

import numpy as np
import numpy.typing as npt
import scipy.ndimage
import sklearn
import sklearn.model_selection
import sklearn.neural_network

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--predict", default=None, type=str, help="Path to the dataset to predict")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--seed", default=42, type=int, help="Random seed")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--model_path", default="miniaturization.model", type=str, help="Model path")
parser.add_argument("--validate", default=False, action="store_true", help="Split 10% dev set for local evaluation")
parser.add_argument("--ensemble_size", default=5, type=int, help="Number of teacher models in the ensemble")
parser.add_argument("--augment_copies", default=3, type=int, help="Number of augmented copies for distillation")


class Dataset:
    """MNIST Dataset.

    The train set contains 60000 images of handwritten digits. The data
    contain 28*28=784 values in the range 0-255, the targets are numbers 0-9.
    """
    def __init__(self,
                 name="mnist.train.npz",
                 data_size=None,
                 url="https://ufal.mff.cuni.cz/~courses/npfl129/2627/datasets/"):
        if not os.path.exists(name):
            print("Downloading dataset {}...".format(name), file=sys.stderr)
            urllib.request.urlretrieve(url + name, filename="{}.tmp".format(name))
            os.rename("{}.tmp".format(name), name)

        # Load the dataset, i.e., `data` and optionally `target`.
        dataset = np.load(name)
        for key, value in dataset.items():
            setattr(self, key, value[:data_size])
        self.data = self.data.reshape([-1, 28 * 28]).astype(float)


class MLPFullDistributionClassifier(sklearn.neural_network.MLPClassifier):
    class FullDistributionLabels:
        y_type_ = "multiclass"

        def fit(self, y):
            return self

        def transform(self, y):
            return y

        def inverse_transform(self, y):
            return np.argmax(y, axis=-1)

    def _validate_input(self, X, y, incremental, reset):
        X, y = sklearn.utils.validation.validate_data(
            self, X, y, multi_output=True, dtype=(np.float64, np.float32), reset=reset)
        if (not hasattr(self, "classes_")) or (not self.warm_start and not incremental):
            self._label_binarizer = self.FullDistributionLabels()
            self.classes_ = np.arange(y.shape[1])
        return X, y


def augment_images(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random small affine transformations (rotation, scale, shift) to MNIST images."""
    n_samples = images.shape[0]
    imgs_2d = images.reshape(n_samples, 28, 28)
    augmented = np.empty_like(imgs_2d)

    angles = rng.uniform(-12.0, 12.0, size=n_samples) * (np.pi / 180.0)
    scales = rng.uniform(0.92, 1.08, size=n_samples)
    shifts_y = rng.uniform(-1.5, 1.5, size=n_samples)
    shifts_x = rng.uniform(-1.5, 1.5, size=n_samples)

    center = np.array([13.5, 13.5])

    for i in range(n_samples):
        c, s = np.cos(angles[i]) / scales[i], np.sin(angles[i]) / scales[i]
        matrix = np.array([[c, -s], [s, c]])
        offset = center - matrix @ center + np.array([shifts_y[i], shifts_x[i]])
        augmented[i] = scipy.ndimage.affine_transform(
            imgs_2d[i], matrix, offset=offset, order=1, mode="constant", cval=0.0
        )

    return np.clip(augmented.reshape(n_samples, 784), 0.0, 1.0)


def compress_mlp(mlp: sklearn.neural_network.MLPClassifier) -> sklearn.neural_network.MLPClassifier:
    """Strip optimizer state and cast weights to float16 for compact serialization."""
    mlp._optimizer = mlp._best_coefs = mlp._best_intercepts = None
    mlp.coefs_ = [c.astype(np.float16) for c in mlp.coefs_]
    mlp.intercepts_ = [b.astype(np.float16) for b in mlp.intercepts_]
    return mlp


def main(args: argparse.Namespace) -> Optional[npt.ArrayLike]:
    if args.predict is None:
        rng = np.random.default_rng(args.seed)
        train = Dataset()

        if args.validate and not args.recodex:
            x_train, x_dev, y_train, y_dev = sklearn.model_selection.train_test_split(
                train.data, train.target, test_size=0.1, random_state=args.seed, stratify=train.target
            )
            np.savez("mnist.dev.npz", data=x_dev, target=y_dev)
            x_dev = x_dev / 255.0
        else:
            x_train, y_train = train.data, train.target
            x_dev, y_dev = None, None

        x_train = x_train / 255.0

        # 1. Train an ensemble of teacher MLPs on original + augmented data
        teachers: list[sklearn.neural_network.MLPClassifier] = []
        for i in range(args.ensemble_size):
            print(f"Training teacher {i + 1}/{args.ensemble_size}...", file=sys.stderr)
            x_aug = augment_images(x_train, rng)
            x_teacher = np.concatenate([x_train, x_aug], axis=0)
            y_teacher = np.concatenate([y_train, y_train], axis=0)

            teacher = sklearn.neural_network.MLPClassifier(
                hidden_layer_sizes=(512, 256),
                alpha=1e-4,
                batch_size=128,
                learning_rate_init=1e-3,
                max_iter=35,
                n_iter_no_change=8,
                random_state=args.seed + i,
                verbose=True
            )
            teacher.fit(x_teacher, y_teacher)
            teachers.append(teacher)

        if x_dev is not None and y_dev is not None:
            dev_probs = np.mean([t.predict_proba(x_dev) for t in teachers], axis=0)
            ens_acc = np.mean(np.argmax(dev_probs, axis=1) == y_dev) * 100
            print(f"Teacher ensemble dev accuracy: {ens_acc:.2f}%", file=sys.stderr)

        # 2. Prepare distillation dataset (original + multiple augmented copies)
        print("Generating soft targets for knowledge distillation...", file=sys.stderr)
        distill_parts = [x_train] + [augment_images(x_train, rng) for _ in range(args.augment_copies)]
        x_distill = np.concatenate(distill_parts, axis=0)

        # Compute averaged probability distribution p_teacher(y | x) in batches to save RAM
        soft_targets = np.zeros((x_distill.shape[0], 10), dtype=np.float32)
        for teacher in teachers:
            soft_targets += teacher.predict_proba(x_distill).astype(np.float32)
        soft_targets /= len(teachers)

        # 3. Train a single student model on the ensemble's soft targets
        print("Training distilled student model...", file=sys.stderr)
        student = MLPFullDistributionClassifier(
            hidden_layer_sizes=(512, 256),
            alpha=1e-4,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=40,
            n_iter_no_change=8,
            verbose=True,
            random_state=args.seed,
        )
        student.fit(x_distill, soft_targets)

        model = compress_mlp(student)

        if x_dev is not None and y_dev is not None:
            student_acc = np.mean(model.predict(x_dev) == y_dev) * 100
            print(f"Distilled student (float16) dev accuracy: {student_acc:.2f}%", file=sys.stderr)

        # Serialize the model.
        with lzma.open(args.model_path, "wb") as model_file:
            pickle.dump(model, model_file)

    else:
        # Use the model and return test set predictions.
        test = Dataset(args.predict)

        with lzma.open(args.model_path, "rb") as model_file:
            model = pickle.load(model_file)

        scaled_data = test.data / 255.0
        predictions = model.predict(scaled_data)

        if not args.recodex and hasattr(test, "target"):
            accuracy = np.mean(predictions == test.target) * 100
            print(f"Accuracy: {accuracy:.2f}%", file=sys.stderr)

        return predictions


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
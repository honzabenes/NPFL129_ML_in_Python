
import argparse

import numpy as np
import sklearn.datasets
import sklearn.metrics
import sklearn.model_selection

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--bagging", default=False, action="store_true", help="Perform bagging")
parser.add_argument("--dataset", default="wine", type=str, help="Dataset to use")
parser.add_argument("--feature_subsampling", default=1.0, type=float, help="What fraction of features to subsample")
parser.add_argument("--max_depth", default=None, type=int, help="Maximum decision tree depth")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--seed", default=73, type=int, help="Random seed")
parser.add_argument("--test_size", default=0.25, type=lambda x: int(x) if x.isdigit() else float(x), help="Test size")
parser.add_argument("--trees", default=1, type=int, help="Number of trees in the forest")
# If you add more arguments, ReCodEx will keep them with your default values.


def main(args: argparse.Namespace) -> tuple[float, float]:
    # Use the given dataset.
    data, target = getattr(sklearn.datasets, "load_{}".format(args.dataset))(return_X_y=True)

    # Split the data randomly to train and test using `sklearn.model_selection.train_test_split`,
    # with `test_size=args.test_size` and `random_state=args.seed`.
    train_data, test_data, train_target, test_target = sklearn.model_selection.train_test_split(
        data, target, test_size=args.test_size, random_state=args.seed)

    # Create random generators.
    generator_feature_subsampling = np.random.RandomState(args.seed)
    def subsample_features(number_of_features: int) -> np.ndarray:
        return np.sort(generator_feature_subsampling.choice(
            number_of_features, size=int(args.feature_subsampling * number_of_features), replace=False))

    generator_bootstrapping = np.random.RandomState(args.seed)
    def bootstrap_dataset(train_data: np.ndarray) -> np.ndarray:
        return generator_bootstrapping.choice(len(train_data), size=len(train_data), replace=True)

    # TODO: Create a random forest on the training data.
    #
    # Use a simplified decision tree from the `decision_tree` assignment:
    # - use `entropy` as the criterion
    # - use `max_depth` constraint, to split a node only if:
    #   - its depth is less than `args.max_depth`
    #   - the criterion is not 0 (the corresponding instance targets are not the same)
    # When splitting nodes, proceed in the depth-first order, splitting all nodes
    # in the left subtree before the nodes in right subtree.
    #
    # Additionally, implement:
    # - feature subsampling: when searching for the best split, consider only a subset
    #   of features. Notably, when splitting a node (i.e., this node should be split
    #   according to splitting order and the splitting conditions [depth, criterion != 0]
    #   are satisfied), start by generating the subsampled features using
    #     subsample_features(number_of_features)
    #   returning the features that should be used during the best split search.
    #   The features are returned in ascending order, so when `feature_subsampling == 1`,
    #   the `np.arange(number_of_features)` is returned.
    #
    # - train a random forest consisting of `args.trees` decision trees
    #
    # - if `args.bagging` is set, before training each decision tree
    #   create a bootstrap sample of the training data by calling
    #     dataset_indices = bootstrap_dataset(train_data)
    #   and if `args.bagging` is not set, use the original training data.
    #
    # During prediction, use voting to find the most frequent class for a given
    # input, choosing the one with the smallest class number in case of a tie.

    class Node:
        def __init__(self, depth, data_indices, feature=None, threshold=None, predicted=None, left=None, right=None):
            self.depth = depth
            self.data_indices = data_indices
            self.feature = feature
            self.threshold = threshold
            self.predicted = predicted
            self.left = left
            self.right = right

        def is_leaf(self):
            return self.left is None and self.right is None

    class DecisionTree:
        def __init__(self, max_depth):
            self.root = None
            self.max_depth = max_depth

        def calc_criterion(self, data_indices):
            proportions = np.bincount(train_target[data_indices]) / len(data_indices)
            proportions = proportions[proportions > 0]
            return -len(data_indices) * (proportions @ np.log(proportions))

        def predict_class(self, data_indices):
            return np.argmax(np.bincount(train_target[data_indices]))

        def best_split(self, data_indices):
            node_c = self.calc_criterion(data_indices)

            feature_to_split = None
            best_delta_c = float('inf')
            best_threshold = None
            left_indices = None
            right_indices = None

            features = subsample_features(train_data.shape[1])

            for i in features:
                feature = train_data[data_indices, i]
                unique_vals = np.unique(feature)
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2

                for threshold in thresholds:
                    left_mask = feature <= threshold
                    right_mask = feature > threshold
                    left = data_indices[left_mask]
                    right = data_indices[right_mask]

                    delta_c = self.calc_criterion(left) + self.calc_criterion(right) - node_c

                    if delta_c < best_delta_c:
                        feature_to_split = i
                        best_delta_c = delta_c
                        best_threshold = threshold
                        left_indices = left
                        right_indices = right

            return feature_to_split, best_delta_c, best_threshold, left_indices, right_indices

        def check_split(self, depth, data_indices):
            if self.max_depth is not None and depth >= self.max_depth:
                return False

            if self.calc_criterion(data_indices) == 0:
                return False

            return True

        def train_recursive(self, depth, data_indices):
            node = Node(depth, data_indices)
            node.predicted = self.predict_class(data_indices)

            if not self.check_split(depth, data_indices):
                return node

            feature_to_split, _, best_threshold, left_indices, right_indices = self.best_split(data_indices)

            if feature_to_split is None:
                return node

            node.feature = feature_to_split
            node.threshold = best_threshold
            node.left = self.train_recursive(depth + 1, left_indices)
            node.right = self.train_recursive(depth + 1, right_indices)

            return node

        def train(self, data_indices):
            self.root = self.train_recursive(depth=0, data_indices=data_indices)

        def predict(self, data):
            prediction = np.zeros(len(data), dtype=int)

            for i, sample in enumerate(data):
                current_node = self.root

                while not current_node.is_leaf():
                    if sample[current_node.feature] <= current_node.threshold:
                        current_node = current_node.left

                    else:
                        current_node = current_node.right

                prediction[i] = current_node.predicted

            return prediction

    class RandomForest:
        def __init__(self, trees, max_depth, bagging):
            self.trees = trees
            self.max_depth = max_depth
            self.bagging = bagging
            self.forest = []

        def train(self):
            for _ in range(self.trees):
                if self.bagging:
                    dataset_indices = bootstrap_dataset(train_data)

                else:
                    dataset_indices = np.arange(len(train_data))

                tree = DecisionTree(self.max_depth)
                tree.train(dataset_indices)
                self.forest.append(tree)

        def predict(self, data):
            all_predictions = np.array([tree.predict(data) for tree in self.forest])
            prediction = np.zeros(len(data), dtype=int)

            for i in range(len(data)):
                prediction[i] = np.argmax(np.bincount(all_predictions[:, i]))

            return prediction

    rf = RandomForest(args.trees, args.max_depth, args.bagging)
    rf.train()

    train_prediction = rf.predict(train_data)
    test_prediction = rf.predict(test_data)

    # TODO: Finally, measure the training and testing accuracy.
    train_accuracy = sklearn.metrics.accuracy_score(train_target, train_prediction)
    test_accuracy = sklearn.metrics.accuracy_score(test_target, test_prediction)

    return 100 * train_accuracy, 100 * test_accuracy


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    train_accuracy, test_accuracy = main(main_args)

    print("Train accuracy: {:.1f}%".format(train_accuracy))
    print("Test accuracy: {:.1f}%".format(test_accuracy))

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _split_scores(feature_vector, target_vector, min_samples_leaf):
    order = np.argsort(feature_vector, kind="stable")
    features = np.asarray(feature_vector, dtype=float)[order]
    targets = np.asarray(target_vector)[order]
    sample_count = features.size
    left_count = np.flatnonzero(features[:-1] < features[1:]) + 1
    right_count = sample_count - left_count
    valid = (left_count >= min_samples_leaf) & (right_count >= min_samples_leaf)
    left_count, right_count = left_count[valid], right_count[valid]

    lower, upper = features[left_count - 1], features[left_count]
    midpoints = lower / 2 + upper / 2
    thresholds = np.where(lower < midpoints, midpoints, upper)

    if not thresholds.size:
        return thresholds, np.empty(0, dtype=float)

    positive_count = np.cumsum(targets == targets[0], dtype=float)
    left_positive = positive_count[left_count - 1]
    right_positive = positive_count[-1] - left_positive
    left_gini = left_positive * (left_count - left_positive) / left_count
    right_gini = right_positive * (right_count - right_positive) / right_count
    ginis = -2 * (left_gini + right_gini) / sample_count
    return thresholds, ginis


def _best_split_index(ginis):
    best = ginis.argmax()
    tied = np.isclose(ginis[:best + 1], ginis[best], rtol=8 * np.finfo(float).eps, atol=0)
    return np.flatnonzero(tied)[0]


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    thresholds, ginis = _split_scores(feature_vector, target_vector, 1)
    if not thresholds.size:
        return thresholds, ginis, None, None

    best = _best_split_index(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    @staticmethod
    def _sample_limit(value, default, name):
        if value is None:
            return default
        if isinstance(value, Integral) and value >= default:
            return int(value)
        raise ValueError(f"{name} must be an integer >= {default}")

    def _fit_node(self, sub_X, sub_y, node, depth=0, classes=None):
        if classes is None:
            classes = np.unique(sub_y)
        sample_count = len(sub_y)
        positive = sub_y == classes[-1]
        positive_count = np.count_nonzero(positive)
        node["type"] = "terminal"
        node["class"] = classes[-1] if 2 * positive_count > sample_count else classes[0]
        if (
            positive_count in (0, sample_count)
            or sample_count < self._min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return

        gini_best = -np.inf
        split = None
        for feature, feature_type in enumerate(self.feature_types):
            feature_vector = sub_X[:, feature]
            if feature_type == "categorical":
                categories, codes, counts = np.unique(feature_vector, return_inverse=True, return_counts=True)
                positives = np.bincount(codes, weights=positive, minlength=len(categories))
                order = np.argsort(positives / counts, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                feature_vector = ranks[codes]
            else:
                feature_vector = feature_vector.astype(float, copy=False)

            thresholds, ginis = _split_scores(feature_vector, sub_y, self._min_samples_leaf)
            if not thresholds.size:
                continue

            best = _best_split_index(ginis)
            if ginis[best] > gini_best:
                gini_best = ginis[best]
                feature_best = feature
                threshold_best = thresholds[best]
                split = feature_vector < threshold_best
                if feature_type == "categorical":
                    categories_best = frozenset(categories[ranks < threshold_best])

        if split is None:
            return

        del node["class"]
        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1, classes)
        right = ~split
        self._fit_node(sub_X[right], sub_y[right], node["right_child"], depth + 1, classes)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError("X must be a matrix and y a nonempty vector with one label per row")
        if not X.shape[1] or X.shape[1] != len(self.feature_types) or any(
            kind not in ("real", "categorical") for kind in self.feature_types
        ):
            raise ValueError("Specify 'real' or 'categorical' for each column")
        if self.max_depth is not None and (not isinstance(self.max_depth, Integral) or self.max_depth < 1):
            raise ValueError("max_depth must be a positive integer or None")

        classes = np.unique(y)
        if len(classes) > 2:
            raise ValueError("DecisionTree supports binary classification")

        self._min_samples_leaf = self._sample_limit(self.min_samples_leaf, 1, "min_samples_leaf")
        min_split = self._sample_limit(self.min_samples_split, 2, "min_samples_split")
        self._min_samples_split = max(min_split, 2 * self._min_samples_leaf)
        tree = {}
        self._fit_node(X, y, tree, classes=classes)
        self._tree = tree
        self.n_features_in_ = X.shape[1]
        self.classes_ = classes
        return self

    def predict(self, X):
        X = np.asarray(X)
        return np.asarray([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)

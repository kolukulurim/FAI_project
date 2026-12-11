"""Phase 1 models for predicting whether a student's final grade is below 10."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def load_data(path=None):
    """Read a UCI semicolon-delimited or standard comma-delimited CSV."""
    if path is None:
        root = Path(__file__).resolve().parents[1]
        candidates = (
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv",
        )
        path = next((root / name for name in candidates if (root / name).is_file()), None)
        if path is None:
            raise FileNotFoundError("No student dataset was found in the project.")
    with Path(path).open(encoding="utf-8-sig") as source:
        separator = ";" if ";" in source.readline() else ","
    return pd.read_csv(path, sep=separator, na_values=["?"])


def summary_stats():
    """Return the mean final grade and median number of absences."""
    data = load_data()
    return {"mean_G3": data["G3"].mean(), "median_absences": data["absences"].median()}


def compute_correlations():
    """Return Pearson correlations for numeric columns."""
    return load_data().corr(numeric_only=True)


def _features_and_target(df):
    clean = df.dropna()
    target = (clean["G3"] < 10).astype(int).rename("at_risk")
    features = clean.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    return features, target


def _make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler(clip=True)),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ], verbose_feature_names_out=False)


def preprocess_data(df):
    """Return a numeric, unit-scaled DataFrame with the binary target."""
    features, target = _features_and_target(df)
    preprocessor = _make_preprocessor()
    processed = pd.DataFrame(
        preprocessor.fit_transform(features),
        columns=preprocessor.get_feature_names_out(),
        index=features.index,
    )
    return processed.assign(at_risk=target)


def train_gb_pipeline(X_train=None, y_train=None):
    """Fit gradient boosting and its preprocessing on training data."""
    if X_train is None or y_train is None:
        raise ValueError("Provide both training features and training labels.")
    model = Pipeline([
        ("preprocessor", _make_preprocessor()),
        ("classifier", GradientBoostingClassifier(max_depth=2, random_state=42)),
    ])
    return model.fit(pd.DataFrame(X_train), y_train)


class DecisionTree:
    """A classification tree that chooses splits by weighted Gini impurity."""

    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        features = np.asarray(X, dtype=float)
        self.classes_, labels = np.unique(np.asarray(y).ravel(), return_inverse=True)
        if features.ndim != 2 or not len(labels) or len(features) != len(labels):
            raise ValueError("Provide a nonempty feature matrix and one label per row.")
        self.tree = self._grow(features, labels, depth=0)
        return self

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes_))
        majority = int(counts.argmax())
        if counts[majority] == len(y) or depth == self.max_depth:
            return majority

        best_score = np.square(counts).sum() / len(y)
        best_split = None
        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            boundaries = np.flatnonzero(values[:-1] < values[1:])
            if not boundaries.size:
                continue

            # Maximizing class-count purity is equivalent to minimizing Gini.
            left = np.cumsum(y[order, None] == np.arange(len(counts)), axis=0)[boundaries]
            right = counts - left
            left_sizes = boundaries + 1
            scores = (
                np.square(left).sum(axis=1) / left_sizes
                + np.square(right).sum(axis=1) / (len(y) - left_sizes)
            )
            winner = scores.argmax()
            if scores[winner] > best_score:
                best_score = scores[winner]
                boundary = boundaries[winner]
                lower, upper = values[boundary:boundary + 2]
                threshold = lower + (upper - lower) / 2
                best_split = (feature, threshold if threshold < upper else lower)

        if best_split is None:
            return majority
        feature, threshold = best_split
        left_rows = X[:, feature] <= threshold
        return (
            feature,
            threshold,
            self._grow(X[left_rows], y[left_rows], depth + 1),
            self._grow(X[~left_rows], y[~left_rows], depth + 1),
        )

    def predict(self, X):
        if self.tree is None:
            raise ValueError("Fit the decision tree before predicting.")
        labels = []
        for row in np.asarray(X, dtype=float):
            node = self.tree
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            labels.append(node)
        return self.classes_[np.asarray(labels, dtype=int)]


class RandomForest:
    """Bootstrap decision trees and combine their predictions by majority vote."""

    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        features = np.asarray(X, dtype=float)
        labels = np.asarray(y).ravel()
        if features.ndim != 2 or not len(labels) or len(features) != len(labels):
            raise ValueError("Provide a nonempty feature matrix and one label per row.")
        sample_size = len(labels) if self.sample_size is None else self.sample_size
        if self.n_estimators < 1 or sample_size < 1:
            raise ValueError("n_estimators and sample_size must be positive.")
        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            sample = rng.choice(len(labels), size=sample_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            trees.append(tree.fit(features[sample], labels[sample]))
        self.classes_ = np.unique(labels)
        self.trees = trees
        return self

    def predict_proba(self, X):
        """Return the fraction of trees voting for each class."""
        if not self.trees:
            raise ValueError("Fit the random forest before predicting.")
        votes = np.asarray([tree.predict(X) for tree in self.trees])
        return np.column_stack([(votes == label).mean(axis=0) for label in self.classes_])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def evaluate_models(path=None):
    """Evaluate all models on the same stratified 30% holdout."""
    X, y = _features_and_target(load_data(path))
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y,
    )

    gb = train_gb_pipeline(X_train, y_train)
    preprocessor = gb.named_steps["preprocessor"]
    X_train_numeric = preprocessor.transform(X_train)
    X_val_numeric = preprocessor.transform(X_val)
    forest = RandomForest(n_estimators=5, max_depth=4).fit(X_train_numeric, y_train)

    baseline = np.full(len(y_val), Counter(y_train).most_common(1)[0][0])
    return pd.DataFrame.from_dict({
        "Majority baseline": (
            f1_score(y_val, baseline, zero_division=0), roc_auc_score(y_val, baseline),
        ),
        "Gradient Boosting": (
            f1_score(y_val, gb.predict(X_val), zero_division=0),
            roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1]),
        ),
        "Random Forest": (
            f1_score(y_val, forest.predict(X_val_numeric), zero_division=0),
            roc_auc_score(y_val, forest.predict_proba(X_val_numeric)[:, 1]),
        ),
    }, orient="index", columns=["F1", "ROC-AUC"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", help="CSV path (defaults to the mini dataset)")
    print(evaluate_models(parser.parse_args().dataset).to_string(float_format="{:.3f}".format))

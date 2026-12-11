"""Run the Phase 2 student-risk experiments on the full dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .student_project import (
    RandomForest,
    _features_and_target,
    load_data,
    train_gb_pipeline,
)


def metrics(y, probability):
    return {
        "F1": f1_score(y, probability > 0.5, zero_division=0),
        "ROC-AUC": roc_auc_score(y, probability),
    }


def fit_base_models(X, y):
    gb = train_gb_pipeline(X, y)
    encoded = gb.named_steps["preprocessor"].transform(X)
    forest = RandomForest(n_estimators=5, max_depth=4).fit(encoded, y)
    logistic = LogisticRegression(max_iter=1000).fit(encoded, y)
    return gb, forest, logistic


def base_scores(models, X):
    gb, forest, logistic = models
    encoded = gb.named_steps["preprocessor"].transform(X)
    return np.column_stack([
        gb.predict_proba(X)[:, 1],
        forest.predict_proba(encoded)[:, 1],
        logistic.predict_proba(encoded)[:, 1],
    ])


def select_features(gb, X_train, y_train, X_eval, fraction):
    preprocessor = gb.named_steps["preprocessor"]
    classifier = gb.named_steps["classifier"]
    order = np.argsort(-classifier.feature_importances_, kind="stable")
    selected = order[:max(1, int(np.ceil(fraction * len(order))))]
    train = preprocessor.transform(X_train)[:, selected]
    evaluation = preprocessor.transform(X_eval)[:, selected]
    reduced = clone(classifier).fit(train, y_train)
    names = preprocessor.get_feature_names_out()[selected]
    return reduced.predict_proba(evaluation)[:, 1], names


def evaluate_holdout(X, y, seed=42):
    train, holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fractions = (0.25, 0.50, 0.75)
    selection_scores = {fraction: [] for fraction in fractions}
    out_of_fold = np.empty((len(train), 3))
    for fit_idx, score_idx in folds.split(train, y_train):
        fit_X, score_X = train.iloc[fit_idx], train.iloc[score_idx]
        fit_y, score_y = y_train.iloc[fit_idx], y_train.iloc[score_idx]
        models = fit_base_models(fit_X, fit_y)
        out_of_fold[score_idx] = base_scores(models, score_X)
        for fraction in fractions:
            scores, _ = select_features(models[0], fit_X, fit_y, score_X, fraction)
            selection_scores[fraction].append(metrics(score_y, scores)["F1"])

    cv_f1 = {fraction: np.mean(scores) for fraction, scores in selection_scores.items()}
    selected_fraction = max(cv_f1, key=cv_f1.get)
    stacker = LogisticRegression(max_iter=1000).fit(out_of_fold, y_train)
    models = fit_base_models(train, y_train)
    held_scores = base_scores(models, holdout)
    reduced, names = select_features(models[0], train, y_train, holdout, selected_fraction)
    gb, _, _ = models
    feature_count = len(gb.named_steps["preprocessor"].get_feature_names_out())
    results = pd.DataFrame({
        "Gradient Boosting": metrics(y_holdout, held_scores[:, 0]),
        "Scratch Random Forest": metrics(y_holdout, held_scores[:, 1]),
        "Logistic Regression": metrics(y_holdout, held_scores[:, 2]),
        "Reduced Gradient Boosting": metrics(y_holdout, reduced),
        "Stacked ensemble": metrics(y_holdout, stacker.predict_proba(held_scores)[:, 1]),
    }).T
    return results, cv_f1, selected_fraction, feature_count, names


def evaluate_stream(X, y, seed=42):
    base, stream, y_base, y_stream = train_test_split(
        X, y, train_size=0.30, random_state=seed, stratify=y,
    )
    gb = train_gb_pipeline(base, y_base)
    preprocessor = gb.named_steps["preprocessor"]
    base_encoded = preprocessor.transform(base)
    stream_encoded = preprocessor.transform(stream)
    online = SGDClassifier(loss="log_loss", random_state=42)
    online.partial_fit(base_encoded, y_base, classes=np.array([0, 1]))
    frozen_probabilities = online.predict_proba(stream_encoded)[:, 1]
    gb_probabilities = gb.predict_proba(stream)[:, 1]
    updated_probabilities = np.empty(len(stream))
    batches = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    batch_results = []
    for batch_number, (_, batch) in enumerate(batches.split(stream, y_stream), start=1):
        encoded = stream_encoded[batch]
        labels = y_stream.iloc[batch]
        predictions = online.predict_proba(encoded)[:, 1]
        updated_probabilities[batch] = predictions
        batch_results.append({
            "Batch": batch_number,
            "Rows": len(batch),
            "Frozen SGD F1": metrics(labels, frozen_probabilities[batch])["F1"],
            "Online SGD F1": metrics(labels, predictions)["F1"],
        })
        online.partial_fit(encoded, labels)

    results = pd.DataFrame({
        "Frozen Gradient Boosting": metrics(y_stream, gb_probabilities),
        "Frozen SGD": metrics(y_stream, frozen_probabilities),
        "Online SGD": metrics(y_stream, updated_probabilities),
    }).T
    return results, pd.DataFrame(batch_results).set_index("Batch"), len(base)


def main():
    dataset = Path(__file__).resolve().parents[1] / "datasets" / "student-mat.csv"
    X, y = _features_and_target(load_data(dataset))
    holdout, cv_f1, fraction, feature_count, names = evaluate_holdout(X, y)
    stream, batches, base_size = evaluate_stream(X, y)
    print(f"Full dataset: {len(y)} rows after cleaning")
    print("Training CV F1 by feature fraction:", {k: round(float(v), 3) for k, v in cv_f1.items()})
    print(f"Selected {fraction:.0%}: {len(names)} of {feature_count} encoded features")
    print("Selected features:", ", ".join(names))
    print("\nStratified 30% holdout\n", holdout.round(3).to_string())
    print(f"\nSimulated stream ({base_size} base rows)\n", stream.round(3).to_string())
    print("\nPre-update scores by batch\n", batches.round(3).to_string())


if __name__ == "__main__":
    main()

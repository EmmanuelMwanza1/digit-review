"""Measure which digit classification errors a confidence threshold can catch."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
REVIEW_FRACTION = 0.10


def split_indices(y):
    indices = np.arange(len(y))
    remaining, test = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=SEED
    )
    train, validation = train_test_split(
        remaining, test_size=0.25, stratify=y[remaining], random_state=SEED
    )
    return train, validation, test


def threshold_for(scores, fraction=REVIEW_FRACTION):
    """The bottom decile in validation sets the threshold for future examples."""
    if not 0 <= fraction < 1:
        raise ValueError("fraction must be in [0, 1)")
    return float(np.quantile(scores, fraction, method="higher"))


def review_stats(actual, predicted, scores, threshold):
    if not len(actual) or len(actual) != len(predicted) or len(actual) != len(scores):
        raise ValueError("expected aligned, nonempty inputs")
    flagged = np.asarray(scores) < threshold
    errors = np.asarray(predicted) != np.asarray(actual)
    accepted = ~flagged
    return {
        "flagged": int(flagged.sum()),
        "errors_flagged": int((errors & flagged).sum()),
        "accepted": int(accepted.sum()),
        "accepted_errors": int((errors & accepted).sum()),
        "accepted_accuracy": float(1 - errors[accepted].mean()) if accepted.any() else None,
    }


def run():
    X, y = load_digits(return_X_y=True)
    train, valid, test = split_indices(y)
    baseline = DummyClassifier(strategy="most_frequent").fit(X[train], y[train])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    with threadpool_limits(limits=1):
        model.fit(X[train], y[train])
        threshold = threshold_for(model.predict_proba(X[valid]).max(axis=1))
        probabilities = model.predict_proba(X[test])
    predicted = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    actual = y[test]
    matrix = confusion_matrix(actual, predicted, labels=np.arange(10))
    stats = {
        "seed": SEED,
        "train": len(train),
        "validation": len(valid),
        "test": len(test),
        "baseline_accuracy": float(baseline.score(X[test], actual)),
        "accuracy": float((predicted == actual).mean()),
        "macro_f1": float(f1_score(actual, predicted, average="macro")),
        "errors": int((predicted != actual).sum()),
        "review_target": REVIEW_FRACTION,
        "threshold": threshold,
        "review": review_stats(actual, predicted, confidence, threshold),
        "confusion_matrix": matrix.tolist(),
    }
    records = [
        (int(i), int(a), int(p), f"{s:.8f}", "review" if s < threshold else "accept")
        for i, a, p, s in zip(test, actual, predicted, confidence, strict=True)
    ]
    return stats, records


def save(directory, stats, records):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset_index", "actual", "predicted", "confidence", "decision"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    metrics, predictions = run()
    save(args.output, metrics, predictions)
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))

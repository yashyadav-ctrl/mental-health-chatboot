"""
Evaluate the intent classification model (TF-IDF + Logistic Regression).

- Loads patterns from chatbot/intents.json
- Splits into train/test (stratified when possible)
- Trains ONLY on training data (no leakage)
- Evaluates on unseen test data
- Saves confusion matrix to training/confusion_matrix.png

Run from the project root:
    uv run python training/evaluate_model.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import warnings
from collections import Counter
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Make project root importable when run as a script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from chatbot.nlp import preprocess_text  # noqa: E402

INTENTS_PATH = os.path.join(PROJECT_ROOT, "chatbot", "intents.json")
CONFUSION_MATRIX_PATH = os.path.join(SCRIPT_DIR, "confusion_matrix.png")
RANDOM_STATE = 42
TEST_SIZE = 0.2
# sklearn needs at least 2 samples per class for stratification (1 train / 1 test).
# Classes with 2-4 samples are allowed, but per-class scores are very unstable.
# We warn about these classes instead of silently reporting misleading metrics.
MIN_SAMPLES_PER_CLASS_FOR_STRATIFY = 2


def load_intent_samples(intents_path: str) -> Tuple[List[str], List[str]]:
    """Load (text, label) samples from intents.json.

    Excludes the 'unknown' intent and any intent with no patterns.
    Fallback/unknown responses are never used as training samples.
    """
    if not os.path.exists(intents_path):
        raise FileNotFoundError(f"Intents file not found: {intents_path}")

    with open(intents_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts: List[str] = []
    labels: List[str] = []
    for intent in data.get("intents", []):
        tag = intent.get("tag")
        if not tag or tag == "unknown":
            continue
        patterns = intent.get("patterns", []) or []
        for pattern in patterns:
            if not isinstance(pattern, str):
                continue
            processed = preprocess_text(pattern)
            if processed.strip():
                texts.append(processed)
                labels.append(tag)

    return texts, labels


def describe_dataset(labels: List[str]) -> Counter:
    counts = Counter(labels)
    print("Dataset summary")
    print("-" * 60)
    print(f"Total samples: {len(labels)}")
    print(f"Number of intents: {len(counts)}")
    print("Samples per intent:")
    for tag, n in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"  - {tag}: {n}")
    print()
    return counts


def choose_split(texts: List[str], labels: List[str], counts: Counter):
    """Split dataset, using stratification when possible.

    Returns (X_train, X_test, y_train, y_test, stratified_used).
    Prints warnings for small/imbalanced datasets.
    """
    too_small = {tag: n for tag, n in counts.items() if n < MIN_SAMPLES_PER_CLASS_FOR_STRATIFY}
    stratified_used = False
    stratify_labels = None

    if too_small:
        print("WARNING: Small dataset detected.")
        print("Some intents have too few patterns for a reliable stratified evaluation.")
        print("Metrics may be unstable and the confusion matrix may be misleading.")
        print(f"Intents with fewer than {MIN_SAMPLES_PER_CLASS_FOR_STRATIFY} samples:")
        for tag, n in sorted(too_small.items(), key=lambda x: (x[1], x[0])):
            print(f"  - {tag}: {n}")
        print("Falling back to a non-stratified split. Results may be biased.")
        print()
    else:
        # Also ensure the test split is large enough to contain every class at least once.
        n_classes = len(counts)
        n_test = max(1, int(round(len(labels) * TEST_SIZE)))
        if n_test < n_classes:
            print("WARNING: Stratified split is NOT reliable because the test set would be")
            print(f"too small for {n_classes} classes (test samples ~{n_test}).")
            print("Falling back to a non-stratified split. Results may be biased.")
            print()
        else:
            stratify_labels = labels
            stratified_used = True

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=stratify_labels,
            shuffle=True,
        )
    except ValueError as e:
        # Safety net: if sklearn still refuses stratification, retry without it.
        if stratify_labels is not None:
            print("WARNING: Stratified split failed despite pre-checks:")
            print(f"  {e}")
            print("Falling back to a non-stratified split. Results may be biased.")
            print()
            X_train, X_test, y_train, y_test = train_test_split(
                texts,
                labels,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=None,
                shuffle=True,
            )
            stratified_used = False
        else:
            raise

    return X_train, X_test, y_train, y_test, stratified_used


def build_pipeline() -> Pipeline:
    """Create a fresh TF-IDF + Logistic Regression pipeline.

    The vectorizer is fit ONLY on training data by calling pipeline.fit(X_train,...).
    """
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def evaluate(y_true: List[str], y_pred: List[str], labels_order: List[str]) -> dict:
    # zero_division=0 avoids crashes when a class is missing from predictions/test
    # (can happen with tiny datasets); we still surface the situation via warnings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        report = classification_report(
            y_true,
            y_pred,
            labels=labels_order,
            digits=4,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred, labels=labels_order)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm: np.ndarray, labels_order: List[str], out_path: str) -> None:
    fig_width = max(8, len(labels_order) * 0.6)
    fig_height = max(6, len(labels_order) * 0.5)
    plt.figure(figsize=(fig_width, fig_height))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels_order,
        yticklabels=labels_order,
        cbar=True,
        square=False,
    )
    plt.title("Intent Classification Confusion Matrix")
    plt.xlabel("Predicted Intent")
    plt.ylabel("True Intent")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def print_results(metrics: dict, stratified_used: bool, n_train: int, n_test: int) -> None:
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Split strategy: {'stratified' if stratified_used else 'non-stratified'}")
    print(f"Train samples: {n_train}")
    print(f"Test samples:  {n_test}")
    print()
    print(f"Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}% (weighted)")
    print(f"Recall:    {metrics['recall'] * 100:.2f}% (weighted)")
    print(f"F1 Score:  {metrics['f1'] * 100:.2f}% (weighted)")
    print()
    print("Classification Report:")
    print(metrics["report"])
    print("Confusion Matrix (rows=true, cols=predicted):")
    print(metrics["confusion_matrix"])


def main() -> int:
    # Reproducibility
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    print("=" * 60)
    print("MENTAL HEALTH CHATBOT - INTENT MODEL EVALUATION")
    print("=" * 60)
    print(f"Intents file: {INTENTS_PATH}")
    print(f"Random state: {RANDOM_STATE}")
    print(f"Test size:    {TEST_SIZE}")
    print()

    texts, labels = load_intent_samples(INTENTS_PATH)
    if not texts:
        print("ERROR: No training samples found. Check chatbot/intents.json.")
        return 1

    counts = describe_dataset(labels)

    # Guard: need at least 2 classes to evaluate meaningfully
    if len(counts) < 2:
        print("ERROR: Need at least 2 intent classes to evaluate.")
        return 1

    X_train, X_test, y_train, y_test, stratified_used = choose_split(texts, labels, counts)

    print(f"Split complete -> train: {len(X_train)}, test: {len(X_test)}")
    missing_in_test = sorted(set(labels) - set(y_test))
    if missing_in_test:
        print("WARNING: These intents have no samples in the test split, so their per-class")
        print("precision/recall/F1 cannot be measured from this run:")
        for tag in missing_in_test:
            print(f"  - {tag}")
    print("Leakage check: TF-IDF and Logistic Regression are fit only on the training split;")
    print("the test split is used only for prediction/scoring.")
    print()

    # Train ONLY on training data
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Predict on unseen test data
    y_pred = pipeline.predict(X_test)

    labels_order = sorted(counts.keys())
    metrics = evaluate(y_test, y_pred, labels_order)

    print_results(metrics, stratified_used, len(X_train), len(X_test))

    os.makedirs(SCRIPT_DIR, exist_ok=True)
    plot_confusion_matrix(metrics["confusion_matrix"], labels_order, CONFUSION_MATRIX_PATH)
    print()
    print(f"Confusion matrix image saved to: {CONFUSION_MATRIX_PATH}")

    # Extra caution note for small datasets
    print()
    print("NOTE: This dataset is small/synthetic. The reported metrics are a rough")
    print("sanity check, not a reliable estimate of real-world performance.")
    print("Consider adding more diverse, real-world phrasing per intent.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

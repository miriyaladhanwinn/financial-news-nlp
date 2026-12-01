#!/usr/bin/env python3
"""Financial News NLP — Can financial text predict a label without data leakage?

Sentiment classification of financial-news sentences (Financial PhraseBank,
Malo et al. 2014) with a TF-IDF + logistic-regression model vs. a
majority-class baseline.

Reproducibility: fixed random_state=42 everywhere; library versions are
recorded in results/metrics.json. Run with:  python train.py
"""

import json
import platform
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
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

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "FinancialPhraseBank-v1.0" / "Sentences_50Agree.txt"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
LABELS = ["negative", "neutral", "positive"]  # fixed display order


def load_data(path: Path) -> pd.DataFrame:
    """Parse `sentence@label` lines. Split on the LAST '@' so any '@' inside
    a sentence cannot corrupt the label."""
    rows = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            if "@" not in line:
                print(f"WARN line {i}: no '@' separator, skipped", file=sys.stderr)
                continue
            sentence, label = line.rsplit("@", 1)
            sentence, label = sentence.strip(), label.strip().lower()
            if label not in LABELS:
                print(f"WARN line {i}: unknown label {label!r}, skipped", file=sys.stderr)
                continue
            if not sentence:
                print(f"WARN line {i}: empty sentence, skipped", file=sys.stderr)
                continue
            rows.append((sentence, label))
    df = pd.DataFrame(rows, columns=["sentence", "label"])
    n_dups = int(df.duplicated(subset=["sentence"]).sum())
    print(f"Loaded {len(df)} sentences ({n_dups} exact-duplicate sentences kept, "
          f"documented as a limitation).")
    return df


def metrics_dict(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def main() -> None:
    print("=== 1. Data ===")
    df = load_data(DATA_FILE)
    counts = Counter(df["label"])
    print("Label distribution (full dataset):")
    for lab in LABELS:
        print(f"  {lab:10s} {counts[lab]:5d}  ({counts[lab] / len(df):.1%})")
    words = df["sentence"].str.split().str.len()
    print(f"Sentence length: mean {words.mean():.1f} words, median {words.median():.0f}, "
          f"min {words.min()}, max {words.max()}")

    print("\n=== 2. Split ===")
    print("No per-example timestamps exist in this dataset, so a time-aware "
          "split is impossible. Using a stratified random 80/20 split "
          "(random_state=42). See README Limitations: this cannot rule out "
          "temporal leakage, and results must not be read as a trading signal.")
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
    )
    print(f"Train: {len(train)}  Test: {len(test)}")
    print("Test label distribution:", dict(Counter(test["label"])))

    X_train, y_train = train["sentence"], train["label"]
    X_test, y_test = test["sentence"], test["label"]

    print("\n=== 3. Baseline: majority-class classifier ===")
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    y_base = baseline.predict(X_test)
    base_metrics = metrics_dict(y_test, y_base)
    print("Baseline predicts the majority class (neutral) for every test sentence.")
    print(json.dumps(base_metrics, indent=2))
    print(classification_report(y_test, y_base, labels=LABELS, zero_division=0))

    print("\n=== 4. Model: TF-IDF (1-2 grams) + logistic regression ===")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2,
            max_features=10_000, sublinear_tf=True)),
        ("clf", LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced",
            random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    model_metrics = metrics_dict(y_test, y_pred)
    print(json.dumps(model_metrics, indent=2))
    report = classification_report(y_test, y_pred, labels=LABELS, digits=4, zero_division=0)
    print(report)

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    print("Confusion matrix (rows = true, cols = predicted; "
          "order negative / neutral / positive):")
    print(cm)

    print("\n=== 5. Error analysis ===")
    test_df = test.assign(pred=y_pred).reset_index(drop=True)
    errors = test_df[test_df["label"] != test_df["pred"]]
    print(f"Misclassified: {len(errors)} of {len(test_df)} test sentences "
          f"({len(errors) / len(test_df):.1%} error rate).")
    pairs = Counter(zip(errors["label"], errors["pred"]))
    print("Most common confusion pairs (true -> predicted):")
    for (true, pred), n in pairs.most_common(5):
        print(f"  {true:10s} -> {pred:10s}: {n}")
    print("\nExample errors (up to 3 per top confusion pair):")
    shown = []
    for (true, pred), _ in pairs.most_common(5):
        subset = errors[(errors["label"] == true) & (errors["pred"] == pred)].head(3)
        for _, row in subset.iterrows():
            shown.append({"sentence": row["sentence"], "true": true, "predicted": pred})
            print(f'  TRUE={true:9s} PRED={pred:9s} | {row["sentence"][:160]}')
    # Most confident-looking failure mode: neutral sentences the model calls
    # positive/negative (hedged or mixed-sentiment wording).
    neut_as_other = errors[errors["label"] == "neutral"]
    print(f"\nNeutral sentences mislabelled as positive/negative: "
          f"{len(neut_as_other)} of {len(errors)} errors "
          f"({len(neut_as_other) / max(len(errors), 1):.1%}).")

    print("\n=== 6. Save results ===")
    out = {
        "dataset": {
            "name": "Financial PhraseBank v1.0 (Malo et al. 2014)",
            "file": "Sentences_50Agree.txt (>=50% annotator agreement)",
            "source_url": "https://huggingface.co/datasets/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip",
            "license": "CC-BY-NC-SA 3.0",
            "n_total": int(len(df)),
            "label_counts": {lab: int(counts[lab]) for lab in LABELS},
            "has_timestamps": False,
        },
        "split": {"method": "stratified random 80/20", "random_state": RANDOM_STATE,
                  "n_train": int(len(train)), "n_test": int(len(test))},
        "baseline_majority_class": base_metrics,
        "model_tfidf_logreg": model_metrics,
        "confusion_matrix_rows_true_neg_neu_pos": cm.tolist(),
        "n_errors": int(len(errors)),
        "error_rate": round(float(len(errors) / len(test_df)), 4),
        "top_confusion_pairs": [
            {"true": t, "predicted": p, "n": int(n)}
            for (t, p), n in pairs.most_common(5)
        ],
        "example_errors": shown,
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    with (RESULTS / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    with (RESULTS / "classification_reports.txt").open("w", encoding="utf-8") as fh:
        fh.write("BASELINE (majority class)\n")
        fh.write(json.dumps(base_metrics, indent=2) + "\n\n")
        fh.write(classification_report(y_test, y_base, labels=LABELS, zero_division=0))
        fh.write("\nMODEL (TF-IDF + logistic regression)\n")
        fh.write(json.dumps(model_metrics, indent=2) + "\n\n")
        fh.write(report)
        fh.write("\nConfusion matrix (rows=true, cols=predicted, "
                 "order negative/neutral/positive)\n")
        fh.write(str(cm) + "\n")
    print("Wrote results/metrics.json and results/classification_reports.txt")


if __name__ == "__main__":
    main()

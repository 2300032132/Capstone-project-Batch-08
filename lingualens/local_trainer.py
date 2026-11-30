"""
Multilingual Lexical Sentiment Scorer + Zero-API Local scikit-learn Trainer.

Works immediately out of the box using multilingual sentiment lexicons
(English, Hindi, Telugu, Tamil, Kannada, plus Romanized code-mixed markers),
and optionally trains/loads a TF-IDF + LogisticRegression classifier from any
local CSV dataset (no Kaggle API key required).
"""

import json
import re
from pathlib import Path

from .aspect_engine import (
    INDIC_PROFILES,
    LATIN_NEGATORS,
    NEGATIVE_OPINIONS,
    POSITIVE_OPINIONS,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "lingualens_sentiment.joblib"
METRICS_PATH = ROOT / "models" / "lingualens_metrics.json"


def multilingual_lexical_sentiment(text: str, lang_code: str = "en") -> tuple[str, float]:
    """
    Evaluate holistic polarity across English, Indic scripts, and code-mixed text.
    Returns (label, confidence).
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return "Neutral", 0.50

    pos_hits = 0
    neg_hits = 0

    # 1. Latin / English / Romanized tokens
    tokens = re.findall(r"[A-Za-z']+", cleaned.lower())
    for i, tok in enumerate(tokens):
        negated = i > 0 and tokens[i - 1] in LATIN_NEGATORS
        if tok in POSITIVE_OPINIONS:
            if negated:
                neg_hits += 1
            else:
                pos_hits += 1
        elif tok in NEGATIVE_OPINIONS:
            if negated:
                pos_hits += 1
            else:
                neg_hits += 1

    # 2. Native Indic phrase hits
    base_lang = lang_code.split("-")[0]
    profiles_to_check = (
        [INDIC_PROFILES[base_lang]]
        if base_lang in INDIC_PROFILES
        else list(INDIC_PROFILES.values())
    )
    for prof in profiles_to_check:
        has_neg = any(n in cleaned for n in prof["negators"])
        matched_neg = [p for p in prof["negative"] if p in cleaned]
        matched_pos = [p for p in prof["positive"] if p in cleaned]

        # Longer phrases already encode negation (e.g. "पसंद नहीं")
        neg_hits += len(matched_neg)
        for p in matched_pos:
            if any(n in p for n in prof["negators"]):
                neg_hits += 1
            elif has_neg and not matched_neg:
                neg_hits += 1
            else:
                pos_hits += 1

    if pos_hits > 0 and neg_hits > 0:
        if abs(pos_hits - neg_hits) <= 1:
            return "Mixed", 0.68
    net = pos_hits - neg_hits
    if net > 0:
        return "Positive", round(min(0.96, 0.58 + 0.09 * net), 3)
    if net < 0:
        return "Negative", round(min(0.96, 0.58 + 0.09 * abs(net)), 3)
    return "Neutral", 0.50


def load_local_model():
    """Load trained joblib sentiment model if present; return None otherwise."""
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib

        return joblib.load(MODEL_PATH)
    except Exception:
        return None


def predict_local_model(model, text: str) -> tuple[str | None, float | None]:
    """Predict sentiment using trained local scikit-learn model."""
    if model is None or not str(text or "").strip():
        return None, None
    try:
        X = model["vectorizer"].transform([text])
        label = str(model["classifier"].predict(X)[0]).title()
        proba_fn = getattr(model["classifier"], "predict_proba", None)
        conf = float(proba_fn(X).max()) if proba_fn is not None else 0.75
        return label, round(conf, 3)
    except Exception:
        return None, None


def train_local_classifier(
    csv_path: str | Path,
    text_col: str = "text",
    label_col: str = "sentiment",
    limit: int = 20000,
    save: bool = True,
) -> dict:
    """
    Train a char+word TF-IDF + LogisticRegression multilingual sentiment model
    from any local CSV file and persist metrics + model artifact.
    """
    import joblib
    import pandas as pd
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
    from sklearn.pipeline import FeatureUnion

    df = pd.read_csv(csv_path, sep=None, engine="python")
    df = df.dropna(subset=[text_col, label_col])
    if len(df) > limit:
        df = df.sample(n=limit, random_state=42)

    X = df[text_col].astype(str)
    y = df[label_col].astype(str).str.strip().str.lower()

    # Stratify only when every class has at least 2 samples
    vc = y.value_counts()
    stratify = y if (len(vc) > 1 and vc.min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=60000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=40000)),
    ])
    Xv_train = vectorizer.fit_transform(X_train)
    Xv_test = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xv_train, y_train)

    y_pred = clf.predict(Xv_test)
    labels = sorted(set(y_test) | set(y_pred))

    metrics = {
        "model_type": "Hybrid Word+Char TF-IDF + LogisticRegression",
        "dataset": str(Path(csv_path).name),
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": vectorizer, "classifier": clf}, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics

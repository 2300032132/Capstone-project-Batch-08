"""
Local Model Lab — Zero-API Training & Evaluation Workbench.
"""

import json
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from lingualens.local_trainer import METRICS_PATH, train_local_classifier

SAMPLE_TRAIN_CSV = Path(__file__).resolve().parents[2] / "sample_data" / "training_corpus.csv"


def _load_metrics():
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def render_model_lab(palette: dict):
    st.title("Local Model Lab")
    st.caption(
        "Train and benchmark a Hybrid Word+Char TF-IDF + LogisticRegression model "
        "directly from local CSV data — no external API credentials required."
    )

    with st.container(border=True):
        st.subheader("Train Sentiment Classifier")
        mode = st.radio(
            "Training Data Source",
            ["Bundled Multilingual Training Corpus", "Upload Custom Labelled CSV"],
            horizontal=True,
        )

        if mode == "Bundled Multilingual Training Corpus":
            if SAMPLE_TRAIN_CSV.exists():
                preview = pd.read_csv(SAMPLE_TRAIN_CSV)
                st.caption(f"Bundled dataset: `{SAMPLE_TRAIN_CSV.name}` ({len(preview)} multilingual rows)")
                if st.button("Train & Evaluate Model Now", type="primary", use_container_width=True):
                    with st.spinner("Training Hybrid Word+Char TF-IDF classifier..."):
                        metrics = train_local_classifier(SAMPLE_TRAIN_CSV, text_col="text", label_col="sentiment")
                    st.success(f"Model trained! Test Accuracy: **{metrics['accuracy']:.2%}** | Macro F1: **{metrics['macro_f1']:.2%}**")
                    st.cache_resource.clear()
            else:
                st.warning("Bundled training CSV not found.")
        else:
            up_csv = st.file_uploader("Upload CSV with text and sentiment label columns", type=["csv"])
            if up_csv is not None:
                df_up = pd.read_csv(up_csv)
                c1, c2 = st.columns(2)
                txt_col = c1.selectbox("Text Column", list(df_up.columns))
                lbl_col = c2.selectbox("Label Column", list(df_up.columns))
                if st.button("Train on Uploaded CSV", type="primary", use_container_width=True):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        df_up.to_csv(tmp.name, index=False)
                        tmp_path = tmp.name
                    with st.spinner("Training classifier..."):
                        metrics = train_local_classifier(tmp_path, text_col=txt_col, label_col=lbl_col)
                    st.success(f"Model trained! Accuracy: **{metrics['accuracy']:.2%}**")
                    st.cache_resource.clear()

    st.divider()
    metrics = _load_metrics()
    if not metrics:
        st.info("No local trained metrics found yet. Click **Train & Evaluate Model Now** above to generate live benchmarks.")
        return

    st.subheader("Evaluation Benchmark")
    st.caption(f"Model: **{metrics.get('model_type', '')}** | Dataset: `{metrics.get('dataset', '')}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
    m2.metric("Macro Precision", f"{metrics.get('macro_precision', 0):.2%}")
    m3.metric("Macro Recall", f"{metrics.get('macro_recall', 0):.2%}")
    m4.metric("Macro F1", f"{metrics.get('macro_f1', 0):.2%}")
    m5.metric("Weighted F1", f"{metrics.get('weighted_f1', 0):.2%}")

    report = metrics.get("classification_report", {})
    if report:
        rows = []
        for cls_name, vals in report.items():
            if not isinstance(vals, dict):
                continue
            rows.append({
                "Class": cls_name,
                "Precision": round(float(vals.get("precision", 0)), 4),
                "Recall": round(float(vals.get("recall", 0)), 4),
                "F1-Score": round(float(vals.get("f1-score", 0)), 4),
                "Support": int(vals.get("support", 0)),
            })
        st.subheader("Per-Class Report")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    cm = metrics.get("confusion_matrix")
    labels = metrics.get("labels", [])
    if cm and labels:
        st.subheader("Confusion Matrix")
        st.dataframe(pd.DataFrame(cm, index=labels, columns=labels), use_container_width=True)

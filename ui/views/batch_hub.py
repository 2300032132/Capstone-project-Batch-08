"""
Batch & Corpus Intelligence Hub.
"""

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from lingualens.ingest import extract_document_text, split_reviews
from lingualens.pipeline import analyze_dataframe
from lingualens.report_export import build_batch_html_report

SAMPLE_CSV = Path(__file__).resolve().parents[2] / "sample_data" / "multilingual_reviews.csv"


def _compute_aspect_summary(df_res: pd.DataFrame) -> pd.DataFrame:
    counts = {}
    if "aspect_details" not in df_res.columns:
        return pd.DataFrame()
    for cell in df_res["aspect_details"].dropna():
        for pair in str(cell).split("|"):
            pair = pair.strip()
            if "=" not in pair:
                continue
            asp, sent = pair.split("=", 1)
            asp = asp.strip()
            sent = sent.strip()
            if not asp:
                continue
            rec = counts.setdefault(asp, {"Aspect": asp, "Positive": 0, "Negative": 0, "Neutral": 0, "Total": 0})
            if sent in rec:
                rec[sent] += 1
            rec["Total"] += 1
    if not counts:
        return pd.DataFrame()
    out = pd.DataFrame(counts.values()).sort_values("Total", ascending=False)
    return out


def render_batch_hub(engine, palette: dict):
    st.title("Batch & Corpus Intelligence Hub")
    st.caption("Analyze multi-review documents or spreadsheets with aspect heatmaps and HTML report export.")

    with st.container(border=True):
        c_up, c_demo = st.columns([2.2, 1], vertical_alignment="bottom")
        with c_up:
            up = st.file_uploader(
                "Upload CSV, XLSX, TXT, PDF, or DOCX",
                type=["csv", "xlsx", "txt", "pdf", "docx"],
                key="batch_hub_up",
            )
        with c_demo:
            load_sample = st.button("Load Sample Multilingual Corpus", use_container_width=True)

    if load_sample and SAMPLE_CSV.exists():
        df_sample = pd.read_csv(SAMPLE_CSV)
        with st.spinner("Analyzing bundled multilingual corpus..."):
            res_df = analyze_dataframe(
                df_sample,
                text_col="text",
                target_col="target" if "target" in df_sample.columns else None,
                model=engine.model,
                enable_transformers=engine.enable_transformers,
            )
        st.session_state.batch_hub_df = res_df
        st.session_state.batch_hub_name = "multilingual_reviews.csv"

    if up is not None:
        fname = up.name.lower()
        if fname.endswith((".txt", ".pdf", ".docx")):
            try:
                raw_text = extract_document_text(up)
                reviews = split_reviews(raw_text)
                st.info(f"Detected **{len(reviews)}** review blocks in `{up.name}`.")
                default_tgt = st.text_input("Optional Stance Target(s)", placeholder="phone, camera", key="batch_doc_tgt")
                if reviews and st.button("Analyze Document Reviews", type="primary", use_container_width=True):
                    df_in = pd.DataFrame(reviews)
                    with st.spinner(f"Analyzing {len(df_in)} reviews..."):
                        res_df = analyze_dataframe(
                            df_in,
                            text_col="text",
                            default_target=default_tgt.strip() or None,
                            model=engine.model,
                            enable_transformers=engine.enable_transformers,
                        )
                    st.session_state.batch_hub_df = res_df
                    st.session_state.batch_hub_name = up.name
            except Exception as exc:
                st.error(f"Document ingestion error: {exc}")
        else:
            try:
                df_in = pd.read_csv(up) if fname.endswith(".csv") else pd.read_excel(up)
                st.dataframe(df_in.head(5), use_container_width=True, hide_index=True)
                c1, c2, c3 = st.columns(3)
                text_col = c1.selectbox("Text Column", list(df_in.columns))
                target_col = c2.selectbox("Target Column", ["None"] + list(df_in.columns))
                max_rows = c3.slider("Max Rows", 5, max(5, min(500, len(df_in))), min(100, len(df_in)))
                if st.button("Run Batch Intelligence", type="primary", use_container_width=True):
                    df_sub = df_in.head(max_rows).dropna(subset=[text_col])
                    with st.spinner(f"Analyzing {len(df_sub)} rows..."):
                        res_df = analyze_dataframe(
                            df_sub,
                            text_col=text_col,
                            target_col=None if target_col == "None" else target_col,
                            model=engine.model,
                            enable_transformers=engine.enable_transformers,
                        )
                    st.session_state.batch_hub_df = res_df
                    st.session_state.batch_hub_name = up.name
            except Exception as exc:
                st.error(f"Dataset error: {exc}")

    res_df = st.session_state.get("batch_hub_df")
    if res_df is None or res_df.empty:
        return

    st.divider()
    total = len(res_df)
    pos = int((res_df["sentiment"] == "Positive").sum())
    neg = int((res_df["sentiment"] == "Negative").sum())
    mix = int((res_df["sentiment"] == "Mixed").sum())
    cm_cnt = int(res_df["code_mixed"].sum()) if "code_mixed" in res_df.columns else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Records", total)
    k2.metric("Positive", pos)
    k3.metric("Negative", neg)
    k4.metric("Mixed", mix)
    k5.metric("Code-Mixed Detected", cm_cnt)

    # Filters
    f1, f2 = st.columns(2)
    langs = ["All"] + sorted(res_df["language"].unique().tolist())
    sents = ["All"] + sorted(res_df["sentiment"].unique().tolist())
    sel_lang = f1.selectbox("Filter by Language", langs)
    sel_sent = f2.selectbox("Filter by Sentiment", sents)

    filtered = res_df.copy()
    if sel_lang != "All":
        filtered = filtered[filtered["language"] == sel_lang]
    if sel_sent != "All":
        filtered = filtered[filtered["sentiment"] == sel_sent]

    st.subheader("Enriched Intelligence Table")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=340)

    # Downloads
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download CSV",
        data=filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="lingualens_batch.csv",
        mime="text/csv",
        use_container_width=True,
    )
    buf = io.BytesIO()
    filtered.to_excel(buf, index=False, engine="openpyxl")
    d2.download_button(
        "Download XLSX",
        data=buf.getvalue(),
        file_name="lingualens_batch.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    d3.download_button(
        "Download HTML Report",
        data=build_batch_html_report(filtered, st.session_state.get("batch_hub_name", "Corpus")),
        file_name="lingualens_batch_report.html",
        mime="text/html",
        use_container_width=True,
    )

    # Charts & Aspect Matrix
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.subheader("Sentiment Split")
        st.bar_chart(filtered["sentiment"].value_counts())
    with ch2:
        st.subheader("Language & Code-Mix Split")
        st.bar_chart(filtered["language"].value_counts())
    with ch3:
        st.subheader("Emotion Distribution")
        st.bar_chart(filtered["primary_emotion"].value_counts())

    asp_summary = _compute_aspect_summary(filtered)
    if not asp_summary.empty:
        st.subheader("Cross-Corpus Aspect Leaderboard")
        st.dataframe(asp_summary, use_container_width=True, hide_index=True)

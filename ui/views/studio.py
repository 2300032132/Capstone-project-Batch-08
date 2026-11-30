"""
Intelligence Studio View — Single Text / Document Deep Analysis.
"""

import json
import pandas as pd
import streamlit as st

from lingualens.ingest import extract_document_text
from lingualens.report_export import build_single_html_report
from ui.theme import (
    render_circumplex_svg,
    render_emotion_bars,
    render_highlighted_text,
    sentiment_badge_html,
)

DEMO_PRESETS = {
    "English Contrastive": (
        "The camera is sharp and crisp, but the battery drains very quickly and the price feels overpriced.",
        "phone, camera, battery",
    ),
    "Hinglish (Code-Mixed)": (
        "Is phone ka camera bahut mast hai lekin battery backup ekdam bekar hai, paisa vasool nahi laga.",
        "phone, camera, battery",
    ),
    "Tenglish (Telugu-English)": (
        "Ee phone camera chala bagundi kani battery backup mathram waste, koncham slow ga undi.",
        "camera, battery",
    ),
    "Hindi (Devanagari)": (
        "इस फोन का कैमरा बहुत शानदार है लेकिन बैटरी जल्दी खत्म हो जाती है।",
        "फोन, कैमरा, बैटरी",
    ),
    "Telugu (Native)": (
        "ఈ ఫోన్ కెమెరా చాలా బాగుంది కానీ బ్యాటరీ త్వరగా అయిపోతుంది.",
        "కెమెరా, బ్యాటరీ",
    ),
    "Kannada (Native)": (
        "ಈ ಫೋನ್ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಆದರೆ ಬ್ಯಾಟರಿ ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ.",
        "ಕ್ಯಾಮೆರಾ, ಬ್ಯಾಟರಿ",
    ),
    "Sarcasm / Irony": (
        '"Great" battery that died in 1 hour! Love how the screen freezes right out of the box.',
        "battery, screen",
    ),
}


def render_studio(engine, palette: dict):
    st.title("Intelligence Studio")
    st.caption("Deep multilingual aspect, multi-target stance, 6-emotion affect, and discourse intelligence.")

    if "studio_text" not in st.session_state:
        st.session_state.studio_text = DEMO_PRESETS["English Contrastive"][0]
    if "studio_targets" not in st.session_state:
        st.session_state.studio_targets = DEMO_PRESETS["English Contrastive"][1]
    if "studio_result" not in st.session_state:
        st.session_state.studio_result = None

    # Preset chips
    st.markdown("**Quick Multilingual Presets**")
    cols = st.columns(len(DEMO_PRESETS))
    for col, (name, (sample_txt, sample_tgt)) in zip(cols, DEMO_PRESETS.items()):
        with col:
            if st.button(name, use_container_width=True, key=f"preset_{name}"):
                st.session_state.studio_text = sample_txt
                st.session_state.studio_targets = sample_tgt
                st.session_state.studio_result = engine.analyze(sample_txt, targets=sample_tgt)
                st.rerun()

    tab_text, tab_doc = st.tabs(["Text & Multi-Target Input", "Document Analysis (PDF / DOCX / TXT)"])

    with tab_text:
        with st.container(border=True):
            text_val = st.text_area(
                "Input Opinion / Review (English, Hindi, Telugu, Tamil, Kannada, or Code-Mixed)",
                value=st.session_state.studio_text,
                height=130,
                key="studio_text_box",
            )
            target_val = st.text_input(
                "Stance Targets (comma-separated for multi-target evaluation)",
                value=st.session_state.studio_targets,
                placeholder="e.g. phone, camera, battery, price",
                key="studio_target_box",
            )
            if st.button("Analyze Intelligence", type="primary", use_container_width=True, disabled=not text_val.strip()):
                st.session_state.studio_text = text_val
                st.session_state.studio_targets = target_val
                with st.spinner("Running LinguaLens pipeline..."):
                    st.session_state.studio_result = engine.analyze(text_val, targets=target_val or None)

    with tab_doc:
        with st.container(border=True):
            up = st.file_uploader("Upload TXT, PDF, or DOCX", type=["txt", "pdf", "docx"], key="studio_doc_up")
            doc_targets = st.text_input("Stance Targets (optional)", placeholder="product, service", key="studio_doc_tgt")
            if up and st.button("Extract & Analyze Document", type="primary", use_container_width=True):
                try:
                    extracted = extract_document_text(up)
                    st.session_state.studio_result = engine.analyze(extracted, targets=doc_targets or None)
                except Exception as exc:
                    st.error(f"Could not parse document: {exc}")

    res = st.session_state.studio_result
    if not res or not res.get("text"):
        return

    st.divider()
    lang_info = res["language_info"]
    affect = res["affect"]
    discourse = res["discourse"]
    stance = res["stance"]

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Language", lang_info["display"])
    k2.metric("Overall Sentiment", res["overall_sentiment"], f"{res['overall_confidence']:.0%} conf")
    k3.metric("Primary Emotion", affect["primary_emotion"])
    k4.metric("Code-Mixed", "Yes" if lang_info["is_code_mixed"] else "No", lang_info["method"])
    k5.metric("Sarcasm Risk", "Flagged" if discourse["sarcasm_flag"] else "Low", f"{discourse['sarcasm_risk']:.0%}")

    # Inline Highlighted Text + Export buttons
    st.subheader("Annotated Aspect & Discourse View")
    st.markdown(render_highlighted_text(res["text"], res["aspects"], palette), unsafe_allow_html=True)

    exp1, exp2 = st.columns(2)
    with exp1:
        st.download_button(
            "Download Interactive HTML Dossier",
            data=build_single_html_report(res),
            file_name="lingualens_dossier.html",
            mime="text/html",
            use_container_width=True,
        )
    with exp2:
        st.download_button(
            "Download Raw JSON Output",
            data=json.dumps(res, ensure_ascii=False, indent=2),
            file_name="lingualens_result.json",
            mime="application/json",
            use_container_width=True,
        )

    st.write("")
    left, right = st.columns([1.3, 1])

    with left:
        with st.container(border=True):
            st.subheader("Aspect-Based Sentiment")
            st.caption(f"Engine: {res['absa_mode']} | Sentiment source: {res['sentiment_source']}")
            if res["aspects"]:
                df_asp = pd.DataFrame([
                    {
                        "Aspect": a["aspect"],
                        "Opinion": a["opinion"],
                        "Sentiment": a["sentiment"],
                        "Confidence": f"{a['confidence']:.0%}",
                        "Method": a["source"],
                    }
                    for a in res["aspects"]
                ])
                st.dataframe(df_asp, use_container_width=True, hide_index=True)
            else:
                st.info(res.get("absa_message") or "No explicit aspect-opinion pairs matched.")

        with st.container(border=True):
            st.subheader("Multi-Target Stance Intelligence")
            if stance["targets"]:
                for t in stance["targets"]:
                    badge = sentiment_badge_html(t["label"], palette)
                    st.markdown(
                        f"**{t['target']}** &nbsp; {badge} &nbsp; "
                        f"`{t['confidence']:.0%}` — *{t['method']}*",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption(stance["method"])

    with right:
        with st.container(border=True):
            st.subheader("Affect Circumplex & 6-Emotion Profile")
            st.markdown(
                render_circumplex_svg(res["valence"], res["arousal"], affect["quadrant"], palette),
                unsafe_allow_html=True,
            )
            st.caption(f"Valence: {res['valence']:.2f} | Arousal: {res['arousal']:.2f} | Dominance: {res['dominance']:.2f}")
            st.markdown(render_emotion_bars(affect["emotions"], palette), unsafe_allow_html=True)

    # Discourse & Actionable Recommendations
    with st.container(border=True):
        st.subheader("Discourse Trajectory, Sarcasm Signals & Actionable Insights")
        d1, d2 = st.columns(2)
        with d1:
            st.write(f"**Sentiment Trajectory:** {discourse['sentiment_trajectory']}")
            if discourse["contrastive_pivots"]:
                st.write(f"**Contrastive Pivots:** {', '.join(discourse['contrastive_pivots'])}")
            if discourse["sarcasm_reasons"]:
                for reason in discourse["sarcasm_reasons"]:
                    st.warning(f"Irony cue: {reason}")
            else:
                st.caption("No irony or sarcasm contradictions flagged.")
        with d2:
            if discourse["recommendations"]:
                st.write("**Actionable Recommendations:**")
                for rec in discourse["recommendations"]:
                    st.markdown(f"- **{rec['aspect']}**: {rec['action']}")
            else:
                st.caption("No negative aspect friction requiring remediation.")

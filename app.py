"""
LinguaLens — Multilingual Aspect, Stance, Emotion & Discourse Workbench.
"""

import streamlit as st

from lingualens.local_trainer import MODEL_PATH, load_local_model
from lingualens.pipeline import LinguaLensEngine
from ui.theme import apply_studio_theme
from ui.views.architecture import render_architecture
from ui.views.batch_hub import render_batch_hub
from ui.views.compare import render_compare
from ui.views.model_lab import render_model_lab
from ui.views.studio import render_studio

st.set_page_config(
    page_title="LinguaLens • Multilingual Opinion Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_model():
    return load_local_model()


def main():
    if "ll_theme" not in st.session_state:
        st.session_state.ll_theme = "Obsidian"

    palette = apply_studio_theme(st.session_state.ll_theme)

    with st.sidebar:
        st.markdown("## 🔬 LinguaLens")
        st.caption("Multilingual Aspect, Stance & Affect Studio")
        st.divider()

        nav = st.radio(
            "Workspace",
            [
                "Intelligence Studio",
                "Head-to-Head Comparator",
                "Batch & Corpus Hub",
                "Local Model Lab",
                "Architecture & API",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        enable_tf = st.toggle(
            "Enable Transformer Models",
            value=False,
            help="When ON, loads DeBERTa (ABSA) and BART-MNLI (Stance) from HuggingFace (~2.3 GB on first run).",
        )
        theme_choice = st.selectbox("Theme", ["Obsidian", "Daylight"], index=0 if st.session_state.ll_theme == "Obsidian" else 1)
        if theme_choice != st.session_state.ll_theme:
            st.session_state.ll_theme = theme_choice
            st.rerun()

        st.divider()
        ml_model = get_cached_model()
        if MODEL_PATH.exists() and ml_model is not None:
            st.success("Local TF-IDF Model: Active")
        else:
            st.info("Engine: Fast Multilingual Hybrid")

    engine = LinguaLensEngine(model=ml_model, enable_transformers=enable_tf)

    if nav == "Intelligence Studio":
        render_studio(engine, palette)
    elif nav == "Head-to-Head Comparator":
        render_compare(engine, palette)
    elif nav == "Batch & Corpus Hub":
        render_batch_hub(engine, palette)
    elif nav == "Local Model Lab":
        render_model_lab(palette)
    else:
        render_architecture(palette)


if __name__ == "__main__":
    main()

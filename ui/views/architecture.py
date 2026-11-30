"""
Architecture & REST API Guide View.
"""

import streamlit as st


def render_architecture(palette: dict):
    st.title("Architecture & REST API")
    st.caption("How LinguaLens differentiates from standard single-language sentiment dashboards.")

    with st.container(border=True):
        st.subheader("Pipeline Blueprint")
        st.code(
            """
Input (Text / PDF / DOCX / CSV / XLSX / API JSON)
  ├─► lingualens/language_id.py     Script ratios + Hinglish/Tenglish/Tanglish/Kanglish detection
  ├─► lingualens/aspect_engine.py   Clause-dependency ABSA + EN/HI/TE/TA/KN + Code-Mixed + Optional DeBERTa
  ├─► lingualens/local_trainer.py   Zero-API Hybrid Word+Char TF-IDF + LogReg (optional)
  ├─► lingualens/stance_engine.py   Multi-target clause-grounded stance + Cross-lingual aliases + Optional BART-MNLI
  ├─► lingualens/affect_emotion.py  Valence-Arousal-Dominance (VAD) + 6-Emotion Wheel
  ├─► lingualens/discourse.py       Contrastive pivots, Irony/Sarcasm risk, Actionable recommendations
  └─► lingualens/comparator.py      Head-to-head Aspect Showdown & Interactive HTML Dossier export
            """,
            language="text",
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Key Innovations")
            st.markdown("""
- **5 Native Scripts + 4 Code-Mixed Dialects**: Full ABSA for English, Hindi, **Telugu**, Tamil, **Kannada**, plus Hinglish, Tenglish, Tanglish & Kanglish.
- **Multi-Target Stance**: Evaluate `camera, battery, price` independently in one pass with 4-way taxonomy (`Support`, `Against`, `Mixed / Conditional`, `Neutral`).
- **6-Emotion + VAD Circumplex**: Continuous Valence/Arousal/Dominance plus Joy, Trust, Surprise, Frustration, Disappointment & Concern.
- **Discourse & Sarcasm Intelligence**: Flags contrastive pivots, irony contradictions, and emits concrete remediation advice.
- **Head-to-Head Comparator & HTML Dossier**: Side-by-side showdown matrix and offline downloadable HTML reports.
            """)
    with c2:
        with st.container(border=True):
            st.subheader("Headless FastAPI Service")
            st.write("LinguaLens also ships with a REST API (`api.py`) for integration with mobile or web clients:")
            st.code(
                """# Start the REST API server
uvicorn api:app --reload --port 8000

# Example POST /analyze
curl -X POST http://127.0.0.1:8000/analyze ^
  -H "Content-Type: application/json" ^
  -d "{\\"text\\": \\"Camera is super kani battery waste\\", \\"targets\\": \\"camera, battery\\"}"
                """,
                language="bash",
            )

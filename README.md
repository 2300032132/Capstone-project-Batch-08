# LinguaLens

**Multilingual Aspect, Stance, Emotion & Discourse Intelligence Platform**

LinguaLens analyzes English, native Indic scripts (Hindi, Telugu, Tamil, Kannada), and Romanized code-mixed text (Hinglish, Tenglish, Tanglish, Kanglish) across five intelligence layers:

1. **Script & Code-Mixed Profiling** (`lingualens/language_id.py`) — Script character distribution plus Romanized Indic code-switching detection.
2. **Multilingual ABSA** (`lingualens/aspect_engine.py`) — Clause-dependency aspect-opinion linking with negation, intensifiers, span offsets for inline highlighting, and optional DeBERTa transformer enhancement.
3. **Multi-Target Stance** (`lingualens/stance_engine.py`) — Evaluates multiple comma-separated targets (`camera, battery, price`) in a single pass with cross-lingual target aliases and 4-way stance (`Support`, `Against`, `Mixed / Conditional`, `Neutral`).
4. **6-Emotion & VAD Affect** (`lingualens/affect_emotion.py`) — Continuous Valence, Arousal, Dominance plus Joy, Trust, Surprise, Frustration, Disappointment, and Concern.
5. **Discourse, Comparator & Dossiers** (`lingualens/discourse.py`, `comparator.py`, `report_export.py`) — Contrastive pivot tracking, sarcasm/irony risk cues, actionable recommendations, side-by-side entity comparison, and offline HTML dossier export.

---

## Quick Start (Windows)

```powershell
# 1. Create & activate virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit Studio
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Optional: Start the Headless REST API

```powershell
uvicorn api:app --reload --port 8000
```

### Run Automated Tests

```powershell
python tests\test_lingualens.py
```

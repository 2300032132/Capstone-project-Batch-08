"""
LinguaLens Core Analysis Pipeline.

Orchestrates:
  1. Language & code-mixing profiling
  2. Multilingual ABSA (native scripts + Romanized code-mixed + optional DeBERTa)
  3. Holistic sentiment fusion (ABSA evidence + local ML model + multilingual lexicon)
  4. Multi-target clause-grounded stance detection
  5. VAD + 6-Emotion affect profiling
  6. Discourse shifts, sarcasm risk, and actionable recommendations
"""

from .affect_emotion import compute_affect_profile
from .aspect_engine import analyze_aspects
from .discourse import analyze_discourse
from .language_id import detect_language, normalize_whitespace
from .local_trainer import (
    load_local_model,
    multilingual_lexical_sentiment,
    predict_local_model,
)
from .stance_engine import analyze_stance


def _aggregate_from_aspects(aspects: list[dict], fallback_sent: str, fallback_conf: float) -> tuple[str, float]:
    if not aspects:
        return fallback_sent, fallback_conf
    labels = [a.get("sentiment", "Neutral") for a in aspects]
    confs = [float(a.get("confidence", 0.6)) for a in aspects]
    avg_conf = round(sum(confs) / len(confs), 3)

    non_neutral = [lbl for lbl in labels if lbl != "Neutral"]
    if not non_neutral:
        return fallback_sent, round(max(avg_conf, fallback_conf), 3)
    unique = set(non_neutral)
    if unique == {"Positive"}:
        return "Positive", avg_conf
    if unique == {"Negative"}:
        return "Negative", avg_conf
    return "Mixed", avg_conf


class LinguaLensEngine:
    """Stateful orchestrator holding optional ML model and transformer toggle."""

    def __init__(self, model=None, enable_transformers: bool = False):
        self.model = model if model is not None else load_local_model()
        self.enable_transformers = enable_transformers

    def analyze(self, text: str, targets: str | list[str] | None = None) -> dict:
        cleaned = normalize_whitespace(text)
        if not cleaned:
            return _empty_analysis(targets)

        # 1. Language & script profile
        lang_info = detect_language(cleaned)
        lang_code = lang_info["code"]

        # 2. Multilingual lexical baseline
        lex_sent, lex_conf = multilingual_lexical_sentiment(cleaned, lang_code)

        # 3. Aspect-Based Sentiment Analysis
        absa = analyze_aspects(
            cleaned,
            lang_code=lang_code,
            enable_transformers=self.enable_transformers,
        )
        aspects = absa["aspects"]

        # 4. Trained local classifier (if available)
        ml_sent, ml_conf = predict_local_model(self.model, cleaned)

        # 5. Sentiment fusion: ABSA > ML > Lexical
        if aspects:
            overall_sent, overall_conf = _aggregate_from_aspects(aspects, lex_sent, lex_conf)
            sent_source = "ABSA evidence aggregation"
        elif ml_sent is not None:
            overall_sent = ml_sent
            overall_conf = ml_conf if ml_conf is not None else lex_conf
            sent_source = "Local TF-IDF + LogReg model"
        else:
            overall_sent = lex_sent
            overall_conf = lex_conf
            sent_source = "Multilingual lexical engine"

        # 6. Multi-target stance
        stance_info = analyze_stance(
            cleaned,
            targets=targets,
            aspects=aspects,
            overall_sentiment=overall_sent,
            overall_conf=overall_conf,
            enable_transformers=self.enable_transformers,
        )

        # 7. Affect (VAD + 6-Emotion wheel)
        affect = compute_affect_profile(cleaned, overall_sent, overall_conf, aspects)

        # 8. Discourse, sarcasm & recommendations
        discourse = analyze_discourse(cleaned, aspects)

        # 9. Evidence chains
        evidence = [
            f"{a['aspect']} → {a['opinion']} → {a['sentiment']} ({a['confidence']:.0%})"
            for a in aspects
        ]

        return {
            "text": cleaned,
            "language": lang_code,
            "language_info": lang_info,
            "overall_sentiment": overall_sent,
            "overall_confidence": round(float(overall_conf), 3),
            "sentiment_source": sent_source,
            "aspects": aspects,
            "absa_mode": absa["engine"],
            "absa_message": absa["message"],
            "stance": stance_info,
            "valence": affect["valence"],
            "arousal": affect["arousal"],
            "dominance": affect["dominance"],
            "affect": affect,
            "discourse": discourse,
            "evidence": evidence,
            "ml_model_active": self.model is not None,
        }


def _empty_analysis(targets) -> dict:
    return {
        "text": "",
        "language": "unknown",
        "language_info": detect_language(""),
        "overall_sentiment": "Neutral",
        "overall_confidence": 0.5,
        "sentiment_source": "none",
        "aspects": [],
        "absa_mode": "none",
        "absa_message": "No text provided.",
        "stance": analyze_stance("", targets=targets),
        "valence": 0.5,
        "arousal": 0.24,
        "dominance": 0.35,
        "affect": compute_affect_profile("", "Neutral", 0.5, []),
        "discourse": analyze_discourse("", []),
        "evidence": [],
        "ml_model_active": False,
    }


def analyze_text(
    text: str,
    target: str | list[str] | None = None,
    model=None,
    enable_transformers: bool = False,
) -> dict:
    """Stateless convenience entry point."""
    engine = LinguaLensEngine(model=model, enable_transformers=enable_transformers)
    return engine.analyze(text, targets=target)


def analyze_dataframe(
    df,
    text_col: str,
    target_col: str | None = None,
    default_target: str | None = None,
    model=None,
    enable_transformers: bool = False,
):
    """Run LinguaLens across a pandas DataFrame and return enriched rows."""
    import pandas as pd

    engine = LinguaLensEngine(model=model, enable_transformers=enable_transformers)
    rows = []

    for _, row in df.iterrows():
        text_val = str(row[text_col]) if pd.notna(row[text_col]) else ""
        tgt_val = (
            str(row[target_col])
            if (target_col and target_col in df.columns and pd.notna(row[target_col]))
            else default_target
        )
        res = engine.analyze(text_val, targets=tgt_val)
        st_data = res["stance"]
        affect = res["affect"]
        disc = res["discourse"]

        rows.append({
            "text": res["text"],
            "language": res["language_info"]["display"],
            "lang_code": res["language"],
            "code_mixed": res["language_info"]["is_code_mixed"],
            "sentiment": res["overall_sentiment"],
            "confidence": res["overall_confidence"],
            "primary_emotion": affect["primary_emotion"],
            "valence": affect["valence"],
            "arousal": affect["arousal"],
            "dominance": affect["dominance"],
            "stance": st_data["label"],
            "stance_conf": st_data["confidence"],
            "target": st_data["target"],
            "sarcasm_flag": disc["sarcasm_flag"],
            "trajectory": disc["sentiment_trajectory"],
            "aspects": "; ".join(a["aspect"] for a in res["aspects"]),
            "aspect_details": " | ".join(
                f"{a['aspect']}={a['sentiment']}" for a in res["aspects"]
            ),
            "evidence": " | ".join(res["evidence"]),
        })

    return pd.DataFrame(rows)

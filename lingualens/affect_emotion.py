"""
Multi-dimensional Affect (Valence, Arousal, Dominance) & 6-Emotion Profiler.

Unlike simplistic length-based estimators, this module computes:
  - Valence (0..1): polarity strength weighted by intensifiers, diminishers,
    and aspect polarity balance.
  - Arousal (0..1): emotional activation from exclamations, capitalization,
    high-energy lexical cues, and strong opinion density.
  - Dominance (0..1): assertiveness / agency from recommendation verbs,
    modal strength, and decisive stance markers.
  - 6-Emotion Distribution: Joy, Trust, Surprise, Frustration, Disappointment, Concern.
"""

import re

_HIGH_AROUSAL_TERMS = {
    "love", "hate", "amazing", "awesome", "terrible", "horrible", "worst",
    "best", "fantastic", "furious", "unacceptable", "incredible", "broken",
    "crashes", "overheats", "disaster", "brilliant", "outstanding", "useless",
    "bahut", "keka", "semma", "sakkath", "bakwas", "chetha",
    "शानदार", "कमाल", "घटिया", "बेकार", "అద్భుతం", "చెత్త", "அருமையான", "மோசமான",
}

_ASSERTIVE_TERMS = {
    "recommend", "avoid", "must", "never", "definitely", "strongly",
    "insist", "demand", "return", "returned", "refund", "switch", "buy",
    "worth", "regret", "endorse", "support", "oppose",
    "सिफारिश", "समर्थन", "विरोध", "பரிந்துரைக்கிறேன்", "எதிர்க்கிறேன்",
}

_EMOTION_LEXICON = {
    "Joy": {
        "love", "loved", "happy", "amazing", "awesome", "wonderful", "fantastic",
        "superb", "brilliant", "delighted", "excellent", "great", "perfect",
        "mast", "keka", "semma", "sakkath", "bagundi", "baagundi", "nalla",
        "शानदार", "कमाल", "अच्छा", "अच्छी", "बढ़िया", "బాగుంది", "అద్భుతం",
        "சிறந்த", "அருமையான", "நல்ல", "ಚೆನ್ನಾಗಿದೆ",
    },
    "Trust": {
        "reliable", "durable", "solid", "sturdy", "recommend", "recommended",
        "worth", "value", "consistent", "dependable", "trustworthy", "support",
        "विश्वसनीय", "मजबूत", "सिफारिश", "समर्थन", "నమ్మకమైన", "நம்பகமான",
        "பரிந்துரைக்கிறேன்", "ನಂಬಲರ್ಹ",
    },
    "Surprise": {
        "unexpected", "unexpectedly", "shocked", "surprised", "surprising",
        "unbelievable", "wow", "suddenly", "impressed", "impressive", "astonishing",
        "अचानक", "हैरान", "आश्चर्य", "ఆశ్చర్యం", "ஆச்சரியம்",
    },
    "Frustration": {
        "annoying", "horrible", "terrible", "awful", "hate", "hated", "worst",
        "useless", "broken", "crashes", "freezes", "laggy", "overheats", "rude",
        "bakwas", "bekar", "chetha", "mosam", "kalape",
        "घटिया", "बेकार", "खराब", "परेशान", "చెత్త", "బాగాలేదు", "மோசமான", "ಕಳಪೆ",
    },
    "Disappointment": {
        "disappointing", "disappointed", "regret", "underwhelming", "poor",
        "weak", "dim", "blurry", "mediocre", "returned", "waste", "baledu",
        "निराश", "निराशाजनक", "कमजोर", "నష్టపోయాను", "ஏமாற்றம்", "ನಿರಾಸೆ",
    },
    "Concern": {
        "expensive", "overpriced", "drains", "draining", "slow", "fragile",
        "flimsy", "problem", "problems", "issue", "issues", "concern", "worried",
        "risky", "unsafe", "heavy", "heating",
        "महंगा", "समस्या", "खत्म", "खर्च", "பிரச்சனை", "సమస్య", "ಸಮಸ್ಯೆ",
    },
}


def compute_affect_profile(
    text: str,
    overall_sentiment: str,
    confidence: float,
    aspects: list[dict] | None = None,
) -> dict:
    """
    Compute continuous Valence-Arousal-Dominance (VAD) and 6-emotion scores.
    """
    aspects = aspects or []
    cleaned = str(text or "")
    tokens = re.findall(r"[\w'-]+", cleaned.lower(), flags=re.UNICODE)
    word_count = max(1, len(tokens))

    # --- 1. Valence (0.0 negative -> 0.5 neutral -> 1.0 positive) ---
    if aspects:
        pos_w = sum(float(a.get("confidence", 0.7)) for a in aspects if a.get("sentiment") == "Positive")
        neg_w = sum(float(a.get("confidence", 0.7)) for a in aspects if a.get("sentiment") == "Negative")
        total_w = pos_w + neg_w
        if total_w > 0:
            polarity_balance = (pos_w - neg_w) / total_w  # -1..+1
            valence = 0.5 + 0.42 * polarity_balance
        else:
            valence = 0.50
    else:
        shift = max(0.0, float(confidence) - 0.5) * 0.85
        if overall_sentiment == "Positive":
            valence = 0.60 + shift
        elif overall_sentiment == "Negative":
            valence = 0.40 - shift
        else:
            valence = 0.50

    # --- 2. Arousal (activation level) ---
    exclamations = cleaned.count("!")
    questions = cleaned.count("?")
    caps_words = sum(1 for w in re.findall(r"\b[A-Z]{2,}\b", cleaned) if len(w) >= 2)
    high_hits = sum(1 for t in tokens if t in _HIGH_AROUSAL_TERMS)
    intensity_density = min(1.0, (high_hits * 2.2) / max(4, word_count))

    arousal = (
        0.24
        + 0.34 * intensity_density
        + min(0.22, exclamations * 0.08)
        + min(0.08, questions * 0.04)
        + min(0.14, caps_words * 0.05)
        + (0.08 if overall_sentiment in {"Positive", "Negative", "Mixed"} else 0.0)
    )

    # --- 3. Dominance (assertiveness / decision clarity) ---
    assertive_hits = sum(1 for t in tokens if t in _ASSERTIVE_TERMS)
    aspect_clarity = min(0.20, len(aspects) * 0.05)
    dominance = (
        0.35
        + min(0.30, assertive_hits * 0.12)
        + aspect_clarity
        + (max(0.0, float(confidence) - 0.5) * 0.30)
    )

    # --- 4. Emotion profile ---
    raw_emotions = {}
    for emotion, lex in _EMOTION_LEXICON.items():
        hits = sum(1 for t in tokens if t in lex)
        # Also allow substring matching for Indic phrases
        if hits == 0:
            low_text = cleaned.lower()
            hits = sum(1 for term in lex if not term.isascii() and term in low_text)
        raw_emotions[emotion] = float(hits)

    # Prior smoothing from overall polarity when specific emotion hits are sparse
    if sum(raw_emotions.values()) == 0:
        if overall_sentiment == "Positive":
            raw_emotions["Joy"] = 0.6
            raw_emotions["Trust"] = 0.4
        elif overall_sentiment == "Negative":
            raw_emotions["Frustration"] = 0.55
            raw_emotions["Disappointment"] = 0.45
        elif overall_sentiment == "Mixed":
            raw_emotions["Trust"] = 0.35
            raw_emotions["Concern"] = 0.40
            raw_emotions["Surprise"] = 0.25
        else:
            raw_emotions["Trust"] = 0.25
            raw_emotions["Concern"] = 0.15

    total_emo = sum(raw_emotions.values())
    if total_emo > 0:
        emotions = {k: round(v / total_emo, 3) for k, v in raw_emotions.items()}
    else:
        emotions = {k: 0.0 for k in raw_emotions}

    primary_emotion = max(emotions, key=emotions.get) if total_emo > 0 else "Calm / Neutral"

    # Quadrant label on Russell's Circumplex
    if valence >= 0.55 and arousal >= 0.50:
        quadrant = "Excited / Delighted"
    elif valence >= 0.55:
        quadrant = "Satisfied / Calm"
    elif valence <= 0.45 and arousal >= 0.50:
        quadrant = "Agitated / Frustrated"
    elif valence <= 0.45:
        quadrant = "Disappointed / Fatigued"
    else:
        quadrant = "Balanced / Analytical"

    return {
        "valence": round(max(0.0, min(1.0, valence)), 3),
        "arousal": round(max(0.0, min(1.0, arousal)), 3),
        "dominance": round(max(0.0, min(1.0, dominance)), 3),
        "quadrant": quadrant,
        "primary_emotion": primary_emotion,
        "emotions": emotions,
    }

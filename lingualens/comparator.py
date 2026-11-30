"""
Head-to-Head Text & Aspect Comparator.

Compares two opinion texts (or two product/entity descriptions) side-by-side:
  - Overall sentiment, confidence, VAD deltas
  - Emotion shift
  - Aspect-by-Aspect Win / Loss / Tie matrix
  - Stance divergence toward shared targets
"""

from .pipeline import LinguaLensEngine

_SENTIMENT_SCORE = {"Positive": 1.0, "Mixed": 0.0, "Neutral": 0.0, "Negative": -1.0}


def compare_texts(
    text_a: str,
    text_b: str,
    label_a: str = "Source A",
    label_b: str = "Source B",
    targets: str | list[str] | None = None,
    engine: LinguaLensEngine | None = None,
) -> dict:
    """Compare two texts across aspect polarity, affect, stance, and discourse."""
    eng = engine or LinguaLensEngine()
    res_a = eng.analyze(text_a, targets=targets)
    res_b = eng.analyze(text_b, targets=targets)

    map_a = {a["aspect"].lower(): a for a in res_a["aspects"]}
    map_b = {a["aspect"].lower(): a for a in res_b["aspects"]}
    all_aspects = sorted(set(map_a) | set(map_b))

    aspect_matrix = []
    wins_a = 0
    wins_b = 0

    for asp in all_aspects:
        item_a = map_a.get(asp)
        item_b = map_b.get(asp)
        score_a = _SENTIMENT_SCORE.get(item_a["sentiment"], 0.0) if item_a else None
        score_b = _SENTIMENT_SCORE.get(item_b["sentiment"], 0.0) if item_b else None

        if score_a is not None and score_b is not None:
            if score_a > score_b:
                winner = label_a
                wins_a += 1
            elif score_b > score_a:
                winner = label_b
                wins_b += 1
            else:
                winner = "Tie"
        elif score_a is not None:
            winner = f"Only in {label_a}"
            if score_a > 0:
                wins_a += 1
        else:
            winner = f"Only in {label_b}"
            if score_b and score_b > 0:
                wins_b += 1

        aspect_matrix.append({
            "aspect": asp,
            f"{label_a} Sentiment": item_a["sentiment"] if item_a else "—",
            f"{label_a} Opinion": item_a["opinion"] if item_a else "—",
            f"{label_b} Sentiment": item_b["sentiment"] if item_b else "—",
            f"{label_b} Opinion": item_b["opinion"] if item_b else "—",
            "Advantage": winner,
        })

    valence_delta = round(res_b["valence"] - res_a["valence"], 3)
    arousal_delta = round(res_b["arousal"] - res_a["arousal"], 3)
    dominance_delta = round(res_b["dominance"] - res_a["dominance"], 3)

    if wins_a > wins_b or (wins_a == wins_b and res_a["valence"] > res_b["valence"] + 0.05):
        overall_winner = label_a
    elif wins_b > wins_a or (wins_a == wins_b and res_b["valence"] > res_a["valence"] + 0.05):
        overall_winner = label_b
    else:
        overall_winner = "Balanced / Tie"

    return {
        "label_a": label_a,
        "label_b": label_b,
        "result_a": res_a,
        "result_b": res_b,
        "aspect_matrix": aspect_matrix,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "overall_advantage": overall_winner,
        "deltas": {
            "valence": valence_delta,
            "arousal": arousal_delta,
            "dominance": dominance_delta,
        },
    }

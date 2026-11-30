"""
Discourse Intelligence: Contrastive Shifts, Sarcasm/Irony Cues & Actionable Insights.

Detects:
  1. Contrastive pivots ('but', 'however', 'लेकिन', 'కానీ', 'ஆனால்', 'ಆದರೆ')
     and sentiment trajectory across clauses (e.g., Positive -> Negative).
  2. Sarcasm / Irony risk cues (quoted praise, 'great job breaking', positive cue +
     malfunction/refund/waste outcome, excessive punctuation contrast).
  3. Actionable engineering/product recommendations mapped from negative aspects.
"""

import re

_CONTRAST_MARKERS = re.compile(
    r"\b(?:but|however|although|though|yet|except|unfortunately|whereas|while|"
    r"lekin|magar|par|kani|kaani|aana|aadre)\b"
    r"|(?:लेकिन|मगर|पर|हालांकि|फिर भी|కానీ|అయితే|ஆனால்|என்றாலும்|ಆದರೆ)",
    re.IGNORECASE,
)

_SARCASM_PATTERNS = [
    (r'["“\'](?:great|amazing|awesome|wonderful|best|perfect|love)["”\']', "Quoted praise often indicates irony"),
    (r"\b(?:thanks for nothing|great job (?:breaking|ruining)|just what i needed|yeah right|sure thing)\b", "Idiomatic ironic phrase detected"),
    (r"\b(?:love|amazing|awesome|great|fantastic|best)\b.{0,45}\b(?:broke|broken|died|dead|crash|crashes|refund|waste|useless|worst|hour|minutes)\b", "Praise juxtaposed directly with failure/malfunction"),
    (r"\b(?:broke|broken|died|crashes|useless|garbage|trash)\b.{0,45}\b(?:love it|great job|amazing|brilliant|wow)\b", "Failure juxtaposed with celebratory exclamation"),
]

_RECOMMENDATION_MAP = {
    "battery": "Optimize background power consumption, thermal throttling, or battery capacity.",
    "बैटरी": "Optimize background power consumption, thermal throttling, or battery capacity.",
    "బ్యాటరీ": "Optimize background power consumption, thermal throttling, or battery capacity.",
    "பேட்டரி": "Optimize background power consumption, thermal throttling, or battery capacity.",
    "ಬ್ಯಾಟರಿ": "Optimize background power consumption, thermal throttling, or battery capacity.",
    "camera": "Audit low-light image processing, autofocus stability, and lens calibration.",
    "कैमरा": "Audit low-light image processing, autofocus stability, and lens calibration.",
    "కెమెరా": "Audit low-light image processing, autofocus stability, and lens calibration.",
    "கேமரா": "Audit low-light image processing, autofocus stability, and lens calibration.",
    "ಕ್ಯಾಮೆರಾ": "Audit low-light image processing, autofocus stability, and lens calibration.",
    "price": "Re-evaluate pricing tier, value bundling, or promotional positioning.",
    "कीमत": "Re-evaluate pricing tier, value bundling, or promotional positioning.",
    "ధర": "Re-evaluate pricing tier, value bundling, or promotional positioning.",
    "விலை": "Re-evaluate pricing tier, value bundling, or promotional positioning.",
    "ಬೆಲೆ": "Re-evaluate pricing tier, value bundling, or promotional positioning.",
    "performance": "Profile CPU/RAM bottlenecks, frame drops, and thermal management.",
    "परफॉर्मेंस": "Profile CPU/RAM bottlenecks, frame drops, and thermal management.",
    "செயல்திறன்": "Profile CPU/RAM bottlenecks, frame drops, and thermal management.",
    "display": "Inspect panel brightness, color calibration, and touch responsiveness.",
    "screen": "Inspect panel brightness, color calibration, and touch responsiveness.",
    "डिस्प्ले": "Inspect panel brightness, color calibration, and touch responsiveness.",
    "service": "Review support SLA, agent responsiveness, and replacement turnaround.",
    "delivery": "Audit logistics partner reliability, packaging, and delivery ETA accuracy.",
    "software": "Prioritize bug-fix patches, UI smoothness, and crash telemetry.",
}


def analyze_discourse(text: str, aspects: list[dict] | None = None) -> dict:
    """
    Analyze discourse shifts, sarcasm risk, and actionable recommendations.
    """
    cleaned = str(text or "").strip()
    aspects = aspects or []

    # 1. Contrastive pivots
    pivots = [m.group(0) for m in _CONTRAST_MARKERS.finditer(cleaned)]
    clauses = [c.strip() for c in _CONTRAST_MARKERS.split(cleaned) if c.strip()]

    # Track sentiment flow across aspects in order of appearance
    sentiment_flow = [a.get("sentiment", "Neutral") for a in aspects if a.get("sentiment")]
    has_contrastive_shift = bool(pivots) and len(set(sentiment_flow)) > 1
    trajectory = " → ".join(sentiment_flow) if sentiment_flow else ("Contrastive" if pivots else "Uniform")

    # 2. Sarcasm / irony signals
    sarcasm_reasons = []
    for pattern, reason in _SARCASM_PATTERNS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            sarcasm_reasons.append(reason)

    if cleaned.count("!") >= 3 and any(a.get("sentiment") == "Negative" for a in aspects):
        sarcasm_reasons.append("High exclamation intensity alongside negative aspect outcome")

    sarcasm_score = min(1.0, len(sarcasm_reasons) * 0.38)
    sarcasm_flag = sarcasm_score >= 0.38

    # 3. Actionable recommendations for negative aspects
    recommendations = []
    seen_recs = set()
    for a in aspects:
        if a.get("sentiment") != "Negative":
            continue
        asp = str(a.get("aspect", "")).lower().strip()
        rec = _RECOMMENDATION_MAP.get(asp)
        if not rec:
            rec = f"Investigate recurring user friction around '{a.get('aspect', asp)}' (opinion: '{a.get('opinion', '')}')."
        if rec not in seen_recs:
            seen_recs.add(rec)
            recommendations.append({"aspect": a.get("aspect", asp), "action": rec})

    return {
        "contrastive_pivots": list(dict.fromkeys(pivots)),
        "clause_count": len(clauses),
        "has_contrastive_shift": has_contrastive_shift,
        "sentiment_trajectory": trajectory,
        "sarcasm_risk": round(sarcasm_score, 2),
        "sarcasm_flag": sarcasm_flag,
        "sarcasm_reasons": sarcasm_reasons,
        "recommendations": recommendations,
    }

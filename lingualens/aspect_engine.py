"""
Unified Multilingual Aspect-Based Sentiment Analysis (ABSA) Engine.

Supports:
  - English: Clause-scoped dependency-proximity ABSA with negation & intensifiers,
    plus optional DeBERTa transformer enhancement when enabled.
  - Native Indic Scripts: Hindi (hi), Telugu (te), Tamil (ta), Kannada (kn) via
    a unified data-driven lexicon & negation scope engine.
  - Code-Mixed Indic-English: Hinglish (hi-en), Tenglish (te-en),
    Tanglish (ta-en), Kanglish (kn-en) combining English + Romanized Indic cues.

Every extracted item includes character span positions so UIs can highlight
aspects and opinions inline.
"""

from functools import lru_cache
import re

DEBERTA_MODEL_ID = "yangheng/deberta-v3-base-end2end-absa"

# ============================================================
# ENGLISH & CODE-MIXED LEXICONS
# ============================================================

ENGLISH_ASPECTS = [
    "camera", "battery", "display", "screen", "price", "design",
    "performance", "quality", "service", "delivery", "product", "phone",
    "mobile", "software", "support", "policy", "government", "movie",
    "acting", "story", "music", "sound", "speaker", "audio", "food",
    "hotel", "app", "brand", "build", "charging", "charger", "storage",
    "memory", "processor", "gpu", "cpu", "lens", "zoom", "fingerprint",
    "sensor", "wifi", "bluetooth", "network", "signal", "interface",
    "keyboard", "touch", "heating", "packaging", "warranty", "speed",
]

POSITIVE_OPINIONS = {
    "good", "great", "excellent", "amazing", "awesome", "love", "loved",
    "fast", "easy", "beautiful", "helpful", "perfect", "best", "happy",
    "recommend", "recommended", "wonderful", "fantastic", "superb", "like",
    "liked", "durable", "smooth", "clear", "comfortable", "impressive",
    "outstanding", "brilliant", "reliable", "affordable", "sharp", "bright",
    "crisp", "solid", "sturdy", "convenient", "lightweight", "premium",
    "satisfied", "worth", "value", "strong", "responsive", "snappy",
    "vibrant", "long-lasting", "super",
    # Romanized Hinglish / Tenglish / Tanglish / Kanglish positives
    "accha", "acha", "achha", "badiya", "badhiya", "mast", "shandar",
    "behtareen", "jhakas", "vasool", "bagundi", "baagundi", "keka", "thopu",
    "nalla", "nallaa", "nallarukku", "semma", "chennagide", "sakkath", "olleya",
}

NEGATIVE_OPINIONS = {
    "bad", "poor", "terrible", "awful", "hate", "hated", "slow", "difficult",
    "ugly", "worst", "sad", "broken", "disappointing", "disappointed",
    "drains", "draining", "expensive", "problem", "problems", "horrible",
    "annoying", "useless", "weak", "laggy", "dim", "unreliable", "noisy",
    "rude", "late", "poorly", "overpriced", "flimsy", "fragile", "defective",
    "faulty", "cracked", "scratched", "blurry", "freezes", "crashes",
    "overheats", "regret", "waste", "avoid", "returned", "mediocre", "dead",
    "dies", "heating", "sluggish",
    # Romanized Hinglish / Tenglish / Tanglish / Kanglish negatives
    "bakwas", "bekar", "bekaar", "kharab", "bura", "ganda", "mehenga",
    "baledu", "baaledu", "chetha", "chettha", "nachaledu", "mosam", "mokkai",
    "mokka", "seriyilla", "pidikkala", "chennagilla", "kalape", "ketta",
}

ALL_LATIN_OPINIONS = POSITIVE_OPINIONS | NEGATIVE_OPINIONS

LATIN_NEGATORS = {
    "not", "never", "no", "dont", "don't", "didnt", "didn't", "doesnt",
    "doesn't", "cannot", "cant", "can't", "wont", "won't", "isnt", "isn't",
    "wasnt", "wasn't", "arent", "aren't", "without", "neither", "hardly",
    "barely", "nahi", "nahin", "ledu", "ledhu", "illa", "illai",
}

INTENSIFIERS = {
    "very", "really", "extremely", "quite", "so", "too", "highly",
    "incredibly", "absolutely", "super", "bahut", "kaafi", "kafi",
    "chala", "chaala", "romba", "tumba", "thumba", "bilkul", "ekdam",
}

DIMINISHERS = {"slightly", "somewhat", "kinda", "koncham", "konjam", "thoda"}

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[,;।.!?]|\b(?:but|although|though|however|while|whereas|yet|and|"
    r"lekin|magar|par|kani|kaani|aana|aadre)\b"
    r"|(?:लेकिन|मगर|पर|हालांकि|फिर भी|కానీ|అయితే|ஆனால்|என்றாலும்|ಆದರೆ))",
    re.IGNORECASE,
)

# ============================================================
# UNIFIED DATA-DRIVEN INDIC LEXICON PROFILES
# ============================================================

INDIC_PROFILES = {
    "hi": {
        "name": "Hindi",
        "clause_split": r"(?:,|;|।|\.|!|\?|लेकिन|मगर|पर|हालांकि|फिर भी)",
        "negators": {"नहीं", "नही", "मत", "ना", "बिल्कुल नहीं"},
        "aspects": {
            "मोबाइल फोन": "मोबाइल", "मोबाइल": "मोबाइल", "फोन": "फोन",
            "कैमरा": "कैमरा", "डिस्प्ले": "डिस्प्ले", "स्क्रीन": "स्क्रीन",
            "बैटरी": "बैटरी", "कीमत": "कीमत", "मूल्य": "मूल्य",
            "डिजाइन": "डिजाइन", "डिज़ाइन": "डिज़ाइन", "परफॉर्मेंस": "परफॉर्मेंस",
            "प्रदर्शन": "प्रदर्शन", "स्पीड": "स्पीड", "आवाज": "आवाज",
            "आवाज़": "आवाज़", "साउंड": "साउंड", "सॉफ्टवेयर": "सॉफ्टवेयर",
            "फीचर": "फीचर", "फीचर्स": "फीचर्स", "सेवा": "सेवा",
            "सर्विस": "सर्विस", "स्टोरेज": "स्टोरेज", "कीबोर्ड": "कीबोर्ड",
        },
        "positive": {
            "बहुत अच्छा", "बहुत अच्छी", "बहुत अच्छे", "अच्छा", "अच्छी", "अच्छे",
            "शानदार", "बेहतरीन", "उत्कृष्ट", "कमाल", "बढ़िया", "बढिया",
            "सुंदर", "साफ", "स्पष्ट", "तेज़", "तेज", "आसान", "मजबूत",
            "विश्वसनीय", "पसंद है", "पसंद", "सिफारिश करता", "सिफारिश करती",
            "सिफारिश करूंगा", "सिफारिश करूंगी", "सिफारिश", "समर्थन करता",
            "समर्थन करती", "समर्थन", "लाजवाब", "जबरदस्त",
        },
        "negative": {
            "बहुत खराब", "खराब", "बुरा", "बुरी", "घटिया", "बेकार",
            "धीमा", "धीमी", "महंगा", "महंगी", "कमजोर", "कमज़ोर", "परेशान",
            "समस्याएं", "समस्याएँ", "समस्या", "गर्म", "लैग", "अटकता", "अटकती",
            "जल्दी खत्म हो जाती है", "जल्दी खत्म हो जाता है", "जल्दी खत्म",
            "खत्म हो जाती है", "खत्म हो जाता है", "निराश", "निराशाजनक",
            "अविश्वसनीय", "विरोध", "पसंद नहीं", "अच्छा नहीं", "अच्छी नहीं",
            "समर्थन नहीं करता", "समर्थन नहीं करती", "सिफारिश नहीं करता",
            "सिफारिश नहीं करती", "सिफारिश नहीं",
        },
    },
    "te": {
        "name": "Telugu",
        "clause_split": r"(?:,|;|\.|!|\?|కానీ|అయితే|మరియు)",
        "negators": {"లేదు", "కాదు", "వద్దు", "అసలు లేదు"},
        "aspects": {
            "మొబైల్ ఫోన్": "మొబైల్", "మొబైల్": "మొబైల్", "ఫోన్": "ఫోన్",
            "కెమెరా": "కెమెరా", "డిస్ప్లే": "డిస్ప్లే", "స్క్రీన్": "స్క్రీన్",
            "బ్యాటరీ": "బ్యాటరీ", "ధర": "ధర", "రేటు": "ధర",
            "డిజైన్": "డిజైన్", "పెర్ఫార్మెన్స్": "పెర్ఫార్మెన్స్", "వేగం": "వేగం",
            "సౌండ్": "సౌండ్", "వాయిస్": "వాయిస్", "సాఫ్ట్‌వేర్": "సాఫ్ట్‌వేర్",
            "సర్వీస్": "సర్వీస్", "సేవ": "సేవ", "స్టోరేజ్": "స్టోరేజ్",
        },
        "positive": {
            "చాలా బాగుంది", "బాగుంది", "బాగున్నాయి", "అద్భుతం", "అద్భుతంగా",
            "సూపర్", "కత్తి", "తోపు", "వేగంగా", "మంచిది", "మంచి",
            "నచ్చింది", "సిఫార్సు చేస్తున్నాను", "మద్దతు ఇస్తున్నాను",
            "బలంగా", "నమ్మకమైన", "విలువైన", "స్పష్టంగా",
        },
        "negative": {
            "బాగాలేదు", "బాగోలేదు", "చెత్త", "దారుణం", "నెమ్మదిగా",
            "ధర ఎక్కువ", "ఖరీదు", "బలహీనంగా", "సమస్య", "సమస్యలు",
            "త్వరగా అయిపోతుంది", "త్వరగా ఖాళీ అవుతుంది", "అయిపోతుంది",
            "వేడెక్కుతుంది", "నచ్చలేదు", "సిఫార్సు చేయను", "వ్యతిరేకిస్తున్నాను",
            "పనిచేయడం లేదు", "నిరాశ", "చాలా చెడ్డది",
        },
    },
    "ta": {
        "name": "Tamil",
        "clause_split": r"(?:,|;|\.|!|\?|ஆனால்|என்றாலும்)",
        "negators": {"இல்லை", "வில்லை", "அல்ல"},
        "aspects": {
            "மொபைல் போன்": "மொபைல்", "மொபைல்": "மொபைல்", "போன்": "போன்",
            "கேமரா": "கேமரா", "டிஸ்ப்ளே": "டிஸ்ப்ளே", "திரை": "திரை",
            "பேட்டரி": "பேட்டரி", "விலை": "விலை", "வடிவமைப்பு": "வடிவமைப்பு",
            "செயல்திறன்": "செயல்திறன்", "வேகம்": "வேகம்", "ஒலி": "ஒலி",
            "சவுண்ட்": "சவுண்ட்", "சாப்ட்வேர்": "சாப்ட்வேர்", "அம்சம்": "அம்சம்",
            "அம்சங்கள்": "அம்சங்கள்", "சேவை": "சேவை", "சேமிப்பு": "சேமிப்பு",
        },
        "positive": {
            "மிகவும் நல்ல", "நல்ல", "நன்றாக", "சிறந்த", "அருமையான",
            "அற்புதமான", "அழகான", "தெளிவான", "வேகமான", "எளிதான",
            "வலுவான", "நம்பகமான", "பிடிக்கும்", "பரிந்துரைக்கிறேன்",
            "பரிந்துரை", "ஆதரிக்கிறேன்", "ஆதரிக்கிறோம்", "சூப்பர்",
        },
        "negative": {
            "மிகவும் மோசமான", "மோசமான", "மோசம்", "மோசமாக", "மெதுவான",
            "விலை உயர்ந்த", "பலவீனமான", "பிரச்சனை", "பிரச்சினை",
            "எரிச்சலூட்டும்", "வேலை செய்யவில்லை", "விரைவாக காலியாகிறது",
            "விரைவாக தீர்ந்துவிடுகிறது", "காலியாகிறது", "நம்பகமற்ற",
            "ஆதரிக்கவில்லை", "பரிந்துரைக்கவில்லை", "பிடிக்கவில்லை",
            "நல்லதல்ல", "சிறந்ததல்ல", "எதிர்க்கிறேன்",
        },
    },
    "kn": {
        "name": "Kannada",
        "clause_split": r"(?:,|;|\.|!|\?|ಆದರೆ|ಆಗಿಯೂ)",
        "negators": {"ಇಲ್ಲ", "ಅಲ್ಲ", "ಬೇಡ"},
        "aspects": {
            "ಮೊಬೈಲ್ ಫೋನ್": "ಮೊಬೈಲ್", "ಮೊಬೈಲ್": "ಮೊಬೈಲ್", "ಫೋನ್": "ಫೋನ್",
            "ಕ್ಯಾಮೆರಾ": "ಕ್ಯಾಮೆರಾ", "ಡಿಸ್ಪ್ಲೇ": "ಡಿಸ್ಪ್ಲೇ", "ಸ್ಕ್ರೀನ್": "ಸ್ಕ್ರೀನ್",
            "ಬ್ಯಾಟರಿ": "ಬ್ಯಾಟರಿ", "ಬೆಲೆ": "ಬೆಲೆ", "ವಿನ್ಯಾಸ": "ವಿನ್ಯಾಸ",
            "ಕಾರ್ಯಕ್ಷಮತೆ": "ಕಾರ್ಯಕ್ಷಮತೆ", "ವೇಗ": "ವೇಗ", "ಧ್ವನಿ": "ಧ್ವನಿ",
            "ಸಾಫ್ಟ್‌ವೇರ್": "ಸಾಫ್ಟ್‌ವೇರ್", "ಸೇವೆ": "ಸೇವೆ", "ಸ್ಟೋರೇಜ್": "ಸ್ಟೋರೇಜ್",
        },
        "positive": {
            "ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ", "ಚೆನ್ನಾಗಿದೆ", "ಒಳ್ಳೆಯ", "ಅದ್ಭುತ", "ಸೂಪರ್",
            "ವೇಗವಾಗಿದೆ", "ಇಷ್ಟವಾಯಿತು", "ಶಿಫಾರಸು ಮಾಡುತ್ತೇನೆ", "ಬೆಂಬಲಿಸುತ್ತೇನೆ",
            "ಬಲವಾದ", "ನಂಬಲರ್ಹ", "ಮೌಲ್ಯಯುತ", "ಸ್ಪಷ್ಟವಾಗಿದೆ",
        },
        "negative": {
            "ಚೆನ್ನಾಗಿಲ್ಲ", "ಕಳಪೆ", "ಕೆಟ್ಟ", "ತುಂಬಾ ಕೆಟ್ಟ", "ನಿಧಾನ",
            "ದುಬಾರಿ", "ಬೆಲೆ ಹೆಚ್ಚು", "ಸಮಸ್ಯೆ", "ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ",
            "ಖಾಲಿಯಾಗುತ್ತದೆ", "ಬಿಸಿಯಾಗುತ್ತದೆ", "ಇಷ್ಟವಾಗಲಿಲ್ಲ",
            "ಶಿಫಾರಸು ಮಾಡುವುದಿಲ್ಲ", "ವಿರೋಧಿಸುತ್ತೇನೆ", "ನಿರಾಸೆ",
        },
    },
}


@lru_cache(maxsize=1)
def _load_deberta():
    from transformers import pipeline

    return pipeline(
        task="token-classification",
        model=DEBERTA_MODEL_ID,
        aggregation_strategy="simple",
    )


def _deduplicate(rows: list[dict]) -> list[dict]:
    seen = set()
    output = []
    for row in rows:
        key = (row["aspect"].lower(), row["opinion"].lower(), row["sentiment"])
        if key not in seen:
            seen.add(key)
            output.append(row)
    return output


def _score_latin_clause(clause: str, aspect_pos: int) -> tuple[str, str, float]:
    """Find closest opinion phrase to aspect_pos inside a clause, accounting for negation & intensifiers."""
    words = list(re.finditer(r"\b[A-Za-z][A-Za-z'-]*\b", clause))
    candidates = []

    for idx, match in enumerate(words):
        tok = match.group(0).lower()
        if tok not in ALL_LATIN_OPINIONS:
            continue

        # Look left up to 2 tokens for negators/intensifiers
        left = idx
        negated = False
        intensified = False
        diminished = False
        while left > 0 and (idx - left) < 3:
            prev_tok = words[left - 1].group(0).lower()
            if prev_tok in LATIN_NEGATORS:
                negated = not negated
                left -= 1
            elif prev_tok in INTENSIFIERS:
                intensified = True
                left -= 1
            elif prev_tok in DIMINISHERS:
                diminished = True
                left -= 1
            else:
                break

        right = idx + 1
        while right < len(words) and right <= idx + 2:
            nxt = words[right].group(0).lower()
            if nxt in {"very", "really", "quickly", "slowly", "easily", "badly", "well", "fast"}:
                right += 1
            else:
                break

        phrase = clause[words[left].start() : words[right - 1].end()]
        base_pos = tok in POSITIVE_OPINIONS
        if negated:
            sentiment = "Negative" if base_pos else "Positive"
        else:
            sentiment = "Positive" if base_pos else "Negative"

        conf = 0.84
        if intensified:
            conf = 0.92
        elif diminished:
            conf = 0.72

        dist = abs(match.start() - aspect_pos)
        candidates.append((dist, phrase, sentiment, conf))

    if not candidates:
        return "contextual mention", "Neutral", 0.55

    _, phrase, sentiment, conf = min(candidates, key=lambda x: x[0])
    return phrase, sentiment, conf


def _latin_codemix_absa(text: str) -> list[dict]:
    """Clause-aware ABSA for English and Romanized code-mixed (Hinglish/Tenglish/Tanglish/Kanglish)."""
    rows = []
    # Split into clauses while keeping track of character offsets
    clauses = []
    last = 0
    for m in _CLAUSE_SPLIT_RE.finditer(text):
        part = text[last : m.start()].strip()
        if part:
            start_idx = text.find(part, last)
            clauses.append((part, start_idx))
        last = m.end()
    tail = text[last:].strip()
    if tail:
        clauses.append((tail, text.find(tail, last)))

    last_aspects = []
    for clause, clause_offset in clauses:
        low = clause.lower()
        found_aspects = []
        for asp in ENGLISH_ASPECTS:
            for m in re.finditer(r"\b" + re.escape(asp) + r"\b", low):
                found_aspects.append((clause[m.start() : m.end()], m.start(), clause_offset + m.start(), clause_offset + m.end()))

        if not found_aspects and last_aspects:
            # Carry forward aspect if this clause has an opinion word without an explicit noun
            if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in ALL_LATIN_OPINIONS):
                found_aspects = [(a[0], 0, a[2], a[3]) for a in last_aspects]

        if not found_aspects:
            continue

        last_aspects = found_aspects
        for asp_display, local_pos, abs_start, abs_end in found_aspects:
            opinion, sentiment, conf = _score_latin_clause(clause, local_pos)
            if sentiment == "Neutral" and opinion == "contextual mention":
                # Only keep neutral mention if no other aspects found later or explicitly relevant
                rows.append({
                    "aspect": asp_display.lower(),
                    "opinion": opinion,
                    "sentiment": "Neutral",
                    "confidence": conf,
                    "start": abs_start,
                    "end": abs_end,
                    "source": "Clause-dependency ABSA",
                })
            else:
                rows.append({
                    "aspect": asp_display.lower(),
                    "opinion": opinion,
                    "sentiment": sentiment,
                    "confidence": conf,
                    "start": abs_start,
                    "end": abs_end,
                    "source": "Clause-dependency ABSA",
                })

    return _deduplicate(rows)


def _indic_absa(text: str, lang_code: str) -> list[dict]:
    """Unified ABSA for Hindi, Telugu, Tamil, and Kannada native scripts."""
    profile = INDIC_PROFILES.get(lang_code)
    if not profile:
        return []

    rows = []
    clauses = [c.strip() for c in re.split(profile["clause_split"], text) if c.strip()]
    ordered_aspects = sorted(profile["aspects"].items(), key=lambda x: len(x[0]), reverse=True)
    ordered_pos = sorted(profile["positive"], key=len, reverse=True)
    ordered_neg = sorted(profile["negative"], key=len, reverse=True)

    last_aspects = []
    search_cursor = 0

    for clause in clauses:
        clause_start = text.find(clause, search_cursor)
        if clause_start < 0:
            clause_start = 0
        search_cursor = clause_start + len(clause)

        found_aspects = []
        matched_spans = []
        for key, display in ordered_aspects:
            idx = clause.find(key)
            if idx >= 0:
                span = (idx, idx + len(key))
                if not any(s <= idx < e or idx <= s < idx + len(key) for s, e in matched_spans):
                    matched_spans.append(span)
                    found_aspects.append((key, display, idx, clause_start + idx, clause_start + idx + len(key)))

        # Find all positive and negative phrases (longest first, avoid overlapping substrings)
        opinions = []
        op_spans = []
        for polarity, lexicon in [("Negative", ordered_neg), ("Positive", ordered_pos)]:
            for phrase in lexicon:
                idx = clause.find(phrase)
                if idx >= 0:
                    end_idx = idx + len(phrase)
                    if not any(s <= idx < e or idx <= s < end_idx for s, e in op_spans):
                        op_spans.append((idx, end_idx))
                        opinions.append((idx, phrase, polarity))

        if not found_aspects and last_aspects and opinions:
            found_aspects = [(a[0], a[1], 0, a[3], a[4]) for a in last_aspects]

        if not found_aspects or not opinions:
            if found_aspects:
                last_aspects = found_aspects
            continue

        last_aspects = found_aspects
        has_generic_neg = any(neg in clause for neg in profile["negators"])

        for _, asp_display, asp_pos, abs_start, abs_end in found_aspects:
            idx, phrase, polarity = min(opinions, key=lambda x: abs(x[0] - asp_pos))
            # Explicit negative phrases (e.g., "पसंद नहीं") already encode negation
            already_negated = any(neg in phrase for neg in profile["negators"])
            if not already_negated and has_generic_neg:
                polarity = "Negative" if polarity == "Positive" else "Positive"

            rows.append({
                "aspect": asp_display,
                "opinion": phrase,
                "sentiment": polarity,
                "confidence": 0.88,
                "start": abs_start,
                "end": abs_end,
                "source": f"{profile['name']} native ABSA",
            })

    return _deduplicate(rows)


def _deberta_enhance(text: str, existing_rows: list[dict]) -> tuple[list[dict], str]:
    """Optional DeBERTa transformer enhancement for English text."""
    try:
        pipe = _load_deberta()
        entities = pipe(text)
    except Exception as exc:
        return existing_rows, f"clause-lexical (transformer unavailable: {type(exc).__name__})"

    rows = list(existing_rows)
    known = {r["aspect"].lower() for r in rows}

    for ent in entities:
        word = str(ent.get("word", "")).strip(" .,!?:;\"'")
        if len(word) < 2 or word.lower() in known:
            continue
        start = int(ent.get("start") or max(0, text.lower().find(word.lower())))
        end = int(ent.get("end") or (start + len(word)))
        raw_lbl = str(ent.get("entity_group", ent.get("entity", "Neutral"))).lower()
        sent = "Positive" if "pos" in raw_lbl else ("Negative" if "neg" in raw_lbl else "Neutral")
        opinion, lex_sent, _ = _score_latin_clause(text, start)
        if sent == "Neutral" and lex_sent != "Neutral":
            sent = lex_sent
        rows.append({
            "aspect": word,
            "opinion": opinion,
            "sentiment": sent,
            "confidence": round(float(ent.get("score", 0.85)), 3),
            "start": start,
            "end": end,
            "source": "DeBERTa ABSA transformer",
        })
        known.add(word.lower())

    return _deduplicate(rows), "DeBERTa + clause-dependency hybrid"


def analyze_aspects(
    text: str,
    lang_code: str = "en",
    enable_transformers: bool = False,
) -> dict:
    """
    Run multilingual ABSA and return structured aspect-opinion evidence.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return {"engine": "none", "supported": False, "aspects": [], "message": "No text provided."}

    base_lang = lang_code.split("-")[0]
    rows = []
    engine_name = "Clause-dependency multilingual ABSA"

    # 1. Native Indic script extraction
    if base_lang in INDIC_PROFILES:
        indic_rows = _indic_absa(cleaned, base_lang)
        rows.extend(indic_rows)
        if indic_rows:
            engine_name = f"{INDIC_PROFILES[base_lang]['name']} native ABSA"

    # 2. English or Code-Mixed Latin extraction (handles dual-script or Romanized Indic too)
    latin_rows = _latin_codemix_absa(cleaned)
    if latin_rows:
        rows.extend(latin_rows)
        if lang_code.endswith("-en"):
            engine_name = f"Code-mixed ({lang_code}) + clause ABSA"

    # 3. Optional DeBERTa transformer pass for English
    if enable_transformers and lang_code == "en":
        rows, engine_name = _deberta_enhance(cleaned, rows)

    rows = _deduplicate(rows)
    if rows:
        return {
            "engine": engine_name,
            "supported": True,
            "aspects": rows,
            "message": None,
        }

    return {
        "engine": engine_name,
        "supported": False,
        "aspects": [],
        "message": "No explicit aspect-opinion pairs matched; sentence-level intelligence still active.",
    }

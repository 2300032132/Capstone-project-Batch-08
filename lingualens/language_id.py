"""
Script profiling, language identification, and code-mixed detection.

Detects native scripts deterministically via Unicode blocks and identifies
Romanized Indic code-mixed text (Hinglish, Tenglish, Tanglish, Kanglish)
using curated transliterated function/opinion markers.
"""

import re
import unicodedata
from collections import Counter

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia",
    "si": "Sinhala",
    "ar": "Arabic",
    "he": "Hebrew",
    "th": "Thai",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "hi-en": "Hinglish (Hindi-English)",
    "te-en": "Tenglish (Telugu-English)",
    "ta-en": "Tanglish (Tamil-English)",
    "kn-en": "Kanglish (Kannada-English)",
    "unknown": "Unknown",
}

_SCRIPT_RANGES = [
    ("te", "Telugu", (0x0C00, 0x0C7F)),
    ("kn", "Kannada", (0x0C80, 0x0CFF)),
    ("ta", "Tamil", (0x0B80, 0x0BFF)),
    ("hi", "Devanagari", (0x0900, 0x097F)),
    ("bn", "Bengali", (0x0980, 0x09FF)),
    ("gu", "Gujarati", (0x0A80, 0x0AFF)),
    ("pa", "Gurmukhi", (0x0A00, 0x0A7F)),
    ("ml", "Malayalam", (0x0D00, 0x0D7F)),
    ("or", "Odia", (0x0B00, 0x0B7F)),
    ("si", "Sinhala", (0x0D80, 0x0DFF)),
    ("ar", "Arabic", (0x0600, 0x06FF)),
    ("he", "Hebrew", (0x0590, 0x05FF)),
    ("th", "Thai", (0x0E00, 0x0E7F)),
    ("zh", "CJK", (0x4E00, 0x9FFF)),
    ("ja", "Japanese", (0x3040, 0x30FF)),
    ("ko", "Hangul", (0xAC00, 0xD7AF)),
    ("ru", "Cyrillic", (0x0400, 0x04FF)),
]

# Transliterated Romanized Indic markers for code-mixed detection
_ROMANIZED_MARKERS = {
    "hi-en": {
        "bahut", "accha", "acha", "achha", "badiya", "badhiya", "mast",
        "bakwas", "bekar", "bekaar", "kharab", "nahi", "nahin", "kuch",
        "lekin", "magar", "kaafi", "kafi", "paisa", "vasool", "zyada",
        "jaldi", "bura", "dhamaaka", "shandar", "behtareen", "hai", "hain",
        "tha", "thi", "mera", "meri", "yeh", "ye", "sab", "ekdam", "bilkul",
    },
    "te-en": {
        "bagundi", "baagundi", "baledu", "baaledu", "chala", "chaala",
        "keka", "thopu", "chetha", "chettha", "waste", "kani", "kaani",
        "ledu", "ledhu", "undi", "undhi", "super", "asalu", "em", "emi",
        "naku", "naaku", "nachindi", "nachaledu", "twaraga", "dabbulu",
        "okka", "koncham", "motham", "ayipoyindi",
    },
    "ta-en": {
        "nalla", "nallaa", "nallarukku", "mosam", "romba", "semma",
        "illa", "illai", "irukku", "aana", "anaa", "konjam", "vera",
        "level", "mokkai", "mokka", "pidikkala", "pudichirukku", "seriyilla",
        "vegam", "selavu", "nambikkai", "unga", "enna",
    },
    "kn-en": {
        "chennagide", "chennagilla", "tumba", "thumba", "kalape", "sakkath",
        "bekagilla", "illa", "aadre", "adre", "bega", "khali", "olleya",
        "ketta", "ishta", "ishtavilla", "hege", "idu", "nanna",
    },
}


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and trim ends."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def language_display(code: str) -> str:
    """Convert a language or code-mix identifier into a readable label."""
    return LANGUAGE_NAMES.get(str(code).lower(), str(code).upper())


def _classify_char_script(ch: str):
    codepoint = ord(ch)
    for lang_code, script_name, (low, high) in _SCRIPT_RANGES:
        if low <= codepoint <= high:
            return lang_code, script_name
    if ch.isalpha() and "LATIN" in unicodedata.name(ch, ""):
        return "latin", "Latin"
    return None, None


def profile_scripts(text: str) -> dict:
    """Return script character counts and ratios across the input text."""
    counts = Counter()
    lang_hits = Counter()
    total_alpha = 0

    for ch in text:
        if not ch.isalpha():
            continue
        total_alpha += 1
        lang_code, script_name = _classify_char_script(ch)
        if script_name:
            counts[script_name] += 1
            lang_hits[lang_code] += 1

    if total_alpha == 0:
        return {"total_alpha": 0, "scripts": {}, "lang_hits": {}}

    ratios = {name: round(cnt / total_alpha, 3) for name, cnt in counts.most_common()}
    return {"total_alpha": total_alpha, "scripts": ratios, "lang_hits": dict(lang_hits)}


def _detect_romanized_codemix(tokens: list[str]):
    """Identify Hinglish/Tenglish/Tanglish/Kanglish when Latin tokens match markers."""
    if not tokens:
        return None, []
    token_set = set(tokens)
    best_code = None
    best_hits = []
    for code, markers in _ROMANIZED_MARKERS.items():
        hits = [t for t in tokens if t in markers]
        # Require >= 2 distinct markers or >= 15% of tokens (with at least 2 tokens)
        distinct_hits = list(dict.fromkeys(hits))
        if len(distinct_hits) >= 2 or (len(tokens) >= 3 and len(distinct_hits) >= 1 and len(hits) / len(tokens) >= 0.25):
            # Tie-break by unique matches, then total matches
            if len(distinct_hits) > len(best_hits):
                best_code = code
                best_hits = distinct_hits
    # Avoid false positive when only generic 'super'/'waste' appeared without Indic markers
    if best_code and len(best_hits) == 1 and best_hits[0] in {"super", "waste", "level"}:
        return None, []
    return best_code, best_hits


def detect_language(text: str) -> dict:
    """
    Detect language, script mix, and code-switching metadata.

    Returns dict with keys:
      code, display, is_code_mixed, primary_script, script_profile,
      codemix_markers, method
    """
    cleaned = normalize_whitespace(text)
    if not re.sub(r"[\s\d\W]", "", cleaned):
        return {
            "code": "unknown",
            "display": "Unknown",
            "is_code_mixed": False,
            "primary_script": "None",
            "script_profile": {},
            "codemix_markers": [],
            "method": "empty-or-nonalpha",
        }

    prof = profile_scripts(cleaned)
    scripts = prof["scripts"]
    lang_hits = prof["lang_hits"]

    non_latin = {k: v for k, v in lang_hits.items() if k != "latin"}
    latin_count = lang_hits.get("latin", 0)
    total_alpha = max(1, prof["total_alpha"])

    # 1. Native non-Latin script present (possibly mixed with English/Latin)
    if non_latin:
        dominant_indic = max(non_latin, key=non_latin.get)
        indic_ratio = non_latin[dominant_indic] / total_alpha
        latin_ratio = latin_count / total_alpha

        if latin_ratio >= 0.18 and dominant_indic in {"hi", "te", "ta", "kn"}:
            cm_code = f"{dominant_indic}-en"
            return {
                "code": cm_code,
                "display": language_display(cm_code),
                "is_code_mixed": True,
                "primary_script": next(iter(scripts), "Mixed"),
                "script_profile": scripts,
                "codemix_markers": ["dual-script"],
                "method": "dual-script-profile",
            }

        return {
            "code": dominant_indic,
            "display": language_display(dominant_indic),
            "is_code_mixed": latin_ratio >= 0.15,
            "primary_script": next(iter(scripts), "Unknown"),
            "script_profile": scripts,
            "codemix_markers": [],
            "method": "unicode-script-profile",
        }

    # 2. Latin-script text: check for Romanized code-mixing first
    latin_tokens = re.findall(r"[a-zA-Z']+", cleaned.lower())
    cm_code, markers = _detect_romanized_codemix(latin_tokens)
    if cm_code:
        return {
            "code": cm_code,
            "display": language_display(cm_code),
            "is_code_mixed": True,
            "primary_script": "Latin",
            "script_profile": scripts,
            "codemix_markers": markers,
            "method": "romanized-codemix-detector",
        }

    # 3. Statistical detection via langdetect when available
    if len(cleaned.split()) >= 3:
        try:
            from langdetect import DetectorFactory, detect

            DetectorFactory.seed = 42
            detected = detect(cleaned)
            if detected:
                return {
                    "code": detected,
                    "display": language_display(detected),
                    "is_code_mixed": False,
                    "primary_script": "Latin",
                    "script_profile": scripts,
                    "codemix_markers": [],
                    "method": "langdetect-seeded",
                }
        except Exception:
            pass

    # 4. Deterministic Latin fallback
    if latin_count / total_alpha >= 0.5:
        return {
            "code": "en",
            "display": "English",
            "is_code_mixed": False,
            "primary_script": "Latin",
            "script_profile": scripts,
            "codemix_markers": [],
            "method": "latin-ratio-fallback",
        }

    return {
        "code": "unknown",
        "display": "Unknown",
        "is_code_mixed": False,
        "primary_script": next(iter(scripts), "Unknown"),
        "script_profile": scripts,
        "codemix_markers": [],
        "method": "fallback",
    }

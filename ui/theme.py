"""
Oceanic Slate + Teal/Coral Studio Theme & Custom SVG/HTML Visualizers.
"""

import html
import streamlit as st

PALETTES = {
    "Obsidian": {
        "BG": "#09111A",
        "SIDEBAR": "#0D1724",
        "CARD": "#111E2E",
        "CARD_ALT": "#16263A",
        "TEXT": "#F1F5F9",
        "MUTED": "#8FA3B8",
        "BORDER": "#21354D",
        "PRIMARY": "#14B8A6",
        "SECONDARY": "#38BDF8",
        "POS": "#10B981",
        "NEG": "#F43F5E",
        "MIX": "#F59E0B",
        "NEU": "#64748B",
    },
    "Daylight": {
        "BG": "#F3F7FA",
        "SIDEBAR": "#FFFFFF",
        "CARD": "#FFFFFF",
        "CARD_ALT": "#F8FAFC",
        "TEXT": "#0F172A",
        "MUTED": "#64748B",
        "BORDER": "#DCE5EE",
        "PRIMARY": "#0D9488",
        "SECONDARY": "#0284C7",
        "POS": "#059669",
        "NEG": "#E11D48",
        "MIX": "#D97706",
        "NEU": "#475569",
    },
}


def apply_studio_theme(theme_name: str = "Obsidian") -> dict:
    """Inject studio CSS and return active color palette."""
    p = PALETTES.get(theme_name, PALETTES["Obsidian"])
    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
            background: {p["BG"]} !important;
            color: {p["TEXT"]} !important;
            font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background: {p["SIDEBAR"]} !important;
            border-right: 1px solid {p["BORDER"]} !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {p["TEXT"]} !important;
            letter-spacing: -0.02em;
        }}
        .stApp p, .stApp li, .stApp label {{ color: {p["TEXT"]}; }}
        [data-testid="stCaptionContainer"] p {{ color: {p["MUTED"]} !important; }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {p["CARD"]} !important;
            border: 1px solid {p["BORDER"]} !important;
            border-radius: 14px !important;
        }}
        [data-testid="stMetric"] {{
            background: {p["CARD"]} !important;
            border: 1px solid {p["BORDER"]} !important;
            border-radius: 12px !important;
            padding: 0.85rem 1rem !important;
        }}
        .stButton > button {{
            border-radius: 10px !important;
            border: 1px solid {p["BORDER"]} !important;
            background: {p["CARD_ALT"]} !important;
            color: {p["TEXT"]} !important;
            font-weight: 600 !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {p["PRIMARY"]}, {p["SECONDARY"]}) !important;
            color: #ffffff !important;
            border: none !important;
        }}
        .stTextArea textarea, .stTextInput input {{
            background: {p["CARD_ALT"]} !important;
            color: {p["TEXT"]} !important;
            border: 1px solid {p["BORDER"]} !important;
            border-radius: 10px !important;
        }}
        .ll-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }}
        .ll-chip {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 8px;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 3px 4px 3px 0;
        }}
        .ll-highlight-box {{
            background: {p["CARD_ALT"]};
            border: 1px solid {p["BORDER"]};
            border-radius: 12px;
            padding: 14px 16px;
            line-height: 1.75;
            font-size: 1.02rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p


def sentiment_badge_html(label: str, palette: dict) -> str:
    color = {
        "Positive": palette["POS"],
        "Negative": palette["NEG"],
        "Mixed": palette["MIX"],
        "Neutral": palette["NEU"],
        "Support": palette["POS"],
        "Against": palette["NEG"],
        "Mixed / Conditional": palette["MIX"],
    }.get(label, palette["NEU"])
    return f'<span class="ll-badge" style="background:{color}22;color:{color};border:1px solid {color}55">{html.escape(label)}</span>'


def render_highlighted_text(text: str, aspects: list[dict], palette: dict) -> str:
    """Render input text with inline color-coded aspect tags."""
    if not text:
        return ""
    spans = []
    for a in aspects:
        start = a.get("start")
        end = a.get("end")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            spans.append((start, end, a["sentiment"], a.get("opinion", "")))
    spans.sort(key=lambda x: x[0])

    # Remove overlapping spans
    clean_spans = []
    cursor = 0
    for s, e, sent, op in spans:
        if s >= cursor:
            clean_spans.append((s, e, sent, op))
            cursor = e

    chunks = []
    pos = 0
    for s, e, sent, op in clean_spans:
        if s > pos:
            chunks.append(html.escape(text[pos:s]))
        color = {"Positive": palette["POS"], "Negative": palette["NEG"], "Neutral": palette["NEU"]}.get(sent, palette["NEU"])
        token_txt = html.escape(text[s:e])
        tip = html.escape(f"{sent} ({op})")
        chunks.append(
            f'<span title="{tip}" style="background:{color}26;border-bottom:2px solid {color};'
            f'padding:1px 5px;border-radius:5px;font-weight:700">{token_txt}</span>'
        )
        pos = e
    if pos < len(text):
        chunks.append(html.escape(text[pos:]))
    return f'<div class="ll-highlight-box">{"".join(chunks)}</div>'


def render_circumplex_svg(valence: float, arousal: float, quadrant: str, palette: dict) -> str:
    """Render a 2D Valence-Arousal Circumplex SVG scatter plot."""
    cx = 30 + max(0.0, min(1.0, valence)) * 180
    cy = 210 - max(0.0, min(1.0, arousal)) * 180
    return f"""
    <svg viewBox="0 0 240 240" width="100%" style="max-width:250px;display:block;margin:auto">
      <rect x="30" y="30" width="180" height="180" rx="10" fill="{palette['CARD_ALT']}" stroke="{palette['BORDER']}"/>
      <line x1="120" y1="30" x2="120" y2="210" stroke="{palette['BORDER']}" stroke-dasharray="4 4"/>
      <line x1="30" y1="120" x2="210" y2="120" stroke="{palette['BORDER']}" stroke-dasharray="4 4"/>
      <text x="120" y="20" text-anchor="middle" fill="{palette['MUTED']}" font-size="10">High Arousal</text>
      <text x="120" y="228" text-anchor="middle" fill="{palette['MUTED']}" font-size="10">Low Arousal</text>
      <text x="22" y="124" text-anchor="end" fill="{palette['MUTED']}" font-size="10">−</text>
      <text x="220" y="124" text-anchor="start" fill="{palette['MUTED']}" font-size="10">+</text>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{palette['PRIMARY']}33"/>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{palette['PRIMARY']}" stroke="#fff" stroke-width="1.5"/>
    </svg>
    <div style="text-align:center;font-size:0.82rem;color:{palette['MUTED']};margin-top:4px">{html.escape(quadrant)}</div>
    """


def render_emotion_bars(emotions: dict, palette: dict) -> str:
    """Render compact gradient bars for the 6 emotion dimensions."""
    rows = []
    for emo, val in emotions.items():
        pct = round(float(val) * 100)
        rows.append(
            f'<div style="display:grid;grid-template-columns:115px 1fr 42px;gap:8px;align-items:center;margin:6px 0;font-size:0.84rem">'
            f'<span style="color:{palette["TEXT"]}">{html.escape(emo)}</span>'
            f'<div style="background:{palette["CARD_ALT"]};height:8px;border-radius:99px;overflow:hidden">'
            f'<div style="width:{pct}%;height:8px;background:linear-gradient(90deg,{palette["PRIMARY"]},{palette["SECONDARY"]})"></div>'
            f'</div>'
            f'<span style="color:{palette["MUTED"]};text-align:right">{pct}%</span>'
            f'</div>'
        )
    return "".join(rows)

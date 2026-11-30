"""
Standalone Interactive HTML Dossier Exporter.

Generates a self-contained, zero-dependency HTML report from single-text
or batch LinguaLens results for sharing or offline presentation.
"""

from datetime import datetime
import html


def build_single_html_report(result: dict) -> str:
    """Render a self-contained HTML intelligence dossier for one analysis result."""
    lang_info = result.get("language_info", {})
    affect = result.get("affect", {})
    stance = result.get("stance", {})
    discourse = result.get("discourse", {})
    aspects = result.get("aspects", [])
    emotions = affect.get("emotions", {})

    sent = result.get("overall_sentiment", "Neutral")
    badge_color = {
        "Positive": "#0d9488",
        "Negative": "#e11d48",
        "Mixed": "#d97706",
        "Neutral": "#475569",
    }.get(sent, "#475569")

    aspect_rows = ""
    for a in aspects:
        sc = {"Positive": "#0d9488", "Negative": "#e11d48", "Neutral": "#64748b"}.get(a["sentiment"], "#64748b")
        aspect_rows += (
            f"<tr><td><strong>{html.escape(a['aspect'])}</strong></td>"
            f"<td>{html.escape(a['opinion'])}</td>"
            f"<td><span class='pill' style='background:{sc}22;color:{sc}'>{html.escape(a['sentiment'])}</span></td>"
            f"<td>{a['confidence']:.0%}</td>"
            f"<td>{html.escape(a['source'])}</td></tr>"
        )
    if not aspect_rows:
        aspect_rows = "<tr><td colspan='5'>No explicit aspect-opinion pairs extracted.</td></tr>"

    emotion_bars = ""
    for emo, val in emotions.items():
        pct = round(float(val) * 100)
        emotion_bars += (
            f"<div class='bar-row'><span>{html.escape(emo)}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{pct}%'></div></div>"
            f"<span>{pct}%</span></div>"
        )

    stance_rows = ""
    for t in stance.get("targets", []):
        stance_rows += (
            f"<li><strong>{html.escape(t['target'])}</strong>: "
            f"{html.escape(t['label'])} ({t['confidence']:.0%}) — <em>{html.escape(t['method'])}</em></li>"
        )
    if not stance_rows:
        stance_rows = f"<li>{html.escape(stance.get('method', 'No target evaluated.'))}</li>"

    recs_html = "".join(
        f"<li><strong>{html.escape(r['aspect'])}:</strong> {html.escape(r['action'])}</li>"
        for r in discourse.get("recommendations", [])
    ) or "<li>No critical friction points detected.</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LinguaLens Intelligence Dossier</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:32px; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; padding-bottom:16px; margin-bottom:24px; }}
  .brand {{ font-size:24px; font-weight:800; color:#2dd4bf; letter-spacing:-0.5px; }}
  .meta {{ color:#94a3b8; font-size:13px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:14px; padding:20px; margin-bottom:18px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:14px; }}
  .kpi-label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .kpi-val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .pill {{ display:inline-block; padding:3px 10px; border-radius:999px; font-weight:700; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #334155; }}
  th {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .bar-row {{ display:grid; grid-template-columns:130px 1fr 48px; gap:10px; align-items:center; margin:8px 0; font-size:13px; }}
  .bar-track {{ background:#0f172a; height:8px; border-radius:99px; overflow:hidden; }}
  .bar-fill {{ background:linear-gradient(90deg,#14b8a6,#38bdf8); height:8px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="brand">LinguaLens Intelligence Dossier</div>
      <div class="meta">Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
    </div>
    <span class="pill" style="background:{badge_color}22;color:{badge_color};font-size:14px">{html.escape(sent)} ({result.get('overall_confidence',0):.0%})</span>
  </div>

  <div class="card">
    <div class="kpi-label">Analyzed Input</div>
    <p style="font-size:16px;line-height:1.6;margin:8px 0 0 0">{html.escape(result.get('text',''))}</p>
  </div>

  <div class="grid">
    <div class="kpi"><div class="kpi-label">Language</div><div class="kpi-val">{html.escape(lang_info.get('display','Unknown'))}</div></div>
    <div class="kpi"><div class="kpi-label">Primary Emotion</div><div class="kpi-val">{html.escape(affect.get('primary_emotion','Neutral'))}</div></div>
    <div class="kpi"><div class="kpi-label">Valence / Arousal</div><div class="kpi-val">{affect.get('valence',0):.2f} / {affect.get('arousal',0):.2f}</div></div>
    <div class="kpi"><div class="kpi-label">Sarcasm Risk</div><div class="kpi-val">{'Flagged' if discourse.get('sarcasm_flag') else 'Low'} ({discourse.get('sarcasm_risk',0):.0%})</div></div>
  </div>

  <div class="card">
    <h3 style="margin-top:0">Aspect-Based Sentiment</h3>
    <table>
      <thead><tr><th>Aspect</th><th>Opinion</th><th>Sentiment</th><th>Confidence</th><th>Engine</th></tr></thead>
      <tbody>{aspect_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h3 style="margin-top:0">Target-Aware Stance</h3>
    <ul>{stance_rows}</ul>
  </div>

  <div class="card">
    <h3 style="margin-top:0">6-Emotion Profile ({html.escape(affect.get('quadrant',''))})</h3>
    {emotion_bars}
  </div>

  <div class="card">
    <h3 style="margin-top:0">Discourse Trajectory &amp; Recommendations</h3>
    <p><strong>Sentiment Trajectory:</strong> {html.escape(discourse.get('sentiment_trajectory','Uniform'))}</p>
    <ul>{recs_html}</ul>
  </div>
</div>
</body>
</html>"""


def build_batch_html_report(df, source_name: str = "Batch Dataset") -> str:
    """Render a standalone HTML summary report for batch DataFrame results."""
    total = len(df)
    pos = int((df["sentiment"] == "Positive").sum()) if "sentiment" in df.columns else 0
    neg = int((df["sentiment"] == "Negative").sum()) if "sentiment" in df.columns else 0
    mix = int((df["sentiment"] == "Mixed").sum()) if "sentiment" in df.columns else 0
    neu = total - pos - neg - mix

    rows_html = ""
    for _, row in df.head(150).iterrows():
        rows_html += (
            f"<tr><td>{html.escape(str(row.get('language','')))}</td>"
            f"<td>{html.escape(str(row.get('sentiment','')))}</td>"
            f"<td>{html.escape(str(row.get('primary_emotion','')))}</td>"
            f"<td>{html.escape(str(row.get('stance','')))}</td>"
            f"<td>{html.escape(str(row.get('aspects','')))}</td>"
            f"<td>{html.escape(str(row.get('text',''))[:140])}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LinguaLens Batch Report — {html.escape(source_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:32px; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  .grid {{ display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:20px 0; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:14px; }}
  .kpi-label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .kpi-val {{ font-size:24px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#1e293b; border-radius:12px; overflow:hidden; font-size:13px; }}
  th, td {{ text-align:left; padding:10px; border-bottom:1px solid #334155; }}
  th {{ background:#0b1220; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
</style>
</head>
<body>
<div class="wrap">
  <h1 style="color:#2dd4bf;margin-bottom:4px">LinguaLens Batch Intelligence Report</h1>
  <p style="color:#94a3b8;margin-top:0">Source: {html.escape(source_name)} • Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
  <div class="grid">
    <div class="kpi"><div class="kpi-label">Total</div><div class="kpi-val">{total}</div></div>
    <div class="kpi"><div class="kpi-label">Positive</div><div class="kpi-val" style="color:#2dd4bf">{pos}</div></div>
    <div class="kpi"><div class="kpi-label">Negative</div><div class="kpi-val" style="color:#fb7185">{neg}</div></div>
    <div class="kpi"><div class="kpi-label">Mixed</div><div class="kpi-val" style="color:#fbbf24">{mix}</div></div>
    <div class="kpi"><div class="kpi-label">Neutral</div><div class="kpi-val">{neu}</div></div>
  </div>
  <table>
    <thead><tr><th>Language</th><th>Sentiment</th><th>Emotion</th><th>Stance</th><th>Aspects</th><th>Excerpt</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>
</body>
</html>"""

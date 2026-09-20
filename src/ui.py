"""Shared look of the dashboard: the control-room theme carried forward from the mid-semester frontend.

One graphite neutral ramp, one cyan accent, IBM Plex Sans/Mono, quiet hairlines, and the circular risk gauge
(the signature element of the mid-semester "factory risk command center") wherever a single risk is shown.
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Graphite ramp, one accent, toned semantic colours.
BG, SURFACE, RAISED = "#0d0f12", "#15181d", "#1b1f25"
LINE = "rgba(231,234,238,0.08)"
TEXT, TEXT_2, MUTED = "#e7eaee", "#a3abb6", "#6f7884"
ACCENT = "#4fc3d9"           # the one cyan indicator
NEUTRALS = ["#8b95a3", "#5f6874", "#454c56", "#353b44"]
HIGH, MEDIUM, LOW = "#e2685f", "#d6a54a", "#46b27f"
BAND_COLOR = {"High": HIGH, "Medium": MEDIUM, "Low": LOW}
FONT = "IBM Plex Sans, system-ui, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, monospace"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body {{ font-family: {FONT}; }}
.qa-hero {{ font-size: 52px; line-height: 1.06; font-weight: 500; letter-spacing: -0.02em; color: {TEXT}; margin: 0 0 20px; }}
.qa-stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 28px; }}
.qa-stat {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 16px 20px; }}
.qa-stat b {{ display: block; font-family: {MONO}; font-weight: 400; font-size: 24px; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.qa-stat span {{ color: {TEXT_2}; font-size: 13px; }}
.qa-card.tall {{ min-height: 176px; }}
.qa-card.mid {{ min-height: 156px; }}
.block-container {{ padding-top: 72px; padding-bottom: 64px; max-width: 1360px; }}
h1, h2, h3, h4 {{ font-family: {FONT} !important; letter-spacing: 0 !important; color: {TEXT}; }}
h1 {{ font-size: 32px !important; font-weight: 500 !important; line-height: 1.2 !important; padding: 0 0 4px !important; }}
h2 {{ font-size: 22px !important; font-weight: 500 !important; }}
h3 {{ font-size: 17px !important; font-weight: 500 !important; padding-top: 8px !important; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {MUTED} !important; }}
[data-testid="stMetricValue"] {{ font-family: {MONO}; font-variant-numeric: tabular-nums; font-weight: 400; font-size: 24px; color: {TEXT}; }}
[data-testid="stMetricLabel"] p {{ color: {TEXT_2}; font-size: 13px; }}
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 16px 20px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
[data-testid="stSidebarNav"] a {{ border-radius: 8px; min-height: 36px; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stVerticalBlockBorderWrapper"] > div {{ border-color: {LINE}; }}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{ border-radius: 8px; font-weight: 500;
  transition: background-color .15s cubic-bezier(.2,.8,.2,1), border-color .15s cubic-bezier(.2,.8,.2,1); }}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primaryFormSubmit"] {{ color: {BG}; }}
.stButton button p {{ white-space: nowrap; }}
.qa-kicker {{ color: {MUTED}; font-size: 13px; margin: 0 0 4px; }}
.qa-lead {{ color: {TEXT_2}; font-size: 16px; line-height: 1.55; max-width: 760px; margin: 0 0 24px; }}
.qa-card {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 20px 24px; height: 100%; }}
.qa-card h4 {{ font-size: 16px !important; font-weight: 500 !important; margin: 0 0 8px; padding: 0 !important; }}
.qa-card p {{ color: {TEXT_2}; font-size: 14px; line-height: 1.55; margin: 0; }}
.qa-num {{ font-family: {MONO}; font-variant-numeric: tabular-nums; }}
.qa-step {{ display: grid; grid-template-columns: 32px 1fr; gap: 12px; align-items: start; padding: 12px 0; border-top: 1px solid {LINE}; }}
.qa-step:first-child {{ border-top: 0; }}
.qa-step .n {{ font-family: {MONO}; color: {MUTED}; font-size: 13px; padding-top: 2px; }}
.qa-step b {{ font-weight: 500; color: {TEXT}; }}
.qa-step span {{ display: block; color: {TEXT_2}; font-size: 13px; margin-top: 2px; }}
.qa-gauge {{ display: flex; gap: 20px; align-items: center; }}
.qa-gauge .meta b {{ display: block; font-weight: 500; font-size: 16px; }}
.qa-gauge .meta span {{ color: {TEXT_2}; font-size: 13px; line-height: 1.5; }}
.qa-row {{ display: flex; justify-content: space-between; gap: 12px; padding: 10px 0; border-top: 1px solid {LINE}; font-size: 14px; }}
.qa-row span:first-child {{ color: {TEXT_2}; }}
.qa-row span:last-child {{ color: {TEXT}; text-align: right; }}
.qa-row span.m {{ font-family: {MONO}; font-variant-numeric: tabular-nums; }}
.qa-table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
.qa-table th {{ text-align: left; font-weight: 500; color: {MUTED}; padding: 12px 16px; border-bottom: 1px solid {LINE}; }}
.qa-table td {{ padding: 12px 16px; border-bottom: 1px solid {LINE}; color: {TEXT_2}; }}
.qa-table td:last-child {{ color: {TEXT}; }}
.qa-cm {{ display: grid; grid-template-columns: 48px 1fr 1fr; gap: 4px; font-size: 13px; }}
.qa-cm div {{ padding: 8px 6px; text-align: center; border-radius: 6px; }}
.qa-cm .h {{ color: {MUTED}; padding: 4px; }}
.qa-cm .ok {{ background: {RAISED}; color: {TEXT}; font-family: {MONO}; }}
.qa-cm .bad {{ background: rgba(226,104,95,0.12); color: {HIGH}; font-family: {MONO}; }}
.qa-cm-title {{ font-size: 14px !important; color: {TEXT}; margin: 0 0 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.qa-cm .h {{ font-size: 12px; white-space: nowrap; }}
.qa-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 4px; margin-right: 8px; vertical-align: 1px; }}
</style>
"""


def setup() -> None:
    """Injects the stylesheet and registers the Plotly template. Called once per page run."""
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, lead: str = "", kicker: str = "") -> None:
    if kicker:
        st.markdown(f'<p class="qa-kicker">{html.escape(kicker)}</p>', unsafe_allow_html=True)
    st.title(title)
    if lead:
        st.markdown(f'<p class="qa-lead">{lead}</p>', unsafe_allow_html=True)


def card(title: str, body: str, size: str = "") -> str:
    return f'<div class="qa-card {size}"><h4>{html.escape(title)}</h4><p>{body}</p></div>'


def gauge_svg(p: float, size: int = 132, label: str = "failure risk") -> str:
    """The circular risk gauge: one arc whose length is the probability, coloured by risk band."""
    from .ranking import risk_band
    band = risk_band(p)
    color = BAND_COLOR[band]
    r = size / 2 - 9
    c = 2 * 3.14159265 * r
    dash = max(0.0, min(1.0, p)) * c
    mid = size / 2
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" role="img" aria-label="{band} risk, {p:.1%}">'
            f'<circle cx="{mid}" cy="{mid}" r="{r}" fill="none" stroke="{RAISED}" stroke-width="9"/>'
            f'<circle cx="{mid}" cy="{mid}" r="{r}" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" '
            f'stroke-dasharray="{dash:.1f} {c:.1f}" transform="rotate(-90 {mid} {mid})"/>'
            f'<text x="50%" y="{mid - 2}" text-anchor="middle" fill="{TEXT}" font-family="{MONO}" font-size="{size * 0.2:.0f}">{p:.0%}</text>'
            f'<text x="50%" y="{mid + size * 0.14:.0f}" text-anchor="middle" fill="{MUTED}" font-family="{FONT}" font-size="12">{label}</text></svg>')


def gauge(p: float, title: str, detail: str, size: int = 132) -> str:
    """Gauge plus its explanation, as one HTML block."""
    return (f'<div class="qa-gauge">{gauge_svg(p, size)}<div class="meta"><b>{html.escape(title)}</b>'
            f'<span>{detail}</span></div></div>')


def rows(pairs: list[tuple[str, str]]) -> str:
    """Label / value rows; values that contain figures are set in the mono face."""
    def cls(v):
        return ' class="m"' if any(ch.isdigit() for ch in v) else ""
    return "".join(f'<div class="qa-row"><span>{html.escape(k)}</span><span{cls(v)}>{html.escape(v)}</span></div>'
                   for k, v in pairs)


def stats(items: list[tuple[str, str]]) -> str:
    return '<div class="qa-stats">' + "".join(f'<div class="qa-stat"><b>{html.escape(v)}</b><span>{html.escape(l)}</span></div>'
                                              for v, l in items) + "</div>"


def confusion(cm, name: str) -> str:
    """Confusion matrix as a quiet grid: correct cells neutral, errors in the toned red."""
    (tn, fp), (fn, tp) = cm
    return (f'<p class="qa-cm-title">{html.escape(name)}</p><div class="qa-cm">'
            f'<div class="h">Actual</div><div class="h">Pred. no</div><div class="h">Pred. fail</div>'
            f'<div class="h">No</div><div class="ok">{tn:,}</div><div class="bad">{fp:,}</div>'
            f'<div class="h">Fail</div><div class="bad">{fn:,}</div><div class="ok">{tp:,}</div></div>')


def dot(color: str) -> str:
    return f'<span class="qa-dot" style="background:{color}"></span>'


# ---- Plotly: muted grid, mono tick labels, accent only where it matters ----
_template = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family=FONT, color=TEXT_2, size=12),
    title=dict(font=dict(family=FONT, color=TEXT, size=15), x=0, xanchor="left"),
    colorway=[ACCENT] + NEUTRALS,
    xaxis=dict(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickfont=dict(family=MONO, color=MUTED, size=11),
               title=dict(font=dict(color=MUTED, size=12))),
    yaxis=dict(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickfont=dict(family=MONO, color=MUTED, size=11),
               title=dict(font=dict(color=MUTED, size=12))),
    legend=dict(font=dict(color=TEXT_2, size=12), bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.2, x=0),
    hoverlabel=dict(bgcolor=RAISED, bordercolor=LINE, font=dict(family=MONO, color=TEXT, size=12)),
    margin=dict(l=8, r=8, t=48, b=8),
))
pio.templates["control_room"] = _template
pio.templates.default = "plotly_dark+control_room"

OUTCOME_COLORS = {"No failure": NEUTRALS[1], "Failure": HIGH}

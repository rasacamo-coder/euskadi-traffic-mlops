"""Nordic editorial styles, monospace KPIs, probability bars, XAI chips, and Plotly layout."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

SEVERITY_COLORS: dict[str, str] = {
    "BAJA": "#15803d",
    "MEDIA": "#b45309",
    "ALTA": "#b91c1c",
}

EDITORIAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .block-container {
        padding-top: 2.35rem;
        padding-bottom: 2.2rem;
        max-width: 1380px;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem;
    }

    /* Sidebar brand with monogram */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 0.85rem;
        margin-bottom: 0.85rem;
    }
    .sidebar-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .sidebar-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin: 0.15rem 0 0 0;
    }
    .sidebar-section {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        font-weight: 700;
        margin: 1rem 0 0.45rem 0;
    }

    /* Pill navigation styling over Streamlit React Aria st.radio */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.25rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label[data-testid="stRadioOption"] {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 0.44rem 0.75rem !important;
        margin: 0 !important;
        width: 100%;
        transition: background-color 0.15s ease, border-color 0.15s ease;
        cursor: pointer;
    }
    section[data-testid="stSidebar"]
        div[role="radiogroup"]
        label[data-testid="stRadioOption"]:hover {
        background: #f1f5f9;
    }
    section[data-testid="stSidebar"]
        div[role="radiogroup"]
        label[data-testid="stRadioOption"][data-selected="true"] {
        background: #eff6ff !important;
        border-color: #bfdbfe !important;
    }
    section[data-testid="stSidebar"]
        div[role="radiogroup"]
        label[data-testid="stRadioOption"][data-selected="true"]
        p {
        color: #1d4ed8 !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"]
        div[role="radiogroup"]
        label[data-testid="stRadioOption"]
        > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] p {
        font-size: 0.87rem !important;
        color: #334155;
        margin: 0;
    }

    /* Compact stack for sidebar status pills */
    .status-stack {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        gap: 0.38rem;
    }

    /* Service Link Chips in sidebar */
    .service-chips {
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
    }
    .service-chip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.4rem 0.65rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        color: #1e293b !important;
        text-decoration: none !important;
        font-size: 0.79rem;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    .service-chip:hover {
        background: #ffffff;
        border-color: #94a3b8;
        color: #0f172a !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .service-port {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #475569;
        background: #e2e8f0;
        padding: 0.08rem 0.42rem;
        border-radius: 5px;
    }

    /* Signature Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #172554 100%);
        border: 1px solid #1e3a8a;
        border-radius: 14px;
        padding: 1.55rem 1.75rem;
        margin-bottom: 1.1rem;
        color: #f8fafc;
        box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.35);
    }
    .hero-eyebrow {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #93c5fd;
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(147, 197, 253, 0.3);
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
        margin: 0 0 0.5rem 0;
        color: #ffffff;
    }
    .hero-lead {
        font-size: 0.93rem;
        line-height: 1.58;
        color: #cbd5e1;
        margin: 0;
        max-width: 920px;
    }

    /* Topbar (used on subpages) */
    .topbar {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 0.85rem;
        margin-bottom: 1rem;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .topbar-title {
        font-size: 1.52rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0f172a;
        margin: 0;
        line-height: 1.2;
    }
    .topbar-sub {
        font-size: 0.87rem;
        color: #64748b;
        margin: 0.2rem 0 0 0;
    }

    /* Status pills with pulsing live indicator */
    @keyframes pulse-live {
        0% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.55); }
        70% { box-shadow: 0 0 0 6px rgba(22, 163, 74, 0); }
        100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.3rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        border: 1px solid #e2e8f0;
        background: #ffffff;
        color: #0f172a;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        display: inline-block;
        flex-shrink: 0;
    }
    .status-dot-live {
        animation: pulse-live 2.2s infinite;
    }

    /* KPI cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0f172a;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        min-height: 118px;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.71rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.48rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-note {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.25rem;
    }

    /* Numbered workflow & section cards */
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .section-step {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        display: inline-block;
        padding: 0.1rem 0.45rem;
        border-radius: 5px;
        margin-bottom: 0.45rem;
    }
    .section-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.45rem 0;
    }

    .info-callout {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #2563eb;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.86rem;
        color: #1e293b;
        line-height: 1.5;
    }
    .sev-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
    }

    /* Horizontal CSS Probability Bars */
    .prob-bars {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.55rem;
        margin: 0.7rem 0 0.3rem 0;
    }
    .prob-bar-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.5rem 0.65rem;
    }
    .prob-bar-card.active {
        background: #ffffff;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }
    .prob-bar-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.45rem;
        margin-bottom: 0.35rem;
    }
    .prob-bar-lbl {
        font-size: 0.69rem;
        font-weight: 700;
        color: #64748b;
        letter-spacing: 0.04em;
    }
    .prob-bar-pct {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.92rem;
        font-weight: 700;
        color: #0f172a;
    }
    .prob-track {
        width: 100%;
        height: 6px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* XAI Factor Chips */
    .xai-wrap {
        margin-top: 0.7rem;
        padding-top: 0.65rem;
        border-top: 1px solid #e2e8f0;
    }
    .xai-heading {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.4rem;
    }
    .xai-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
    .xai-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.28rem 0.58rem;
        font-size: 0.78rem;
        color: #1e293b;
    }
    .xai-delta-up {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 700;
        color: #1d4ed8;
    }
    .xai-delta-down {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 700;
        color: #64748b;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 1.4rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #64748b !important;
    }
</style>
"""


def inject_styles() -> None:
    st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)


def hero_banner_html(eyebrow: str, title: str, lead: str) -> str:
    return (
        '<div class="hero-banner">'
        f'<div class="hero-eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1 class="hero-title">{html.escape(title)}</h1>'
        f'<p class="hero-lead">{html.escape(lead)}</p>'
        "</div>"
    )


def kpi_card_html(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f"{note_html}"
        "</div>"
    )


def severity_badge_html(level: str) -> str:
    key = str(level or "-").upper()
    color = SEVERITY_COLORS.get(key, "#475569")
    return (
        f'<span class="sev-pill" style="background:{color}14;color:{color};'
        f'border:1px solid {color}44;">'
        f'<span class="status-dot" style="background:{color};"></span>{html.escape(key)}'
        "</span>"
    )


def status_pill_html(text: str, ok: bool) -> str:
    dot_color = "#16a34a" if ok else "#dc2626"
    pulse_cls = "status-dot status-dot-live" if ok else "status-dot"
    return (
        '<span class="status-pill">'
        f'<span class="{pulse_cls}" style="background:{dot_color};"></span>'
        f"{html.escape(text)}"
        "</span>"
    )


def probability_bars_html(
    prob_baja: float,
    prob_media: float,
    prob_alta: float,
    predicted_sev: str,
) -> str:
    items = [
        ("BAJA", float(prob_baja), SEVERITY_COLORS["BAJA"]),
        ("MEDIA", float(prob_media), SEVERITY_COLORS["MEDIA"]),
        ("ALTA", float(prob_alta), SEVERITY_COLORS["ALTA"]),
    ]
    cards: list[str] = []
    for label, pct, color in items:
        clamped = max(0.0, min(100.0, pct))
        is_winner = str(predicted_sev).upper() == label
        cls = "prob-bar-card active" if is_winner else "prob-bar-card"
        border_style = f"border-color:{color};" if is_winner else ""
        cards.append(
            f'<div class="{cls}" style="{border_style}">'
            '<div class="prob-bar-head">'
            f'<span class="prob-bar-lbl">{label}</span>'
            f'<span class="prob-bar-pct">{pct:.1f}%</span>'
            "</div>"
            '<div class="prob-track">'
            f'<div class="prob-fill" style="width:{clamped:.1f}%;background:{color};"></div>'
            "</div>"
            "</div>"
        )
    return f'<div class="prob-bars">{"".join(cards)}</div>'


def explanation_chips_html(factors: list[dict[str, Any]] | None) -> str:
    if not factors:
        return ""
    chips: list[str] = []
    for item in factors[:4]:
        feat = html.escape(str(item.get("feature", "")))
        val = html.escape(str(item.get("value", "")))
        impact_pp = float(item.get("impact", 0.0)) * 100.0
        direction = str(item.get("direction", "up"))
        sign = "+" if impact_pp >= 0 else ""
        cls = "xai-delta-up" if direction == "up" else "xai-delta-down"
        chips.append(
            '<span class="xai-chip">'
            f"<strong>{feat}:</strong> {val} "
            f'<span class="{cls}">{sign}{impact_pp:.1f} pp</span>'
            "</span>"
        )
    return (
        '<div class="xai-wrap">'
        '<div class="xai-heading">Factores clave de esta predicción (XAI)</div>'
        f'<div class="xai-chips">{"".join(chips)}</div>'
        "</div>"
    )


def apply_clean_plotly_layout(fig: Any, height: int = 440, legend_below: bool = True) -> Any:
    kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#ffffff",
        "font": {"family": "Inter, sans-serif", "color": "#0f172a", "size": 12},
        "height": height,
        "margin": {"r": 12, "t": 36 if fig.layout.title.text else 10, "l": 12, "b": 12},
    }
    if legend_below:
        kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.02,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
            "bgcolor": "rgba(255,255,255,0.92)",
        }
    fig.update_layout(**kwargs)
    return fig

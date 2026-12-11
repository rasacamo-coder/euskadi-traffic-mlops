"""Clean editorial light-theme styles, semantic status pills, KPI cards, and Plotly layout."""

from __future__ import annotations

from typing import Any

import streamlit as st

SEVERITY_COLORS: dict[str, str] = {
    "BAJA": "#15803d",
    "MEDIA": "#b45309",
    "ALTA": "#b91c1c",
}

EDITORIAL_CSS = """
<style>
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2rem;
        max-width: 1380px;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }
    .sidebar-brand {
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .sidebar-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.015em;
    }
    .sidebar-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0.2rem 0 0 0;
    }
    .sidebar-section {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        font-weight: 700;
        margin: 0.9rem 0 0.4rem 0;
    }
    .info-callout {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #2563eb;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        font-size: 0.86rem;
        color: #1e293b;
        margin-top: 0.4rem;
    }
    .prob-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.5rem;
        margin: 0.55rem 0 0.75rem 0;
    }
    .prob-cell {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
    }
    .prob-cell-label {
        font-size: 0.7rem;
        font-weight: 700;
        color: #64748b;
    }
    .prob-cell-val {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
    }
    header[data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.85);
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        color: #475569;
        padding: 0.5rem 1.1rem;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #0f172a;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #64748b !important;
    }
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
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0f172a;
        margin: 0;
        line-height: 1.2;
    }
    .topbar-sub {
        font-size: 0.88rem;
        color: #64748b;
        margin: 0.2rem 0 0 0;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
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
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.6rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-note {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    .sev-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .section-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.55rem 0;
    }
</style>
"""


def inject_styles() -> None:
    st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)


def kpi_card_html(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{note_html}"
        "</div>"
    )


def severity_badge_html(level: str) -> str:
    key = str(level or "-").upper()
    color = SEVERITY_COLORS.get(key, "#475569")
    return (
        f'<span class="sev-pill" style="background:{color}14;color:{color};'
        f'border:1px solid {color}44;">'
        f'<span class="status-dot" style="background:{color};"></span>{key}'
        "</span>"
    )


def status_pill_html(text: str, ok: bool) -> str:
    dot_color = "#16a34a" if ok else "#dc2626"
    return (
        '<span class="status-pill">'
        f'<span class="status-dot" style="background:{dot_color};"></span>{text}'
        "</span>"
    )


def apply_clean_plotly_layout(fig: Any, height: int = 440, legend_below: bool = True) -> Any:
    kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#ffffff",
        "font": {"color": "#0f172a", "size": 12},
        "height": height,
        "margin": {"r": 12, "t": 34 if fig.layout.title.text else 10, "l": 12, "b": 12},
    }
    if legend_below:
        kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.02,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
            "bgcolor": "rgba(255,255,255,0.9)",
        }
    fig.update_layout(**kwargs)
    return fig

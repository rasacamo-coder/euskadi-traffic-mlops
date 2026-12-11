"""Visual styling, semantic badges, KPI cards, and Plotly dark layout helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st

SEVERITY_COLORS: dict[str, str] = {
    "BAJA": "#22c55e",
    "MEDIA": "#f59e0b",
    "ALTA": "#ef4444",
}

CONGESTION_COLORS: dict[str, str] = {
    "FLUIDO": "#22c55e",
    "MODERADO": "#f59e0b",
    "CONGESTIONADO": "#ef4444",
}

CONTROL_ROOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 1.5rem;
        max-width: 1420px;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        padding: 0.45rem 1rem;
        border-radius: 0.45rem 0.45rem 0 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
    }
    .cc-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.35rem 0 0.75rem 0;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 0.85rem;
    }
    .cc-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .cc-subtitle {
        font-size: 0.85rem;
        color: #94a3b8;
        margin: 0.15rem 0 0 0;
    }
    .kpi-card {
        background: linear-gradient(145deg, #111827, #0f172a);
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.76rem;
        color: #38bdf8;
        margin-top: 0.2rem;
    }
    .inspector-box {
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
</style>
"""


def inject_styles() -> None:
    """Inject Control Room CSS into Streamlit."""
    st.markdown(CONTROL_ROOM_CSS, unsafe_allow_html=True)


def badge_html(label: str, color_map: dict[str, str]) -> str:
    """Render a semantic pill badge for severity or congestion level."""
    key = str(label or "-").upper()
    color = color_map.get(key, "#64748b")
    return (
        f'<span class="badge" style="background:{color}22;color:{color};'
        f'border:1px solid {color}66;">{key}</span>'
    )


def severity_badge_html(level: str) -> str:
    return badge_html(level, SEVERITY_COLORS)


def congestion_badge_html(level: str) -> str:
    return badge_html(level, CONGESTION_COLORS)


def kpi_card_html(label: str, value: str, delta: str = "") -> str:
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{delta_html}"
        "</div>"
    )


def apply_dark_plotly_layout(fig: Any, height: int = 440, legend_below: bool = True) -> Any:
    """Apply cohesive dark theme and non-overlapping legend placement to Plotly figures."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(17,24,39,0.65)",
        "font": {"color": "#e2e8f0", "size": 12},
        "height": height,
        "margin": {"r": 10, "t": 34 if fig.layout.title.text else 10, "l": 10, "b": 10},
    }
    if legend_below:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.02,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
            "bgcolor": "rgba(15,23,42,0.85)",
        }
    fig.update_layout(**layout_kwargs)
    return fig

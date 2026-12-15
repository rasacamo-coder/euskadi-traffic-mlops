"""Nordic SaaS design system, depth cards, Tornado XAI, CCTV gallery & verdict banners."""

from __future__ import annotations

import base64
import html
from typing import Any

import streamlit as st

SEVERITY_COLORS: dict[str, str] = {
    "BAJA": "#15803d",
    "MEDIA": "#b45309",
    "ALTA": "#b91c1c",
    "RUTINARIO": "#64748b",
}

_SLOT_LABELS_ES: dict[str, str] = {
    "madrugada": "Madrugada",
    "hora_punta_manana": "Hora punta mañana",
    "mediodia": "Mediodía",
    "hora_punta_tarde": "Hora punta tarde",
    "noche": "Noche",
}

_HIGHWAY_LABELS_ES: dict[str, str] = {
    "motorway": "Autopista",
    "motorway_link": "Enlace autopista",
    "trunk": "Autovía",
    "trunk_link": "Enlace autovía",
    "primary": "Red primaria",
    "primary_link": "Enlace primaria",
    "secondary": "Red secundaria",
    "tertiary": "Red local",
    "unclassified": "Vía convencional",
    "residential": "Travesía urbana",
}

EDITORIAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .stApp {
        background-color: #f8fafc;
    }
    section[data-testid="stSidebar"],
    div[data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.2rem;
        max-width: 1460px;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2rem !important;
    }

    /* Crisp white surface cards over soft #f8fafc canvas */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }

    /* Top App Bar */
    .app-brand {
        display: flex;
        align-items: center;
        gap: 0.72rem;
    }
    .app-brand-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.18;
    }
    .app-brand-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0.1rem 0 0 0;
    }
    .status-row {
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 0.45rem;
        flex-wrap: nowrap;
    }

    /* Segmented control contrast */
    div[data-testid="stSegmentedControl"] {
        background: #ffffff;
        border-radius: 10px;
    }

    /* Service Link Chips inside popover */
    .service-chips {
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
        min-width: 235px;
    }
    .service-chip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.44rem 0.68rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        color: #1e293b !important;
        text-decoration: none !important;
        font-size: 0.8rem;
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

    /* Compact Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #172554 100%);
        border: 1px solid #1e3a8a;
        border-radius: 14px;
        padding: 1.25rem 1.55rem;
        margin-bottom: 0.9rem;
        color: #f8fafc;
        box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.35);
    }
    .hero-eyebrow {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.69rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #93c5fd;
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(147, 197, 253, 0.3);
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        margin-bottom: 0.48rem;
    }
    .hero-title {
        font-size: 1.52rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
        margin: 0 0 0.4rem 0;
        color: #ffffff;
    }
    .hero-lead {
        font-size: 0.9rem;
        line-height: 1.54;
        color: #cbd5e1;
        margin: 0;
        max-width: 960px;
    }

    /* Status pills */
    @keyframes pulse-live {
        0% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.55); }
        70% { box-shadow: 0 0 0 6px rgba(22, 163, 74, 0); }
        100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.28rem 0.68rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #e2e8f0;
        background: #ffffff;
        color: #0f172a;
        white-space: nowrap;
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

    /* Bento KPI cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0f172a;
        border-radius: 11px;
        padding: 0.72rem 0.95rem;
        min-height: 108px;
        margin-bottom: 0.45rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.32rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.18;
    }
    .kpi-note {
        font-size: 0.75rem;
        color: #475569;
        margin-top: 0.22rem;
    }

    /* Bento headings & workflow cards */
    .bento-head {
        font-size: 0.94rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.01em;
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.82rem 0.95rem;
        margin-bottom: 0.55rem;
    }
    .section-step {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.69rem;
        font-weight: 700;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        display: inline-block;
        padding: 0.08rem 0.42rem;
        border-radius: 5px;
        margin-bottom: 0.35rem;
    }
    .section-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.32rem 0;
    }
    .info-callout {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #2563eb;
        border-radius: 8px;
        padding: 0.58rem 0.78rem;
        font-size: 0.79rem;
        color: #1e293b;
        line-height: 1.44;
    }
    .sev-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.36rem;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }

    /* Snapshot gallery cards & visual verdict banners */
    .capture-card {
        padding-bottom: 0.25rem;
    }
    .capture-thumb {
        width: 100%;
        height: 92px;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        color: #334155;
        font-size: 0.76rem;
        font-weight: 600;
        text-align: center;
        padding: 0.4rem;
    }
    .capture-badge-acc {
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #991b1b;
        background: #fee2e2;
        border: 1px solid #fecaca;
        border-radius: 5px;
        padding: 0.08rem 0.42rem;
    }
    .capture-badge-other {
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #92400e;
        background: #fef3c7;
        border: 1px solid #fde68a;
        border-radius: 5px;
        padding: 0.08rem 0.42rem;
    }
    .verdict-banner-ok {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #16a34a;
        border-radius: 9px;
        padding: 0.62rem 0.85rem;
        margin-bottom: 0.55rem;
        color: #14532d;
        font-size: 0.82rem;
        line-height: 1.42;
    }
    .verdict-banner-none {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #64748b;
        border-radius: 9px;
        padding: 0.62rem 0.85rem;
        margin-bottom: 0.55rem;
        color: #334155;
        font-size: 0.82rem;
        line-height: 1.42;
    }
    .telemetry-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.45rem;
        margin-top: 0.55rem;
    }
    .telemetry-cell {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.45rem 0.6rem;
    }
    .telemetry-lbl {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
    }
    .telemetry-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.96rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.12rem;
    }

    /* Horizontal CSS Probability Bars */
    .prob-bars {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.42rem;
        margin: 0.48rem 0 0.2rem 0;
    }
    .prob-bar-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.4rem 0.55rem;
    }
    .prob-bar-card.active {
        background: #ffffff;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }
    .prob-bar-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.35rem;
        margin-bottom: 0.24rem;
    }
    .prob-bar-lbl {
        font-size: 0.66rem;
        font-weight: 700;
        color: #64748b;
        letter-spacing: 0.04em;
    }
    .prob-bar-pct {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        font-weight: 700;
        color: #0f172a;
    }
    .prob-track {
        width: 100%;
        height: 5px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Divergent XAI Tornado Bars */
    .xai-wrap {
        margin-top: 0.48rem;
        padding-top: 0.48rem;
        border-top: 1px solid #e2e8f0;
    }
    .xai-heading-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.45rem;
        margin-bottom: 0.35rem;
        flex-wrap: wrap;
    }
    .xai-heading {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #475569;
    }
    .xai-legend {
        font-size: 0.67rem;
        color: #64748b;
    }
    .xai-help {
        margin-top: 0.35rem;
    }
    .xai-help summary {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        font-size: 0.72rem;
        font-weight: 600;
        color: #1d4ed8;
        cursor: pointer;
        user-select: none;
        list-style: none;
    }
    .xai-help summary::-webkit-details-marker {
        display: none;
    }
    .xai-help summary:hover {
        text-decoration: underline;
    }
    .xai-help-body {
        margin-top: 0.32rem;
        padding: 0.48rem 0.65rem;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #2563eb;
        border-radius: 7px;
        font-size: 0.74rem;
        color: #334155;
        line-height: 1.44;
    }
    .mlops-thesis-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.45rem;
        margin-top: 0.45rem;
    }
    .mlops-thesis-item {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.45rem 0.6rem;
        font-size: 0.76rem;
        color: #1e293b;
        line-height: 1.38;
    }
    .tornado-row {
        display: grid;
        grid-template-columns: minmax(0, 1.35fr) 0.95fr 62px;
        align-items: center;
        gap: 0.45rem;
        padding: 0.22rem 0;
        font-size: 0.75rem;
    }
    .tornado-lbl {
        color: #0f172a;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .tornado-lbl span {
        color: #64748b;
        font-weight: 400;
    }
    .tornado-track {
        position: relative;
        display: grid;
        grid-template-columns: 1fr 1fr;
        height: 9px;
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
    }
    .tornado-axis {
        position: absolute;
        left: 50%;
        top: 0;
        bottom: 0;
        width: 1px;
        background: #94a3b8;
        z-index: 2;
    }
    .tornado-half-left {
        display: flex;
        justify-content: flex-end;
        align-items: center;
    }
    .tornado-half-right {
        display: flex;
        justify-content: flex-start;
        align-items: center;
    }
    .tornado-bar-left {
        height: 100%;
        background: #64748b;
        border-radius: 999px 0 0 999px;
    }
    .tornado-bar-right {
        height: 100%;
        border-radius: 0 999px 999px 0;
    }
    .tornado-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        font-weight: 700;
        text-align: right;
    }

    /* Effective context strip */
    .ctx-strip {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.48rem 0.7rem;
        margin-top: 0.48rem;
        font-size: 0.76rem;
        color: #334155;
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem 0.85rem;
    }
    .ctx-tag {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 1.28rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        color: #64748b !important;
    }
</style>
"""


def inject_styles() -> None:
    st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)


def img_data_uri_html(
    img_bytes: bytes,
    height_px: int = 260,
    fit: str = "cover",
    alt: str = "Captura CCTV",
) -> str:
    """Render a JPEG/PNG byte buffer inside a fixed-height framed HTML <img>."""
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return (
        f'<img src="data:image/jpeg;base64,{b64}" alt="{html.escape(alt)}" '
        f'style="width:100%;height:{int(height_px)}px;object-fit:{fit};'
        'border-radius:8px;border:1px solid #e2e8f0;display:block;background:#0f172a;" />'
    )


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


def explanation_tornado_html(
    factors: list[dict[str, Any]] | None,
    predicted_sev: str = "",
) -> str:
    """Render divergent Tornado bars showing whether each factor reinforces or moderates."""
    if not factors:
        return ""
    top_factors = factors[:4]
    max_abs = max((abs(float(f.get("impact", 0.0))) for f in top_factors), default=0.05)
    scale_max = max(max_abs, 0.03)
    sev_key = str(predicted_sev or "estimada").upper()
    pos_color = SEVERITY_COLORS.get(sev_key, "#2563eb")
    if pos_color == "#64748b":
        pos_color = "#2563eb"

    rows_html: list[str] = []
    for item in top_factors:
        feat = html.escape(str(item.get("feature", "")))
        val = html.escape(str(item.get("value", "")))
        impact = float(item.get("impact", 0.0))
        impact_pp = impact * 100.0
        pct_width = min(100.0, (abs(impact) / scale_max) * 100.0)
        is_pos = impact >= 0
        sign = "+" if is_pos else ""
        val_color = pos_color if is_pos else "#475569"
        left_bar = (
            ""
            if is_pos
            else f'<div class="tornado-bar-left" style="width:{pct_width:.1f}%;"></div>'
        )
        right_bar = (
            f'<div class="tornado-bar-right" style="width:{pct_width:.1f}%;'
            f'background:{pos_color};"></div>'
            if is_pos
            else ""
        )
        rows_html.append(
            '<div class="tornado-row">'
            f'<div class="tornado-lbl" title="{feat}: {val}">'
            f"<strong>{feat}</strong> <span>· {val}</span></div>"
            '<div class="tornado-track">'
            '<div class="tornado-axis"></div>'
            f'<div class="tornado-half-left">{left_bar}</div>'
            f'<div class="tornado-half-right">{right_bar}</div>'
            "</div>"
            f'<div class="tornado-val" style="color:{val_color};">{sign}{impact_pp:.1f} pp</div>'
            "</div>"
        )

    return (
        '<div class="xai-wrap">'
        '<div class="xai-heading-row">'
        f'<div class="xai-heading">Factores clave sobre {html.escape(sev_key)} (XAI)</div>'
        '<div class="xai-legend">← modera &nbsp;|&nbsp; refuerza →</div>'
        "</div>"
        f"{''.join(rows_html)}"
        '<details class="xai-help">'
        "<summary>¿Cómo leer este gráfico?</summary>"
        '<div class="xai-help-body">'
        "<strong>Barras a la derecha (+pp, refuerza →):</strong> variables presentes en este "
        "aviso (causa, lluvia, hora, carriles OSM o vía) que aumentan la probabilidad de la "
        "severidad estimada respecto a un aviso neutro.<br>"
        "<strong>Barras a la izquierda (-pp, ← modera):</strong> factores del contexto que "
        "contienen o reducen dicho riesgo.<br>"
        "<strong>Unidad (pp):</strong> variación local en puntos porcentuales del modelo "
        "<code>@champion</code> mediante análisis de sensibilidad por oclusión."
        "</div>"
        "</details>"
        "</div>"
    )


@st.dialog("Vista ampliada en alta definición · Evidencia CCTV y YOLOv8n", width="large")
def open_hd_photo_dialog(
    headline: str,
    subtitle: str,
    frames: list[tuple[str, bytes, str]],
    initial_index: int = 0,
    compare_pair: tuple[tuple[str, bytes], tuple[str, bytes]] | None = None,
) -> None:
    """Open a large modal dialog displaying uncropped full-resolution CCTV/YOLO frames."""
    st.markdown(f"**{headline}**")
    if subtitle:
        st.caption(subtitle)

    valid_frames = [(lbl, buf, cap) for lbl, buf, cap in frames if buf]
    if not valid_frames and compare_pair is None:
        st.info("No hay imágenes en alta definición disponibles para este suceso.")
        return

    if 0 <= initial_index < len(valid_frames):
        ordered = [valid_frames[initial_index]] + [
            item for i, item in enumerate(valid_frames) if i != initial_index
        ]
    else:
        ordered = valid_frames

    if len(ordered) == 1 and compare_pair is None:
        _lbl, img_bytes, cap = ordered[0]
        st.image(img_bytes, caption=cap or None, width="stretch")
        return

    tab_specs: list[tuple[str, Any]] = []
    for lbl, img_bytes, cap in ordered:
        tab_specs.append((lbl, ("single", img_bytes, cap)))
    if compare_pair is not None:
        tab_specs.append(("Comparativa HD (t0 vs Ahora)", ("compare", compare_pair)))

    tabs = st.tabs([name for name, _ in tab_specs])
    for tab, (_, payload) in zip(tabs, tab_specs, strict=False):
        with tab:
            if payload[0] == "single":
                _, img_bytes, cap = payload
                st.image(img_bytes, caption=cap or None, width="stretch")
            else:
                (lbl_a, buf_a), (lbl_b, buf_b) = payload[1]
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.image(buf_a, caption=lbl_a, width="stretch")
                with c2:
                    st.image(buf_b, caption=lbl_b, width="stretch")


def explanation_chips_html(factors: list[dict[str, Any]] | None) -> str:
    """Backwards-compatible alias delegating to Tornado XAI visualization."""
    return explanation_tornado_html(factors)


def context_applied_html(ctx: dict[str, Any] | None) -> str:
    """Render humanized runtime weather + OSM road attributes injected by FastAPI."""
    if not ctx:
        return ""
    tags: list[str] = []
    w_src = ctx.get("weather_source")
    src_lbl = {
        "feature_store": "Open-Meteo (DB)",
        "manual": "Manual",
        "imputed": "Mediana histórica",
    }.get(str(w_src), "Automático")

    hour = ctx.get("hour")
    raw_slot = str(ctx.get("time_slot") or "")
    slot_es = _SLOT_LABELS_ES.get(raw_slot, raw_slot.replace("_", " ").capitalize() or "-")
    if hour is not None:
        tags.append(
            f'<span class="ctx-tag"><strong>Franja:</strong> {int(hour):02d}:00 · '
            f"{html.escape(slot_es)}</span>"
        )

    temp = ctx.get("temp_c")
    precip = ctx.get("precip_mm")
    wind = ctx.get("wind_gust_kmh")
    w_parts: list[str] = []
    if temp is not None:
        w_parts.append(f"{float(temp):.1f} °C")
    if precip is not None:
        w_parts.append(f"{float(precip):.1f} mm/h")
    if wind is not None:
        w_parts.append(f"racha {float(wind):.0f} km/h")
    if w_parts:
        tags.append(
            f'<span class="ctx-tag"><strong>Clima ({html.escape(src_lbl)}):</strong> '
            f"{html.escape(' · '.join(w_parts))}</span>"
        )

    raw_hw = str(ctx.get("osm_highway") or "").strip()
    hw_es = _HIGHWAY_LABELS_ES.get(raw_hw, raw_hw)
    lanes = ctx.get("osm_lanes")
    spd = ctx.get("osm_maxspeed")
    osm_parts: list[str] = []
    if hw_es:
        osm_parts.append(hw_es)
    if lanes is not None:
        osm_parts.append(f"{int(lanes)} carriles")
    if spd is not None:
        osm_parts.append(f"{int(spd)} km/h")
    if ctx.get("osm_is_tunnel") == 1:
        osm_parts.append("túnel")
    if osm_parts:
        tags.append(
            f'<span class="ctx-tag"><strong>Vía OSM:</strong> '
            f"{html.escape(' · '.join(osm_parts))}</span>"
        )

    if not tags:
        return ""
    return f'<div class="ctx-strip">{"".join(tags)}</div>'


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

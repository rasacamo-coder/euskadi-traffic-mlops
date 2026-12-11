"""View 3: MLOps Health, Models in Production, Feature Store & Evidently Drift."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sqlalchemy import text

from traffic_mlops.frontend.api_client import (
    download_evidently_report,
    get_db_engine,
    list_evidently_reports,
)
from traffic_mlops.frontend.styles import kpi_card_html


def render_mlops_health(model_info: dict[str, Any]) -> None:
    """Render production model status, Feature Store volume, Evidently reports, and stack links."""
    # Models summary
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### 🧠 Modelo 1 · Severidad (`euskadi-traffic-severity`)")
        sev_met = model_info.get("metrics") or {}
        sub_sev = (
            f"Holdout F1: {sev_met.get('f1_macro', 0.0):.3f} · "
            f"AUC: {sev_met.get('roc_auc_ovr', 0.0):.3f}"
        )
        st.markdown(
            kpi_card_html(
                f"Versión v{model_info.get('model_version') or '-'} (@champion)",
                f"CV F1: {sev_met.get('cv_f1_macro_mean', 0.0):.3f}",
                sub_sev,
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown("#### 🚦 Modelo 2 · Velocidad / Congestión (`euskadi-traffic-congestion`)")
        cong_met = model_info.get("congestion_metrics") or {}
        sub_cong = (
            f"CV MAE: {cong_met.get('cv_mae_kmh_mean', 0.0):.2f} km/h · "
            f"R²: {cong_met.get('r2', 0.0):.3f}"
        )
        st.markdown(
            kpi_card_html(
                f"Versión v{model_info.get('congestion_model_version') or '-'} (@champion)",
                f"MAE: {cong_met.get('mae_kmh', 0.0):.2f} km/h",
                sub_cong,
            ),
            unsafe_allow_html=True,
        )

    st.divider()
    try:
        with get_db_engine().connect() as conn:
            counts_res = conn.execute(
                text(
                    """
                    SELECT 'dw.traffic_incidences' AS tabla, COUNT(*) AS filas
                    FROM dw.traffic_incidences
                    UNION ALL SELECT 'dw.traffic_flows', COUNT(*) FROM dw.traffic_flows
                    UNION ALL SELECT 'dw.weather_observations', COUNT(*)
                    FROM dw.weather_observations
                    UNION ALL SELECT 'dw.traffic_cameras', COUNT(*) FROM dw.traffic_cameras
                    UNION ALL SELECT 'dw.camera_cv_features', COUNT(*) FROM dw.camera_cv_features
                    UNION ALL SELECT 'monitoring.prediction_logs', COUNT(*)
                    FROM monitoring.prediction_logs
                    """
                )
            )
            counts_df = pd.DataFrame([dict(r) for r in counts_res.mappings().all()])
            drift_res = conn.execute(
                text(
                    """
                    SELECT TO_CHAR(run_at AT TIME ZONE 'UTC', 'MM-DD HH24:MI') AS fecha_utc,
                           reference_window || ' → ' || current_window AS ventana,
                           dataset_drift AS drift,
                           ROUND((drift_share * 100)::numeric, 1) AS pct_drift,
                           n_drifted_columns || '/' || n_total_columns AS cols
                    FROM monitoring.drift_metrics
                    ORDER BY run_at DESC
                    LIMIT 8
                    """
                )
            )
            drift_df = pd.DataFrame([dict(r) for r in drift_res.mappings().all()])
            avg_lat = float(
                conn.execute(
                    text("SELECT COALESCE(AVG(latency_ms), 0) FROM monitoring.prediction_logs")
                ).scalar()
                or 0.0
            )

        c_fs, c_dr = st.columns([1, 1.5])
        with c_fs:
            st.markdown(f"#### 🗄️ Feature Store (Latencia media API: `{avg_lat:.1f} ms`)")
            st.dataframe(counts_df, width="stretch", hide_index=True)
        with c_dr:
            st.markdown("#### 📉 Historial de Data Drift (Evidently)")
            if drift_df.empty:
                st.info(
                    "Ejecuta `03_monitor_data_drift` en Airflow para generar el primer reporte."
                )
            else:
                st.dataframe(drift_df, width="stretch", hide_index=True)

        with st.expander("📄 Ver reportes HTML interactivos de Evidently (MinIO)", expanded=False):
            report_keys = list_evidently_reports()
            if not report_keys:
                st.info("No hay reportes HTML aún en MinIO.")
            else:
                selected_report = st.selectbox("Selecciona reporte", report_keys)
                html_content = download_evidently_report(selected_report)
                col_dl, col_show = st.columns([1, 3])
                col_dl.download_button(
                    label="⬇️ Descargar HTML",
                    data=html_content,
                    file_name=selected_report,
                    mime="text/html",
                    width="stretch",
                )
                if col_show.checkbox("Renderizar reporte completo aquí", value=False):
                    components.html(html_content, height=820, scrolling=True)
    except Exception as exc:
        st.warning(f"No se pudo consultar PostgreSQL/MinIO: {exc}")

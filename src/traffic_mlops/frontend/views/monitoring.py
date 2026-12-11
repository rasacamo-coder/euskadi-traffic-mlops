"""View 3: MLOps Monitoring with embedded Grafana dashboard and Evidently HTML reports."""

from __future__ import annotations

from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from traffic_mlops.frontend.api_client import (
    call_api,
    download_evidently_report,
    list_evidently_reports,
    load_monitoring_snapshot,
)
from traffic_mlops.frontend.styles import kpi_card_html


def render_monitoring(model_info: dict[str, Any]) -> None:
    """Render MLflow model summary, embedded Grafana dashboard, and Evidently reports."""
    metrics = model_info.get("metrics") or {}
    c1, c2, c3, c4, c5 = st.columns([1.1, 1.1, 1.1, 1.1, 0.9])
    c1.markdown(
        kpi_card_html(
            "Champion activo",
            f"v{model_info.get('model_version') or '-'}",
            model_info.get("model_name") or "euskadi-traffic-severity",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card_html(
            "CV F1 Macro (4 folds)",
            f"{metrics.get('cv_f1_macro_mean', 0.0):.3f}",
            f"Desv. tipica {metrics.get('cv_f1_macro_std', 0.0):.3f}",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card_html(
            "Holdout F1 Macro",
            f"{metrics.get('f1_macro', 0.0):.3f}",
            f"Balanced Acc. {metrics.get('balanced_accuracy', 0.0):.3f}",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card_html(
            "ROC-AUC (OvR)",
            f"{metrics.get('roc_auc_ovr', 0.0):.3f}",
            "Politica 3 reglas sin fuga",
        ),
        unsafe_allow_html=True,
    )
    with c5:
        st.write("")
        if st.button("Recargar modelo", width="stretch"):
            ok_r, r_resp = call_api("/reload-model", method="POST")
            if ok_r:
                st.success(f"Recargado v{r_resp.get('model_version')}")
                st.rerun()
            else:
                st.error(f"Error: {r_resp}")

    st.markdown(
        "Accesos directos: "
        "[MLflow Registry](http://localhost:5000) · "
        "[Apache Airflow](http://localhost:8080) · "
        "[FastAPI Swagger](http://localhost:8000/docs) · "
        "[Grafana (pantalla completa)](http://localhost:3000/d/euskadi-traffic-mlops) · "
        "[MinIO Console](http://localhost:9001)"
    )

    st.markdown("#### Panel de monitorizacion en vivo (Grafana)")
    components.iframe(
        "http://localhost:3000/d/euskadi-traffic-mlops?orgId=1&kiosk&theme=light",
        height=820,
        scrolling=True,
    )

    try:
        snap = load_monitoring_snapshot()
        col_dw, col_dr = st.columns([1, 1.5])
        with col_dw:
            st.markdown(f"#### Almacen de datos (latencia media `{snap['avg_latency_ms']:.1f} ms`)")
            st.dataframe(snap["counts"], width="stretch", hide_index=True)
        with col_dr:
            st.markdown("#### Historial de Data Drift (Evidently)")
            if snap["drift"].empty:
                st.info("Ejecuta `03_monitor_data_drift` en Airflow para generar analisis.")
            else:
                st.dataframe(snap["drift"], width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"No se pudo consultar PostgreSQL: {exc}")

    with st.expander("Reportes HTML detallados de Evidently (MinIO)", expanded=False):
        try:
            keys = list_evidently_reports()
            if not keys:
                st.info("No hay reportes HTML almacenados en MinIO.")
            else:
                selected = st.selectbox("Selecciona reporte", keys)
                html_doc = download_evidently_report(selected)
                dl_col, view_col = st.columns([1, 3])
                dl_col.download_button(
                    label="Descargar HTML",
                    data=html_doc,
                    file_name=selected,
                    mime="text/html",
                    width="stretch",
                )
                if view_col.checkbox("Mostrar reporte HTML interactivo", value=False):
                    components.html(html_doc, height=820, scrolling=True)
        except Exception as minio_exc:
            st.warning(f"No se pudieron listar los reportes en MinIO: {minio_exc}")

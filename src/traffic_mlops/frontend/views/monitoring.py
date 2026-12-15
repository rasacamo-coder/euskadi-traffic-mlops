"""View 3: MLOps Monitoring with Grafana, Global Feature Importances, Benchmark & Evidently."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from traffic_mlops.frontend.api_client import (
    call_api,
    download_evidently_report,
    list_evidently_reports,
    load_monitoring_snapshot,
    settings,
)
from traffic_mlops.frontend.styles import apply_clean_plotly_layout, kpi_card_html

# Multi-year unplanned holdout benchmark (n=1,303) from docs/benchmark_multiyear_unplanned.json
MULTIYEAR_BENCHMARK = [
    {
        "Ventana": "45d · RF (1.3k)",
        "Balanced Acc": 0.3554,
        "ROC-AUC": 0.5857,
        "Recall ALTA": 0.0000,
    },
    {
        "Ventana": "45d · HGB (1.3k)",
        "Balanced Acc": 0.3352,
        "ROC-AUC": 0.5258,
        "Recall ALTA": 0.0000,
    },
    {
        "Ventana": "1a · RF (10.1k)",
        "Balanced Acc": 0.4239,
        "ROC-AUC": 0.6283,
        "Recall ALTA": 0.3448,
    },
    {
        "Ventana": "1a · HGB (10.1k)",
        "Balanced Acc": 0.5102,
        "ROC-AUC": 0.6291,
        "Recall ALTA": 0.7586,
    },
    {
        "Ventana": "3a · RF (22.8k)",
        "Balanced Acc": 0.4402,
        "ROC-AUC": 0.6189,
        "Recall ALTA": 0.4483,
    },
    {
        "Ventana": "3a · HGB (22.8k)",
        "Balanced Acc": 0.4896,
        "ROC-AUC": 0.6266,
        "Recall ALTA": 0.7241,
    },
]


def render_monitoring(model_info: dict[str, Any]) -> None:
    """Render MLflow champion KPIs, Grafana iframe, global XAI, benchmark, and Evidently."""
    metrics = model_info.get("metrics") or {}
    c1, c2, c3, c4, c5 = st.columns([1.02, 1.02, 1.02, 1.02, 1.2])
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
            f"Desv. típica {metrics.get('cv_f1_macro_std', 0.0):.3f}",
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
            "Política 3 reglas sin fuga",
        ),
        unsafe_allow_html=True,
    )
    with c5:
        st.write("")
        headers = {"X-Reload-Token": settings.reload_api_token} if settings.reload_api_token else {}
        if st.button("Recargar modelo", width="stretch"):
            # call_api uses default POST without headers; send directly when token is set
            if headers:
                import requests

                try:
                    resp = requests.post(
                        f"{settings.api_base_url.rstrip('/')}/reload-model",
                        headers=headers,
                        timeout=15,
                    )
                    ok_r = resp.ok
                    r_resp = resp.json() if ok_r else resp.text
                except Exception as exc:
                    ok_r, r_resp = False, str(exc)
            else:
                ok_r, r_resp = call_api("/reload-model", method="POST")

            if ok_r:
                st.success(f"Recargado v{r_resp.get('model_version')}")
                st.rerun()
            else:
                st.error(f"Error: {r_resp}")

    grafana_embed = (
        f"{settings.public_grafana_url.rstrip('/')}/d/euskadi-traffic-mlops"
        "?orgId=1&kiosk&theme=light"
    )
    st.markdown("#### Panel de monitorización en vivo (Grafana)")
    components.iframe(grafana_embed, height=760, scrolling=True)

    # MLOps Insights Row: Global Feature Importance + Multi-Year Benchmark
    st.markdown("#### Explicabilidad global y validación experimental")
    ins_left, ins_right = st.columns([1, 1.15])

    with ins_left:
        importances = model_info.get("feature_importances") or {}
        if importances:
            imp_df = pd.DataFrame(
                [{"Variable": k, "Peso": float(v) * 100.0} for k, v in importances.items()]
            ).sort_values("Peso", ascending=True)
            ver_lbl = model_info.get("model_version") or "-"
            fig_imp = px.bar(
                imp_df,
                x="Peso",
                y="Variable",
                orientation="h",
                title=f"Peso global de variables (@champion v{ver_lbl})",
            )
            fig_imp.update_traces(marker_color="#1d4ed8")
            apply_clean_plotly_layout(fig_imp, height=340, legend_below=False)
            fig_imp.update_layout(xaxis_title="Importancia (%)")
            st.plotly_chart(fig_imp, width="stretch")
        else:
            st.info(
                "El clasificador activo no expone importancias globales; recarga el modelo "
                "para recalcular pesos."
            )

    with ins_right:
        bench_df = pd.DataFrame(MULTIYEAR_BENCHMARK)
        bench_long = bench_df.melt(
            id_vars="Ventana",
            value_vars=["Balanced Acc", "ROC-AUC", "Recall ALTA"],
            var_name="Métrica",
            value_name="Valor",
        )
        fig_bench = px.bar(
            bench_long,
            x="Ventana",
            y="Valor",
            color="Métrica",
            barmode="group",
            color_discrete_map={
                "Balanced Acc": "#0f172a",
                "ROC-AUC": "#0284c7",
                "Recall ALTA": "#b91c1c",
            },
            range_y=[0, 0.85],
            title="Benchmark Multi-Año (imprevistos, holdout 1.303 filas)",
        )
        apply_clean_plotly_layout(fig_bench, height=340, legend_below=False)
        fig_bench.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.01,
                "xanchor": "right",
                "x": 1.0,
                "title_text": "",
            },
            margin={"t": 58, "b": 42, "l": 12, "r": 12},
        )
        fig_bench.update_xaxes(tickangle=-15)
        st.plotly_chart(fig_bench, width="stretch")
        st.caption(
            "45 días captura la taxonomía reciente; 1 y 3 años elevan el Recall en clase ALTA "
            "del 0 % al 75.9 % al incorporar más episodios graves."
        )

    try:
        snap = load_monitoring_snapshot()
        col_dw, col_dr = st.columns([0.85, 1.65])
        with col_dw:
            st.markdown(f"#### Almacén de datos (latencia media `{snap['avg_latency_ms']:.1f} ms`)")
            st.dataframe(snap["counts"], width="stretch", hide_index=True)
        with col_dr:
            st.markdown("#### Historial de Data Drift (Evidently)")
            if snap["drift"].empty:
                st.info("Ejecuta `03_monitor_data_drift` en Airflow para generar análisis.")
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

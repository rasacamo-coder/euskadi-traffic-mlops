"""View 2: Prominent Grafana Telemetry & Evidently AI Drift Audit + Model XAI Evaluation."""

from __future__ import annotations

import html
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
    """Render live Grafana dashboard and Evidently Drift report prominently above model eval."""
    metrics = model_info.get("metrics") or {}
    feat_ver = model_info.get("feature_set_version") or "v3_weather_osm"
    n_feat = model_info.get("n_features")
    feat_note = f"{n_feat} variables · {feat_ver}" if n_feat else feat_ver

    snap: dict[str, Any] = {
        "counts": pd.DataFrame(),
        "avg_latency_ms": 0.0,
        "drift": pd.DataFrame(),
        "latest_columns": pd.DataFrame(),
    }
    snap_err: str | None = None
    try:
        snap = load_monitoring_snapshot()
    except Exception as exc:
        snap_err = str(exc)

    drift_df = snap.get("drift")
    has_drift_row = drift_df is not None and not drift_df.empty
    if has_drift_row:
        latest_d = drift_df.iloc[0]
        is_drift = bool(latest_d.get("drift"))
        drift_status = "Drift detectado" if is_drift else "Sin Drift"
        drift_note = f"{latest_d.get('columnas', '-')} cols · {latest_d.get('drift_pct', 0)}%"
        pred_drift_val = latest_d.get("drift_pred")
        pred_drift_str = f"{float(pred_drift_val):.3f}" if pd.notna(pred_drift_val) else "N/D"
    else:
        drift_status = "Sin ejecuciones"
        drift_note = "Ejecuta DAG 03 en Airflow"
        pred_drift_str = "N/D"

    # Row 1: 4 MLOps Health KPIs + Reload action
    c1, c2, c3, c4, c5 = st.columns([1.05, 1.05, 0.98, 1.08, 0.92], vertical_alignment="center")
    c1.markdown(
        kpi_card_html(
            "Modelo activo",
            f"@champion v{model_info.get('model_version') or '-'}",
            feat_note,
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card_html("Estado Data Drift (Evidently)", drift_status, drift_note),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card_html("Prediction Drift (JSD)", pred_drift_str, "Distancia limpia (sin OOD)"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card_html(
            "Calidad y Latencia",
            f"AUC {metrics.get('roc_auc_ovr', 0.0):.3f}",
            f"F1 {metrics.get('f1_macro', 0.0):.3f} · {snap['avg_latency_ms']:.1f} ms",
        ),
        unsafe_allow_html=True,
    )
    with c5:
        headers = {"X-Reload-Token": settings.reload_api_token} if settings.reload_api_token else {}
        if st.button("Recargar @champion", type="primary", width="stretch"):
            ok_r, r_resp = call_api("/reload-model", method="POST", headers=headers, timeout=15)
            if ok_r:
                st.success(f"Recargado v{r_resp.get('model_version')}")
                st.rerun()
            else:
                st.error(f"Error: {r_resp}")

    if snap_err:
        st.warning(f"No se pudo consultar PostgreSQL: {snap_err}")

    # Row 2 (Protagonist 1): Live Grafana Panel
    grafana_base = settings.public_grafana_url.rstrip("/")
    grafana_full = f"{grafana_base}/d/euskadi-traffic-mlops"
    grafana_embed = f"{grafana_full}?orgId=1&kiosk&theme=light"
    with st.container(border=True):
        g_left, g_right = st.columns([2.2, 1.0], vertical_alignment="center")
        g_left.markdown(
            '<div class="bento-head">Panel de Telemetría en Tiempo Real (Grafana)</div>',
            unsafe_allow_html=True,
        )
        g_right.markdown(
            f'<div style="text-align:right;font-size:0.8rem;">'
            f'<a href="{html.escape(grafana_full)}" target="_blank" '
            'style="color:#1d4ed8;font-weight:600;text-decoration:none;">'
            "Abrir Grafana a pantalla completa (:3000)</a></div>",
            unsafe_allow_html=True,
        )
        components.iframe(grafana_embed, height=580, scrolling=True)

    # Row 3 (Protagonist 2): Evidently AI Column Drift + Embedded Interactive HTML Report
    col_ev_left, col_ev_right = st.columns([0.92, 1.38], gap="medium")

    with col_ev_left:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Deriva estadística por variable (Evidently)</div>',
                unsafe_allow_html=True,
            )
            latest_cols = snap.get("latest_columns")
            if latest_cols is not None and not latest_cols.empty:
                plot_df = latest_cols.copy()
                plot_df["Estado"] = plot_df["drift_detected"].map(
                    {True: "Drift detectado", False: "Estable"}
                )
                plot_df = plot_df.sort_values("drift_score", ascending=True)
                fig_cols = px.bar(
                    plot_df,
                    x="drift_score",
                    y="column_name",
                    color="Estado",
                    orientation="h",
                    color_discrete_map={"Drift detectado": "#dc2626", "Estable": "#1d4ed8"},
                    hover_data=["stattest_name"],
                    title="Última ejecución por variable (JSD / Wasserstein)",
                )
                apply_clean_plotly_layout(fig_cols, height=380, legend_below=False)
                fig_cols.update_layout(
                    xaxis_title="Distancia / Score",
                    yaxis_title="",
                    legend={
                        "orientation": "h",
                        "yanchor": "bottom",
                        "y": 1.01,
                        "xanchor": "right",
                        "x": 1.0,
                        "title_text": "",
                    },
                    margin={"t": 56, "b": 38, "l": 10, "r": 10},
                )
                st.plotly_chart(fig_cols, width="stretch")
            else:
                st.info("Sin métricas por columna todavía. Ejecuta `03_monitor_data_drift`.")

            if has_drift_row:
                st.caption("Últimas auditorías registradas en PostgreSQL")
                st.dataframe(drift_df.head(5), width="stretch", hide_index=True)

    with col_ev_right:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Reporte Interactivo Oficial Evidently (HTML)</div>',
                unsafe_allow_html=True,
            )
            try:
                keys = list_evidently_reports()
                if not keys:
                    st.info("No hay reportes HTML almacenados en MinIO todavía.")
                else:
                    r_sel, r_dl = st.columns([2.2, 0.9], vertical_alignment="bottom")
                    selected = r_sel.selectbox("Reporte archivado en MinIO", keys)
                    html_doc = download_evidently_report(selected)
                    r_dl.download_button(
                        label="Descargar HTML",
                        data=html_doc,
                        file_name=selected,
                        mime="text/html",
                        width="stretch",
                    )
                    components.html(html_doc, height=540, scrolling=True)
            except Exception as minio_exc:
                st.warning(f"No se pudieron cargar los reportes desde MinIO: {minio_exc}")

    # Row 4: Model Evaluation & Global XAI
    ins_left, ins_right = st.columns([1.0, 1.05], gap="medium")

    with ins_left:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Importancia global de variables (@champion)</div>',
                unsafe_allow_html=True,
            )
            perm_imp = model_info.get("permutation_importances") or {}
            gini_imp = model_info.get("feature_importances") or {}
            mode_lbl = st.radio(
                "Método",
                ["Permutation Importance (validación)", "Impureza MDI (árboles)"],
                horizontal=True,
                label_visibility="collapsed",
            )
            chosen_imp = perm_imp if "Permutation" in mode_lbl and perm_imp else gini_imp
            if chosen_imp:
                imp_df = pd.DataFrame(
                    [{"Variable": k, "Peso (%)": float(v) * 100.0} for k, v in chosen_imp.items()]
                ).sort_values("Peso (%)", ascending=True)
                ver_lbl = model_info.get("model_version") or "-"
                fig_imp = px.bar(
                    imp_df,
                    x="Peso (%)",
                    y="Variable",
                    orientation="h",
                    title=f"@champion v{ver_lbl} ({mode_lbl.split(' ')[0]})",
                )
                fig_imp.update_traces(
                    marker_color="#1d4ed8" if "Permutation" in mode_lbl else "#475569"
                )
                apply_clean_plotly_layout(fig_imp, height=320, legend_below=False)
                st.plotly_chart(fig_imp, width="stretch")
            else:
                st.info("Sin importancias disponibles; recarga el modelo tras entrenar.")

    with ins_right:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Matriz de confusión y métricas por clase</div>',
                unsafe_allow_html=True,
            )
            eval_sum = model_info.get("evaluation_summary") or {}
            labels = eval_sum.get("labels") or []
            cm = eval_sum.get("confusion_matrix") or []
            report = eval_sum.get("classification_report") or {}

            if labels and cm:
                cm_df = pd.DataFrame(cm, index=labels, columns=labels)
                fig_cm = px.imshow(
                    cm_df,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="Blues",
                    labels={"x": "Predicho", "y": "Real", "color": "Casos"},
                    title="Holdout cronológico (@champion activo)",
                )
                apply_clean_plotly_layout(fig_cm, height=230, legend_below=False)
                fig_cm.update_coloraxes(showscale=False)
                st.plotly_chart(fig_cm, width="stretch")

                cls_rows = []
                for lbl in labels:
                    cls_m = report.get(lbl) or {}
                    cls_rows.append(
                        {
                            "Clase": lbl,
                            "Precisión": round(float(cls_m.get("precision", 0.0)), 3),
                            "Recall": round(float(cls_m.get("recall", 0.0)), 3),
                            "F1": round(float(cls_m.get("f1-score", 0.0)), 3),
                            "Soporte": int(cls_m.get("support", 0)),
                        }
                    )
                st.dataframe(pd.DataFrame(cls_rows), width="stretch", hide_index=True)
            else:
                st.info("El artefacto `evaluation_summary.json` aún no está disponible.")

    with st.expander(
        "Benchmark experimental Multi-Año y conteo de tablas PostgreSQL", expanded=False
    ):
        b_col, w_col = st.columns([1.45, 0.95], gap="medium")
        with b_col:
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
                title="Ventanas históricas (imprevistos, holdout 1.303 filas)",
            )
            apply_clean_plotly_layout(fig_bench, height=280, legend_below=True)
            st.plotly_chart(fig_bench, width="stretch")
        with w_col:
            st.markdown("**Tablas del Data Warehouse**")
            if snap["counts"] is not None and not snap["counts"].empty:
                st.dataframe(snap["counts"], width="stretch", hide_index=True)

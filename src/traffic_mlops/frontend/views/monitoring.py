"""View 3: MLOps Observability in 3 clean tabs (Eval & XAI, Grafana Live, Evidently & DW)."""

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


def _render_eval_and_xai_tab(model_info: dict[str, Any]) -> None:
    ins_left, ins_right = st.columns([1.0, 1.05], gap="medium")

    with ins_left:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Importancia global por grupos semánticos</div>',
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
                apply_clean_plotly_layout(fig_imp, height=340, legend_below=False)
                st.plotly_chart(fig_imp, width="stretch")
                st.caption(
                    "Permutation Importance mide la caída real de F1 Macro al permutar cada grupo "
                    "fuera de muestra, corrigiendo el sesgo hacia numéricas continuas de Gini."
                )
            else:
                st.info(
                    "Sin importancias disponibles. Pulsa 'Recargar modelo' tras el entrenamiento."
                )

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
                apply_clean_plotly_layout(fig_cm, height=250, legend_below=False)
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
                st.info(
                    "El artefacto `evaluation_summary.json` aún no está cargado para esta versión. "
                    "Recarga el modelo tras reentrenar."
                )

    with st.container(border=True):
        st.markdown(
            '<div class="bento-head">Benchmark experimental Multi-Año '
            "(imprevistos, holdout 1.303 filas)</div>",
            unsafe_allow_html=True,
        )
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
        )
        apply_clean_plotly_layout(fig_bench, height=300, legend_below=False)
        fig_bench.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1.0,
                "title_text": "",
            },
            margin={"t": 32, "b": 42, "l": 12, "r": 12},
        )
        fig_bench.update_xaxes(tickangle=-12)
        st.plotly_chart(fig_bench, width="stretch")
        st.caption(
            "Ventana 45 días captura la taxonomía reciente del feed; ampliar a 1 y 3 años eleva "
            "el Recall en clase crítica ALTA del 0 % al 75.9 % al incorporar episodios severos."
        )


def _render_drift_and_dw_tab() -> None:
    try:
        snap = load_monitoring_snapshot()
        col_dw, col_dr = st.columns([0.9, 1.6], gap="medium")
        with col_dw:
            with st.container(border=True):
                st.markdown(
                    '<div class="bento-head">Almacén PostgreSQL '
                    f"(latencia media {snap['avg_latency_ms']:.1f} ms)</div>",
                    unsafe_allow_html=True,
                )
                st.dataframe(snap["counts"], width="stretch", hide_index=True)
        with col_dr:
            with st.container(border=True):
                st.markdown(
                    '<div class="bento-head">Historial de Data & Prediction Drift '
                    "(Evidently)</div>",
                    unsafe_allow_html=True,
                )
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
                dl_col, view_col = st.columns([1, 3], vertical_alignment="center")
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


def render_monitoring(model_info: dict[str, Any]) -> None:
    """Render Champion KPIs and 3 cleanly isolated MLOps Observability tabs."""
    metrics = model_info.get("metrics") or {}
    feat_ver = model_info.get("feature_set_version") or "mlflow"
    n_feat = model_info.get("n_features")
    feat_note = f"{feat_ver} ({n_feat} vars)" if n_feat else feat_ver

    c1, c2, c3, c4, c5 = st.columns([1.05, 1.02, 1.02, 1.02, 0.95], vertical_alignment="center")
    c1.markdown(
        kpi_card_html(
            "Champion activo",
            f"v{model_info.get('model_version') or '-'}",
            feat_note,
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card_html(
            "CV F1 Macro",
            f"{metrics.get('cv_f1_macro_mean', 0.0):.3f}",
            f"4 folds · std {metrics.get('cv_f1_macro_std', 0.0):.3f}",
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
            "3 reglas sin fuga",
        ),
        unsafe_allow_html=True,
    )
    with c5:
        headers = {"X-Reload-Token": settings.reload_api_token} if settings.reload_api_token else {}
        if st.button("Recargar modelo", type="primary", width="stretch"):
            ok_r, r_resp = call_api("/reload-model", method="POST", headers=headers, timeout=15)
            if ok_r:
                st.success(f"Recargado v{r_resp.get('model_version')}")
                st.rerun()
            else:
                st.error(f"Error: {r_resp}")

    tab_eval, tab_graf, tab_drift = st.tabs(
        [
            "Evaluación del Modelo y XAI Global",
            "Panel Grafana en Vivo",
            "Data Drift (Evidently) y Data Warehouse",
        ]
    )

    with tab_eval:
        _render_eval_and_xai_tab(model_info)

    with tab_graf:
        grafana_embed = (
            f"{settings.public_grafana_url.rstrip('/')}/d/euskadi-traffic-mlops"
            "?orgId=1&kiosk&theme=light"
        )
        components.iframe(grafana_embed, height=760, scrolling=True)

    with tab_drift:
        _render_drift_and_dw_tab()

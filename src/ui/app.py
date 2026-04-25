import json
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.features.pipeline import load_pipeline  # noqa: E402
from src.models.baseline import LogisticRegressionModel  # noqa: E402
from src.models.ensemble import RandomForestModel, XGBoostModel  # noqa: E402
from src.models.neural import MLPModel  # noqa: E402
from src.ui.metrics import (  # noqa: E402
    UI_COMPARE_RUNS_TOTAL,
    UI_PREDICTION_CONFIDENCE,
    UI_PREDICTION_LATENCY_SECONDS,
    UI_PREDICTIONS_TOTAL,
    UI_SHAP_REQUESTS_TOTAL,
    start_metrics_server,
)

CICIOT2023_FEATURES: list[str] = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
    "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
]

MODEL_CONFIGS: dict[str, dict] = {
    "XGBoost": {
        "key": "xgb",
        "cls": XGBoostModel,
        "color": "#1976D2",
        "description": "Gradient boosting — highest macro F1",
    },
    "Random Forest": {
        "key": "rf",
        "cls": RandomForestModel,
        "color": "#388E3C",
        "description": "Ensemble of 200 decision trees",
    },
    "MLP Neural Net": {
        "key": "mlp",
        "cls": MLPModel,
        "color": "#7B1FA2",
        "description": "Deep neural network (512-256-128-64)",
    },
    "Logistic Regression": {
        "key": "lr",
        "cls": LogisticRegressionModel,
        "color": "#E64A19",
        "description": "Linear baseline — fastest inference",
    },
}

FEATURE_GROUPS: dict[str, list[str]] = {
    "Network Header": ["Header_Length", "Protocol Type", "Time_To_Live"],
    "Flow Rate": ["Rate"],
    "TCP Flags": [
        "fin_flag_number", "syn_flag_number", "rst_flag_number",
        "psh_flag_number", "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    ],
    "Flag Counts": ["ack_count", "syn_count", "fin_count", "rst_count"],
    "Protocols": [
        "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
        "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
    ],
    "Flow Statistics": [
        "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
    ],
}

PRESETS: dict[str, dict[str, float]] = {
    # All values extracted from test.parquet as the highest-confidence record
    # for the target class, as scored by the XGBoost model.
    "Benign Web Traffic": {
        "Header_Length": 32.8, "Protocol Type": 6.0, "Time_To_Live": 62.9,
        "Rate": 120.948, "fin_flag_number": 0.0, "syn_flag_number": 0.1, "rst_flag_number": 0.0,
        "psh_flag_number": 0.1, "ack_flag_number": 1.0, "ece_flag_number": 0.0, "cwr_flag_number": 0.0,
        "ack_count": 10.0, "syn_count": 1.0, "fin_count": 0.0, "rst_count": 0.0,
        "HTTP": 0.0, "HTTPS": 1.0, "DNS": 0.0, "Telnet": 0.0, "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0,
        "TCP": 1.0, "UDP": 0.0, "DHCP": 0.0, "ARP": 0.0, "ICMP": 0.0, "IGMP": 0.0, "IPv": 1.0, "LLC": 1.0,
        "Tot sum": 12503.0, "Min": 66.0, "Max": 2962.0, "AVG": 1250.3, "Std": 882.197,
        "Tot size": 1250.3, "IAT": 0.012071, "Number": 10.0, "Variance": 778271.125,
    },
    "DDoS SYN Flood": {
        "Header_Length": 19.68, "Protocol Type": 6.0, "Time_To_Live": 63.36,
        "Rate": 20117.531, "fin_flag_number": 0.0, "syn_flag_number": 0.94, "rst_flag_number": 0.04,
        "psh_flag_number": 0.0, "ack_flag_number": 0.0, "ece_flag_number": 0.0, "cwr_flag_number": 0.0,
        "ack_count": 0.0, "syn_count": 94.0, "fin_count": 0.0, "rst_count": 4.0,
        "HTTP": 0.0, "HTTPS": 0.0, "DNS": 0.0, "Telnet": 0.0, "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0,
        "TCP": 0.98, "UDP": 0.01, "DHCP": 0.0, "ARP": 0.01, "ICMP": 0.0, "IGMP": 0.0, "IPv": 0.99, "LLC": 0.99,
        "Tot sum": 16716.0, "Min": 60.0, "Max": 174.0, "AVG": 167.16, "Std": 27.21,
        "Tot size": 167.16, "IAT": 4.97e-05, "Number": 100.0, "Variance": 740.378,
    },
    "DDoS ICMP Flood": {
        "Header_Length": 0.0, "Protocol Type": 1.0, "Time_To_Live": 63.37,
        "Rate": 63733.535, "fin_flag_number": 0.0, "syn_flag_number": 0.0, "rst_flag_number": 0.0,
        "psh_flag_number": 0.0, "ack_flag_number": 0.0, "ece_flag_number": 0.0, "cwr_flag_number": 0.0,
        "ack_count": 0.0, "syn_count": 0.0, "fin_count": 0.0, "rst_count": 0.0,
        "HTTP": 0.0, "HTTPS": 0.0, "DNS": 0.0, "Telnet": 0.0, "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0,
        "TCP": 0.0, "UDP": 0.0, "DHCP": 0.0, "ARP": 0.0, "ICMP": 0.99, "IGMP": 0.01, "IPv": 1.0, "LLC": 1.0,
        "Tot sum": 6000.0, "Min": 60.0, "Max": 60.0, "AVG": 60.0, "Std": 0.0,
        "Tot size": 60.0, "IAT": 1.57e-05, "Number": 100.0, "Variance": 0.0,
    },
    "Port Scan (Recon)": {
        "Header_Length": 36.0, "Protocol Type": 6.0, "Time_To_Live": 64.0,
        "Rate": 723155.875, "fin_flag_number": 0.0, "syn_flag_number": 0.5, "rst_flag_number": 0.0,
        "psh_flag_number": 0.5, "ack_flag_number": 0.5, "ece_flag_number": 0.0, "cwr_flag_number": 0.0,
        "ack_count": 5.0, "syn_count": 5.0, "fin_count": 0.0, "rst_count": 0.0,
        "HTTP": 0.0, "HTTPS": 0.0, "DNS": 0.0, "Telnet": 0.0, "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0,
        "TCP": 1.0, "UDP": 0.0, "DHCP": 0.0, "ARP": 0.0, "ICMP": 0.0, "IGMP": 0.0, "IPv": 1.0, "LLC": 1.0,
        "Tot sum": 1635.0, "Min": 74.0, "Max": 253.0, "AVG": 163.5, "Std": 94.341,
        "Tot size": 163.5, "IAT": 2.88e-06, "Number": 10.0, "Variance": 8900.277,
    },
    "DNS Spoofing": {
        "Header_Length": 32.0, "Protocol Type": 6.0, "Time_To_Live": 64.0,
        "Rate": 158.436, "fin_flag_number": 0.0, "syn_flag_number": 0.6, "rst_flag_number": 0.4,
        "psh_flag_number": 0.0, "ack_flag_number": 0.4, "ece_flag_number": 0.0, "cwr_flag_number": 0.0,
        "ack_count": 4.0, "syn_count": 6.0, "fin_count": 0.0, "rst_count": 4.0,
        "HTTP": 0.0, "HTTPS": 1.0, "DNS": 0.0, "Telnet": 0.0, "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0,
        "TCP": 1.0, "UDP": 0.0, "DHCP": 0.0, "ARP": 0.0, "ICMP": 0.0, "IGMP": 0.0, "IPv": 1.0, "LLC": 1.0,
        "Tot sum": 660.0, "Min": 54.0, "Max": 74.0, "AVG": 66.0, "Std": 10.328,
        "Tot size": 66.0, "IAT": 0.006385, "Number": 10.0, "Variance": 106.667,
    },
    "Mirai Botnet (UDP Plain)": {
        "Header_Length": 7.84, "Protocol Type": 17.0, "Time_To_Live": 64.0,
        "Rate": 5458.774, "fin_flag_number": 0.0, "syn_flag_number": 0.0, "rst_flag_number": 0.0,
        "psh_flag_number": 0.0, "ack_flag_number": 0.0, "ece_flag_number": 0.0, "cwr_flag_number": 0.0,
        "ack_count": 0.0, "syn_count": 0.0, "fin_count": 0.0, "rst_count": 0.0,
        "HTTP": 0.0, "HTTPS": 0.0, "DNS": 0.0, "Telnet": 0.0, "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0,
        "TCP": 0.0, "UDP": 0.98, "DHCP": 0.0, "ARP": 0.0, "ICMP": 0.02, "IGMP": 0.0, "IPv": 1.0, "LLC": 1.0,
        "Tot sum": 55456.0, "Min": 554.0, "Max": 582.0, "AVG": 554.56, "Std": 3.94,
        "Tot size": 554.56, "IAT": 0.000728, "Number": 100.0, "Variance": 15.522,
    },
}

_BLANK_FEATURES: dict[str, float] = {f: 0.0 for f in CICIOT2023_FEATURES}


@st.cache_resource
def _get_pipeline():
    return load_pipeline(ROOT / "models" / "pipeline.pkl")


@st.cache_resource
def _init_metrics_server() -> bool:
    start_metrics_server()
    return True


@st.cache_resource
def _get_model(model_key: str):
    cfg = next(c for c in MODEL_CONFIGS.values() if c["key"] == model_key)
    model_path = ROOT / "models" / model_key / "model.pkl"
    model = cfg["cls"].load(model_path)
    meta_path = model_path.parent / "metadata.json"
    metadata: dict = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model, metadata


def _prepare_input(features: dict[str, float]) -> pd.DataFrame:
    pipeline = _get_pipeline()
    df = pd.DataFrame([[features[f] for f in CICIOT2023_FEATURES]], columns=CICIOT2023_FEATURES)
    df = df.astype(np.float32)
    feature_names = list(pipeline.get_feature_names_out())
    X_t = pd.DataFrame(pipeline.transform(df), columns=feature_names, dtype=np.float32)
    return X_t.fillna(0.0)


def _predict(model_key: str, features: dict[str, float]) -> dict:
    model, _ = _get_model(model_key)
    X = _prepare_input(features)
    proba = model.predict_proba(X)[0]
    classes = model.classes_
    idx = int(np.argmax(proba))
    return {
        "label": str(classes[idx]),
        "confidence": float(proba[idx]),
        "probabilities": {str(c): float(p) for c, p in zip(classes, proba)},
    }


def _compute_shap(model_key: str, features: dict[str, float]) -> tuple[np.ndarray | None, list[str] | None, str]:
    try:
        import shap
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from xgboost import XGBClassifier

        model, _ = _get_model(model_key)
        X = _prepare_input(features)
        inner = getattr(model, "_model", None)
        if inner is None:
            return None, None, ""

        proba = model.predict_proba(X)[0]
        cls_idx = int(np.argmax(proba))
        feature_names = list(X.columns)

        if isinstance(inner, (XGBClassifier, RandomForestClassifier)):
            explainer = shap.TreeExplainer(inner)
            explanation = explainer(X)
            sv = explanation.values
            if sv.ndim == 3:
                vals = sv[0, :, cls_idx]
            else:
                vals = sv[0]
        elif isinstance(inner, LogisticRegression):
            explainer = shap.LinearExplainer(inner, X)
            explanation = explainer(X)
            sv = explanation.values
            if sv.ndim == 3:
                vals = sv[0, :, cls_idx]
            else:
                vals = sv[0]
        else:
            return None, None, ""

        return np.array(vals, dtype=float), feature_names, ""
    except MemoryError:
        return None, None, "oom"
    except Exception:
        return None, None, ""


def _apply_preset_callback() -> None:
    name = st.session_state["preset_selector"]
    preset = PRESETS.get(name, _BLANK_FEATURES)
    for feat in CICIOT2023_FEATURES:
        st.session_state[f"feat_{feat}"] = float(preset.get(feat, 0.0))


def _get_current_features() -> dict[str, float]:
    return {f: float(st.session_state.get(f"feat_{f}", 0.0)) for f in CICIOT2023_FEATURES}


def _render_feature_inputs() -> None:
    for group_name, group_features in FEATURE_GROUPS.items():
        expanded = group_name in ("Network Header", "TCP Flags", "Flow Rate")
        with st.expander(group_name, expanded=expanded):
            n_cols = min(4, len(group_features))
            cols = st.columns(n_cols)
            for i, feat in enumerate(group_features):
                if f"feat_{feat}" not in st.session_state:
                    st.session_state[f"feat_{feat}"] = 0.0
                cols[i % n_cols].number_input(
                    label=feat,
                    format="%.4f",
                    key=f"feat_{feat}",
                )


def _chart_top_probabilities(probabilities: dict[str, float], top_n: int = 15) -> go.Figure:
    top = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:top_n]
    labels, values = zip(*top)
    bar_colors = ["#388E3C" if lbl == "BENIGN" else "#D32F2F" for lbl in labels]

    fig = go.Figure(go.Bar(
        x=list(values),
        y=list(labels),
        orientation="h",
        marker_color=bar_colors,
        text=[f"{v:.2%}" for v in values],
        textposition="outside",
        cliponaxis=False,
    ))
    fig.update_layout(
        xaxis=dict(title="Probability", tickformat=".0%", range=[0, min(1.0, max(values) * 1.35)]),
        yaxis=dict(autorange="reversed", tickfont=dict(size=12)),
        height=max(320, top_n * 28),
        margin=dict(l=10, r=90, t=10, b=40),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _chart_shap(vals: np.ndarray, feature_names: list[str], top_n: int = 15) -> go.Figure:
    abs_vals = np.abs(vals)
    top_idx = np.argsort(abs_vals)[-top_n:][::-1]
    top_names = [feature_names[i] for i in top_idx]
    top_vals = [float(vals[i]) for i in top_idx]
    bar_colors = ["#C62828" if v > 0 else "#1565C0" for v in top_vals]

    fig = go.Figure(go.Bar(
        x=top_vals,
        y=top_names,
        orientation="h",
        marker_color=bar_colors,
        text=[f"{v:+.4f}" for v in top_vals],
        textposition="outside",
        cliponaxis=False,
    ))
    fig.update_layout(
        xaxis=dict(title="SHAP contribution  (red = toward attack, blue = toward benign)"),
        yaxis=dict(autorange="reversed", tickfont=dict(size=12)),
        height=max(320, top_n * 28),
        margin=dict(l=10, r=100, t=10, b=50),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _chart_compare_confidence(results: dict[str, dict]) -> go.Figure:
    names = list(results.keys())
    confs = [results[m]["confidence"] for m in names]
    labels = [results[m]["label"] for m in names]
    bar_colors = ["#388E3C" if lbl == "BENIGN" else "#D32F2F" for lbl in labels]

    fig = go.Figure(go.Bar(
        x=names,
        y=confs,
        marker_color=bar_colors,
        text=[f"{c:.1%}" for c in confs],
        textposition="outside",
        cliponaxis=False,
    ))
    fig.update_layout(
        yaxis=dict(title="Confidence", tickformat=".0%", range=[0, 1.25]),
        height=300,
        margin=dict(l=10, r=10, t=10, b=40),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _chart_model_metrics(all_metadata: dict[str, dict]) -> go.Figure:
    names = list(all_metadata.keys())
    f1s = [all_metadata[m].get("val_macro_f1", 0) for m in names]
    precs = [all_metadata[m].get("val_macro_precision", 0) for m in names]
    recs = [all_metadata[m].get("val_macro_recall", 0) for m in names]

    fig = go.Figure(data=[
        go.Bar(name="Macro F1", x=names, y=f1s, marker_color="#1976D2"),
        go.Bar(name="Macro Precision", x=names, y=precs, marker_color="#388E3C"),
        go.Bar(name="Macro Recall", x=names, y=recs, marker_color="#7B1FA2"),
    ])
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Score (val set)", range=[0, 1.0], tickformat=".2f"),
        height=320,
        margin=dict(l=10, r=10, t=10, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _clear_prediction_state() -> None:
    for key in ("last_result", "last_features", "last_model_key", "show_shap"):
        st.session_state.pop(key, None)


def main() -> None:
    _init_metrics_server()

    st.set_page_config(
        page_title="IoT Intrusion Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
        <style>
        [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
        .verdict-benign {
            background: #E8F5E9; color: #1B5E20; border: 2px solid #388E3C;
            border-radius: 8px; padding: 0.6rem 1.4rem;
            font-size: 1.5rem; font-weight: 700; display: inline-block;
        }
        .verdict-attack {
            background: #FFEBEE; color: #B71C1C; border: 2px solid #D32F2F;
            border-radius: 8px; padding: 0.6rem 1.4rem;
            font-size: 1.5rem; font-weight: 700; display: inline-block;
        }
        </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.title("IoT IDS")
        st.caption("CICIoT2023 — 34 attack classes + BENIGN")
        st.divider()

        selected_model_name = st.selectbox(
            "Active Model",
            list(MODEL_CONFIGS.keys()),
            index=0,
            key="model_selector",
            on_change=_clear_prediction_state,
        )
        selected_key = MODEL_CONFIGS[selected_model_name]["key"]
        _, selected_metadata = _get_model(selected_key)

        st.caption(MODEL_CONFIGS[selected_model_name]["description"])

        if selected_metadata:
            c1, c2 = st.columns(2)
            c1.metric("Macro F1", f"{selected_metadata.get('val_macro_f1', 0):.3f}")
            c2.metric("FPR Benign", f"{selected_metadata.get('val_fpr_benign', 0):.4f}")
            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{selected_metadata.get('val_macro_precision', 0):.3f}")
            c4.metric("Recall", f"{selected_metadata.get('val_macro_recall', 0):.3f}")
            st.caption(
                f"Classes: {selected_metadata.get('class_count', 'N/A')}  |  "
                f"Features: {selected_metadata.get('feature_count', 'N/A')}"
            )

        st.divider()
        st.selectbox(
            "Traffic Preset",
            ["Custom (manual input)"] + list(PRESETS.keys()),
            index=0,
            key="preset_selector",
            on_change=_apply_preset_callback,
            help="Pre-fill features with a known traffic pattern, then click Analyze.",
        )
        st.divider()
        st.caption("Models: LR, RF, XGBoost, MLP  |  Dataset: CICIoT2023")

    st.header("Network Traffic Analyzer")
    st.markdown("Enter the 39 flow-level features below, then click **Analyze Traffic**.")
    _render_feature_inputs()

    st.divider()
    tab_single, tab_compare = st.tabs(["Single Model Prediction", "Compare All Models"])

    with tab_single:
        col_btn, col_spacer = st.columns([1, 5])
        analyze_clicked = col_btn.button("Analyze Traffic", type="primary", key="analyze_btn")

        if analyze_clicked:
            features = _get_current_features()
            with st.spinner(f"Running {selected_model_name}..."):
                t0 = time.perf_counter()
                result = _predict(selected_key, features)
                latency = time.perf_counter() - t0
            UI_PREDICTIONS_TOTAL.labels(model=selected_key, label=result["label"]).inc()
            UI_PREDICTION_CONFIDENCE.labels(model=selected_key).observe(result["confidence"])
            UI_PREDICTION_LATENCY_SECONDS.labels(model=selected_key).observe(latency)
            st.session_state["last_result"] = result
            st.session_state["last_features"] = features
            st.session_state["last_model_key"] = selected_key
            st.session_state["show_shap"] = False

        if "last_result" in st.session_state:
            result = st.session_state["last_result"]
            label = result["label"]
            confidence = result["confidence"]

            verdict_css = "verdict-benign" if label == "BENIGN" else "verdict-attack"
            verdict_text = "Benign Traffic" if label == "BENIGN" else f"Attack Detected: {label.replace('_', ' ')}"
            st.markdown(f'<span class="{verdict_css}">{verdict_text}</span>', unsafe_allow_html=True)

            col_m1, col_m2, col_m3 = st.columns([1, 1, 4])
            col_m1.metric("Confidence", f"{confidence:.1%}")
            col_m2.metric("Model", st.session_state.get("last_model_key", "").upper())

            st.markdown("**Top-15 Class Probabilities**")
            st.plotly_chart(
                _chart_top_probabilities(result["probabilities"]),
                width="stretch",
                key="prob_chart",
            )

            explain_col, _ = st.columns([1, 5])
            if explain_col.button("Explain with SHAP", key="shap_btn"):
                st.session_state["show_shap"] = True
                UI_SHAP_REQUESTS_TOTAL.labels(
                    model=st.session_state.get("last_model_key", selected_key)
                ).inc()

            if st.session_state.get("show_shap"):
                model_key = st.session_state.get("last_model_key", selected_key)
                cached_features = st.session_state.get("last_features", _get_current_features())
                with st.spinner("Computing SHAP attributions..."):
                    vals, feat_names, shap_err = _compute_shap(model_key, cached_features)
                if shap_err == "oom":
                    st.error(
                        "Not enough memory to compute SHAP for this model. "
                        "Try Logistic Regression — it uses a lightweight linear explainer."
                    )
                elif vals is not None:
                    st.markdown("**Feature Attributions (SHAP) — Predicted Class**")
                    st.caption("Red bars push the prediction toward attack. Blue bars push toward benign.")
                    st.plotly_chart(
                        _chart_shap(vals, feat_names),
                        width="stretch",
                        key="shap_chart",
                    )
                else:
                    st.info(f"SHAP explanation is not available for the {model_key.upper()} model.")

    with tab_compare:
        st.markdown(
            "Runs the current feature inputs through **all four models** simultaneously "
            "and compares predictions and validation metrics."
        )
        run_col, _ = st.columns([1, 5])
        compare_clicked = run_col.button("Compare All Models", type="primary", key="compare_btn")

        if compare_clicked:
            features = _get_current_features()
            all_results: dict[str, dict] = {}
            all_metadata: dict[str, dict] = {}
            with st.spinner("Running inference on all 4 models..."):
                for mname, mcfg in MODEL_CONFIGS.items():
                    t0 = time.perf_counter()
                    r = _predict(mcfg["key"], features)
                    latency = time.perf_counter() - t0
                    UI_PREDICTIONS_TOTAL.labels(model=mcfg["key"], label=r["label"]).inc()
                    UI_PREDICTION_CONFIDENCE.labels(model=mcfg["key"]).observe(r["confidence"])
                    UI_PREDICTION_LATENCY_SECONDS.labels(model=mcfg["key"]).observe(latency)
                    _, meta = _get_model(mcfg["key"])
                    all_results[mname] = r
                    all_metadata[mname] = meta
            UI_COMPARE_RUNS_TOTAL.inc()
            st.session_state["compare_results"] = all_results
            st.session_state["compare_metadata"] = all_metadata

        if "compare_results" in st.session_state:
            all_results = st.session_state["compare_results"]
            all_metadata = st.session_state["compare_metadata"]

            rows = []
            for mname in MODEL_CONFIGS:
                r = all_results[mname]
                meta = all_metadata[mname]
                rows.append({
                    "Model": mname,
                    "Prediction": r["label"],
                    "Confidence": f"{r['confidence']:.1%}",
                    "Macro F1": f"{meta.get('val_macro_f1', 0):.3f}",
                    "Precision": f"{meta.get('val_macro_precision', 0):.3f}",
                    "Recall": f"{meta.get('val_macro_recall', 0):.3f}",
                    "FPR Benign": f"{meta.get('val_fpr_benign', 0):.4f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Prediction Confidence per Model**")
                st.plotly_chart(
                    _chart_compare_confidence(all_results),
                    width="stretch",
                    key="compare_conf_chart",
                )
            with col_b:
                st.markdown("**Validation Metrics (on val split)**")
                st.plotly_chart(
                    _chart_model_metrics(all_metadata),
                    width="stretch",
                    key="compare_metrics_chart",
                )


if __name__ == "__main__":
    main()

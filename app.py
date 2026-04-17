"""Streamlit dashboard for predictive maintenance ML pipeline."""

import sys
import os
import json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from pm_pipeline.data.loader import (
    load_train_data, load_test_data, clip_rul,
    get_dataset_summary, INFORMATIVE_SENSORS,
)
from pm_pipeline.features.engineer import engineer_features, get_feature_columns

# -- Page config --
st.set_page_config(
    page_title="Predictive Maintenance ML",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-highlight {
        font-size: 2rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# -- Data loading (cached) --
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


@st.cache_data
def load_data():
    train_df = load_train_data(DATA_DIR, "FD001")
    test_df, test_rul = load_test_data(DATA_DIR, "FD001")
    train_df = clip_rul(train_df, 125)
    return train_df, test_df, test_rul


@st.cache_data
def load_results():
    results_path = os.path.join(MODEL_DIR, "results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            return json.load(f)
    return None


# -- Sidebar --
st.sidebar.markdown("# ⚙️ Predictive Maintenance")
st.sidebar.markdown("NASA C-MAPSS Turbofan RUL Prediction")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Sensor Explorer", "Model Comparison", "Predictions", "Feature Importance"],
)

# Check data exists
if not os.path.exists(os.path.join(DATA_DIR, "train_FD001.txt")):
    st.error("Dataset not found. Run `python run_pipeline.py` first to download data and train models.")
    st.stop()

train_df, test_df, test_rul = load_data()
results = load_results()

# ============================================================
# PAGE: Overview
# ============================================================
if page == "Overview":
    st.markdown("# ⚙️ Turbofan Engine RUL Prediction")
    st.markdown("Predicting Remaining Useful Life using NASA's C-MAPSS dataset")
    st.divider()

    summary = get_dataset_summary(train_df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Engines", summary["n_engines"])
    col2.metric("Total Records", f"{summary['total_records']:,}")
    col3.metric("Sensors", summary["n_sensors"])
    col4.metric("Avg Lifetime", f"{summary['avg_lifetime']:.0f} cycles")

    st.divider()

    # Engine lifetime distribution
    st.markdown("### Engine Lifetime Distribution")
    lifetimes = train_df.groupby("engine_id")["cycle"].max()

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=lifetimes,
        nbinsx=30,
        marker_color="#4a9eff",
        opacity=0.8,
    ))
    fig.add_vline(x=lifetimes.mean(), line_dash="dash", line_color="#ff6b6b",
                  annotation_text=f"Mean: {lifetimes.mean():.0f}")
    fig.update_layout(
        xaxis_title="Lifetime (cycles)",
        yaxis_title="Number of Engines",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        margin=dict(l=40, r=40, t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    # RUL distribution
    st.markdown("### RUL Distribution (clipped at 125)")
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(
        x=train_df["rul"],
        nbinsx=50,
        marker_color="#50c878",
        opacity=0.8,
    ))
    fig2.update_layout(
        xaxis_title="Remaining Useful Life (cycles)",
        yaxis_title="Count",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        margin=dict(l=40, r=40, t=20, b=40),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ============================================================
# PAGE: Sensor Explorer
# ============================================================
elif page == "Sensor Explorer":
    st.markdown("# Sensor Explorer")
    st.markdown("Explore how sensor readings change as engines approach failure")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        selected_sensor = st.selectbox("Select Sensor", INFORMATIVE_SENSORS)
    with col2:
        selected_engines = st.multiselect(
            "Select Engines",
            sorted(train_df["engine_id"].unique()),
            default=[1, 2, 3],
        )

    if selected_engines:
        fig = go.Figure()
        for eid in selected_engines:
            engine_data = train_df[train_df["engine_id"] == eid]
            fig.add_trace(go.Scatter(
                x=engine_data["cycle"],
                y=engine_data[selected_sensor],
                mode="lines",
                name=f"Engine {eid}",
                opacity=0.8,
            ))

        fig.update_layout(
            xaxis_title="Cycle",
            yaxis_title=selected_sensor,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=500,
            margin=dict(l=40, r=40, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Sensor degradation heatmap
    st.markdown("### Sensor Degradation Heatmap")
    st.markdown("Normalized sensor values across lifecycle (0% = start, 100% = failure)")

    # Sample engines and normalize lifecycle
    sample_engines = sorted(train_df["engine_id"].unique())[:20]
    heatmap_data = []

    for eid in sample_engines:
        engine = train_df[train_df["engine_id"] == eid]
        max_cycle = engine["cycle"].max()
        # Bin into 10 lifecycle segments
        engine = engine.copy()
        engine["life_pct"] = pd.cut(
            engine["cycle"] / max_cycle,
            bins=10,
            labels=[f"{i*10}-{(i+1)*10}%" for i in range(10)],
        )
        for sensor in INFORMATIVE_SENSORS[:8]:
            for pct_label in engine["life_pct"].unique():
                segment = engine[engine["life_pct"] == pct_label][sensor]
                if len(segment) > 0:
                    heatmap_data.append({
                        "Sensor": sensor,
                        "Lifecycle": str(pct_label),
                        "Value": segment.mean(),
                    })

    if heatmap_data:
        heatmap_df = pd.DataFrame(heatmap_data)
        pivot = heatmap_df.groupby(["Sensor", "Lifecycle"])["Value"].mean().reset_index()
        pivot_table = pivot.pivot(index="Sensor", columns="Lifecycle", values="Value")

        fig3 = px.imshow(
            pivot_table,
            color_continuous_scale="RdYlBu_r",
            aspect="auto",
        )
        fig3.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=400,
            margin=dict(l=40, r=40, t=20, b=40),
        )
        st.plotly_chart(fig3, use_container_width=True)

# ============================================================
# PAGE: Model Comparison
# ============================================================
elif page == "Model Comparison":
    st.markdown("# Model Comparison")
    st.divider()

    if not results:
        st.warning("No results found. Run `python run_pipeline.py` first.")
        st.stop()

    # Metrics table
    metrics_df = pd.DataFrame(results["results"])
    st.dataframe(metrics_df.set_index("model"), use_container_width=True)

    # Bar chart comparison
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### RMSE Comparison")
        fig = go.Figure()
        colors = ["#4a9eff", "#50c878", "#ff6b6b"]
        for i, row in enumerate(results["results"]):
            fig.add_trace(go.Bar(
                x=[row["model"]],
                y=[row["rmse"]],
                marker_color=colors[i % len(colors)],
                name=row["model"],
            ))
        fig.update_layout(
            yaxis_title="RMSE (lower is better)",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=400,
            showlegend=False,
            margin=dict(l=40, r=40, t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### NASA Score Comparison")
        fig2 = go.Figure()
        for i, row in enumerate(results["results"]):
            fig2.add_trace(go.Bar(
                x=[row["model"]],
                y=[row["nasa_score"]],
                marker_color=colors[i % len(colors)],
                name=row["model"],
            ))
        fig2.update_layout(
            yaxis_title="NASA Score (lower is better)",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=400,
            showlegend=False,
            margin=dict(l=40, r=40, t=20, b=40),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # R² comparison
    st.markdown("### R² Score")
    fig3 = go.Figure()
    for i, row in enumerate(results["results"]):
        fig3.add_trace(go.Bar(
            x=[row["model"]],
            y=[row["r2"]],
            marker_color=colors[i % len(colors)],
            name=row["model"],
            text=[f"{row['r2']:.4f}"],
            textposition="outside",
        ))
    fig3.update_layout(
        yaxis_title="R² (higher is better)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        showlegend=False,
        margin=dict(l=40, r=40, t=20, b=40),
    )
    st.plotly_chart(fig3, use_container_width=True)

# ============================================================
# PAGE: Predictions
# ============================================================
elif page == "Predictions":
    st.markdown("# Prediction Analysis")
    st.divider()

    if not results or "predictions" not in results:
        st.warning("No predictions found. Run `python run_pipeline.py` first.")
        st.stop()

    preds = results["predictions"]
    y_true = np.array(preds["y_true"])

    model_choice = st.selectbox("Select Model", ["Random Forest", "XGBoost", "LSTM"])
    pred_key = {"Random Forest": "rf_pred", "XGBoost": "xgb_pred", "LSTM": "lstm_pred"}
    y_pred = np.array(preds[pred_key[model_choice]])

    col1, col2 = st.columns(2)

    with col1:
        # Actual vs Predicted scatter
        st.markdown("### Actual vs Predicted RUL")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            marker=dict(color="#4a9eff", size=6, opacity=0.6),
            name="Predictions",
        ))
        # Perfect prediction line
        max_val = max(y_true.max(), y_pred.max())
        fig.add_trace(go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line=dict(color="#ff6b6b", dash="dash"),
            name="Perfect Prediction",
        ))
        fig.update_layout(
            xaxis_title="Actual RUL",
            yaxis_title="Predicted RUL",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=450,
            margin=dict(l=40, r=40, t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Error distribution
        st.markdown("### Prediction Error Distribution")
        errors = y_pred - y_true
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=errors,
            nbinsx=30,
            marker_color="#50c878",
            opacity=0.8,
        ))
        fig2.add_vline(x=0, line_dash="dash", line_color="#ff6b6b")
        fig2.add_vline(x=np.mean(errors), line_dash="dot", line_color="#facc15",
                       annotation_text=f"Mean: {np.mean(errors):.1f}")
        fig2.update_layout(
            xaxis_title="Prediction Error (Pred - Actual)",
            yaxis_title="Count",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=450,
            margin=dict(l=40, r=40, t=20, b=40),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Per-engine predictions
    st.markdown("### Per-Engine Predictions")
    engine_ids = list(range(1, len(y_true) + 1))

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=engine_ids,
        y=y_true,
        name="Actual RUL",
        marker_color="#4a9eff",
        opacity=0.7,
    ))
    fig3.add_trace(go.Scatter(
        x=engine_ids,
        y=y_pred,
        mode="markers",
        name="Predicted RUL",
        marker=dict(color="#ff6b6b", size=8, symbol="diamond"),
    ))
    fig3.update_layout(
        xaxis_title="Engine ID",
        yaxis_title="RUL (cycles)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=40, r=40, t=40, b=40),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Error stats
    st.markdown("### Error Statistics")
    abs_errors = np.abs(errors)
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    stat_col1.metric("Mean Abs Error", f"{np.mean(abs_errors):.1f} cycles")
    stat_col2.metric("Median Abs Error", f"{np.median(abs_errors):.1f} cycles")
    stat_col3.metric("Within ±10 cycles", f"{np.mean(abs_errors <= 10) * 100:.1f}%")
    stat_col4.metric("Within ±20 cycles", f"{np.mean(abs_errors <= 20) * 100:.1f}%")

# ============================================================
# PAGE: Feature Importance
# ============================================================
elif page == "Feature Importance":
    st.markdown("# Feature Importance")
    st.divider()

    if not results:
        st.warning("No results found. Run `python run_pipeline.py` first.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Random Forest — Top 20 Features")
        if "feature_importance_rf" in results:
            fi_rf = results["feature_importance_rf"]
            fi_df = pd.DataFrame(
                {"Feature": list(fi_rf.keys()), "Importance": list(fi_rf.values())}
            ).sort_values("Importance", ascending=True).tail(20)

            fig = go.Figure(go.Bar(
                x=fi_df["Importance"],
                y=fi_df["Feature"],
                orientation="h",
                marker_color="#4a9eff",
            ))
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                height=600,
                margin=dict(l=150, r=40, t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### XGBoost — Top 20 Features")
        if "feature_importance_xgb" in results:
            fi_xgb = results["feature_importance_xgb"]
            fi_df2 = pd.DataFrame(
                {"Feature": list(fi_xgb.keys()), "Importance": list(fi_xgb.values())}
            ).sort_values("Importance", ascending=True).tail(20)

            fig2 = go.Figure(go.Bar(
                x=fi_df2["Importance"],
                y=fi_df2["Feature"],
                orientation="h",
                marker_color="#50c878",
            ))
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                height=600,
                margin=dict(l=150, r=40, t=20, b=40),
            )
            st.plotly_chart(fig2, use_container_width=True)

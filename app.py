import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from xai_sa.perturbations import add_noise, add_missing_values, add_outliers, bootstrap_sample
from xai_sa.explainer import SHAPExplainer
from xai_sa.metrics import (calculate_ev, calculate_cs, calculate_frs, calculate_spearman, 
                            calculate_prs, calculate_drift, calculate_feature_stability, 
                            calculate_oss, get_confidence_level)
from xai_sa.visualizations import (plot_radar_chart, plot_feature_stability_heatmap, 
                                   plot_sensitivity_curve, plot_explanation_drift)
from xai_sa.report import generate_pdf_report

st.set_page_config(page_title="XAI Stability Analyzer", layout="wide", initial_sidebar_state="expanded")

st.title("Explainable AI Stability Analyzer (XAI-SA)")
st.markdown("**Research Question:** Which machine learning models produce the most stable explanations under realistic data perturbations?")

# Initialize session state
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
    st.session_state.X = None
    st.session_state.y = None
    st.session_state.is_classification = True
    st.session_state.model = None
    st.session_state.model_name = None
    st.session_state.explainer = None
    st.session_state.E0 = None
    st.session_state.Ei = None
    st.session_state.metrics = None
    st.session_state.feature_stabilities = None
    st.session_state.weights = {'ev': 0.2, 'cs': 0.2, 'frs': 0.2, 'spearman': 0.2, 'prs': 0.2}

# ================= SIDEBAR =================
st.sidebar.header("Configuration")

# Sidebar: Dataset
st.sidebar.subheader("1. Dataset Selection")
dataset_choice = st.sidebar.selectbox("Select Benchmark Dataset", ["Iris", "Wine", "Breast Cancer", "California Housing"])
if st.sidebar.button("Load Dataset"):
    if dataset_choice == "Iris":
        data = load_iris(as_frame=True)
        st.session_state.is_classification = True
    elif dataset_choice == "Wine":
        data = load_wine(as_frame=True)
        st.session_state.is_classification = True
    elif dataset_choice == "Breast Cancer":
        data = load_breast_cancer(as_frame=True)
        st.session_state.is_classification = True
    elif dataset_choice == "California Housing":
        data = fetch_california_housing(as_frame=True)
        st.session_state.is_classification = False
        
    st.session_state.X = data.data
    st.session_state.y = data.target
    st.session_state.dataset = dataset_choice
    st.sidebar.success(f"Loaded {dataset_choice}")

# Sidebar: Model
st.sidebar.subheader("2. Model Selection")
if st.session_state.is_classification:
    model_options = ["Logistic Regression", "Random Forest", "XGBoost"]
else:
    model_options = ["Linear Regression", "Random Forest Regressor"]
    
model_choice = st.sidebar.selectbox("Select Model", model_options)
if st.sidebar.button("Train Model"):
    if st.session_state.X is not None:
        X_train, X_test, y_train, y_test = train_test_split(st.session_state.X, st.session_state.y, test_size=0.2, random_state=42)
        
        if model_choice == "Logistic Regression":
            model = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])
            is_tree = False
        elif model_choice == "Random Forest":
            model = RandomForestClassifier(random_state=42)
            is_tree = True
        elif model_choice == "XGBoost":
            model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
            is_tree = True
        elif model_choice == "Linear Regression":
            model = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
            is_tree = False
        elif model_choice == "Random Forest Regressor":
            model = RandomForestRegressor(random_state=42)
            is_tree = True
            
        model.fit(X_train, y_train)
        st.session_state.model = model
        st.session_state.model_name = model_choice
        
        # Initialize Explainer
        with st.spinner("Calculating Baseline Explanations..."):
            st.session_state.explainer = SHAPExplainer(model, X_train, is_tree_model=is_tree)
            # Precompute E0 on a small sample for speed
            sample_size = min(100, len(st.session_state.X))
            st.session_state.X_sample = st.session_state.X.sample(n=sample_size, random_state=42)
            st.session_state.E0 = st.session_state.explainer.get_explanations(st.session_state.X_sample)
            st.sidebar.success(f"Trained {model_choice}!")
    else:
        st.sidebar.warning("Load a dataset first.")

# Sidebar: Perturbation Settings
st.sidebar.subheader("3. Perturbation Settings")
perturb_type = st.sidebar.selectbox("Perturbation Type", ["Noise", "Missing Values", "Outliers", "Bootstrap"])
if perturb_type == "Noise":
    level = st.sidebar.slider("Noise Level (Std Dev factor)", 0.01, 0.5, 0.20)
    mode = None
elif perturb_type == "Missing Values":
    level = st.sidebar.slider("Missing Rate", 0.01, 0.5, 0.05)
    mode = st.sidebar.selectbox("Imputation Mode", ["nan", "mean", "knn"])
elif perturb_type == "Outliers":
    level = st.sidebar.slider("Outlier Rate", 0.01, 0.2, 0.02)
    mode = None
elif perturb_type == "Bootstrap":
    level = st.sidebar.slider("Samples", 5, 50, 20)
    mode = None

if st.sidebar.button("Run Perturbation Analysis"):
    if st.session_state.E0 is not None:
        with st.spinner("Applying perturbations & analyzing..."):
            if perturb_type == "Noise":
                perturbed = add_noise(st.session_state.X_sample, [level])[level]
            elif perturb_type == "Missing Values":
                perturbed = add_missing_values(st.session_state.X_sample, [level], mode=mode)[level]
            elif perturb_type == "Outliers":
                perturbed = add_outliers(st.session_state.X_sample, [level])[level]
            elif perturb_type == "Bootstrap":
                perturbed = bootstrap_sample(st.session_state.X_sample, bootstrap_samples=1)[0]
                
            st.session_state.Ei = st.session_state.explainer.get_explanations(perturbed)
            
            E0 = st.session_state.E0
            Ei = st.session_state.Ei
            
            metrics = {
                'ev': calculate_ev(E0, Ei),
                'cs': calculate_cs(E0, Ei),
                'frs': calculate_frs(E0, Ei),
                'spearman': calculate_spearman(E0, Ei),
                'prs': calculate_prs(E0, Ei),
                'drift': calculate_drift(E0, Ei)
            }
            st.session_state.metrics = metrics
            st.session_state.feature_stabilities = calculate_feature_stability(E0, Ei)
            st.sidebar.success("Analysis Complete!")
    else:
        st.sidebar.warning("Train a model first.")

# Sidebar: OSS Weights
st.sidebar.subheader("4. OSS Weights")
with st.sidebar.expander("Configure Weights"):
    w_ev = st.number_input("EV Weight", 0.0, 1.0, 0.2)
    w_cs = st.number_input("CS Weight", 0.0, 1.0, 0.2)
    w_frs = st.number_input("FRS Weight", 0.0, 1.0, 0.2)
    w_spearman = st.number_input("Spearman Weight", 0.0, 1.0, 0.2)
    w_prs = st.number_input("PRS Weight", 0.0, 1.0, 0.2)
    st.session_state.weights = {'ev': w_ev, 'cs': w_cs, 'frs': w_frs, 'spearman': w_spearman, 'prs': w_prs}

# Sidebar: Export
st.sidebar.subheader("5. Export Report")
if st.sidebar.button("Generate PDF Report"):
    if st.session_state.metrics is not None:
        with st.spinner("Generating PDF..."):
            oss = calculate_oss(st.session_state.metrics, st.session_state.weights)
            confidence = get_confidence_level(oss)
            # report.py now uses matplotlib internally — no kaleido, near-instant
            pdf_bytes = generate_pdf_report(
                model_name=st.session_state.model_name,
                dataset_name=st.session_state.dataset,
                metrics=st.session_state.metrics,
                oss=oss,
                confidence=confidence
            )
            st.sidebar.download_button("Download PDF", data=pdf_bytes, file_name="stability_report.pdf", mime="application/pdf")
    else:
        st.sidebar.warning("Run analysis first.")

# ================= MAIN AREA =================

tabs = st.tabs([
    "1. Dataset Overview", 
    "2. Baseline SHAP", 
    "3. Stability Metrics", 
    "4. Sensitivity Analysis", 
    "5. Visualizations", 
    "6. Benchmark Comparison"
])

# Tab 1: Dataset Overview
with tabs[0]:
    st.header("Dataset Overview")
    if st.session_state.X is not None:
        st.write(f"**Current Dataset:** {st.session_state.dataset}")
        st.write(f"**Shape:** {st.session_state.X.shape[0]} samples, {st.session_state.X.shape[1]} features.")
        st.dataframe(st.session_state.X.head())
    else:
        st.info("Use the sidebar to load a dataset.")

# Tab 2: Baseline SHAP
with tabs[1]:
    st.header("Baseline SHAP Explanations")
    if st.session_state.E0 is not None:
        st.write(f"**Model:** {st.session_state.model_name}")
        st.write("Mean Absolute SHAP Values (Global Feature Importance):")
        global_importance = st.session_state.E0.abs().mean().sort_values(ascending=False)
        st.bar_chart(global_importance)
    else:
        st.info("Train a model from the sidebar to view baseline explanations.")

# Tab 3: Stability Metrics
with tabs[2]:
    st.header("Stability Metrics")
    if st.session_state.metrics is not None:
        oss = calculate_oss(st.session_state.metrics, st.session_state.weights)
        confidence = get_confidence_level(oss)
        
        st.metric("Overall Stability Score (OSS)", f"{oss:.4f}", confidence)
        
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("EV", f"{st.session_state.metrics['ev']:.4f}")
        col2.metric("CS", f"{st.session_state.metrics['cs']:.4f}")
        col3.metric("FRS", f"{st.session_state.metrics['frs']:.4f}")
        col4.metric("Spearman", f"{st.session_state.metrics['spearman']:.4f}")
        col5.metric("PRS", f"{st.session_state.metrics['prs']:.4f}")
        
        st.subheader("Feature Stability Heatmap")
        fig_hm = plot_feature_stability_heatmap(st.session_state.feature_stabilities)
        st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.info("Run Perturbation Analysis from the sidebar to generate metrics.")

# Tab 4: Sensitivity Analysis
with tabs[3]:
    st.header("Perturbation Sensitivity Curves")
    if st.session_state.E0 is not None:
        if st.button("Generate Sensitivity Curves"):
            with st.spinner("Evaluating across multiple noise levels..."):
                levels = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
                perturbed_dicts = add_noise(st.session_state.X_sample, levels)
                
                oss_scores = []
                drift_scores = []
                
                for l in levels:
                    Ei_l = st.session_state.explainer.get_explanations(perturbed_dicts[l])
                    m = {
                        'ev': calculate_ev(st.session_state.E0, Ei_l),
                        'cs': calculate_cs(st.session_state.E0, Ei_l),
                        'frs': calculate_frs(st.session_state.E0, Ei_l),
                        'spearman': calculate_spearman(st.session_state.E0, Ei_l),
                        'prs': calculate_prs(st.session_state.E0, Ei_l),
                    }
                    oss_scores.append(calculate_oss(m, st.session_state.weights))
                    drift_scores.append(calculate_drift(st.session_state.E0, Ei_l))
                    
                fig_sens = plot_sensitivity_curve(levels, oss_scores)
                st.plotly_chart(fig_sens, use_container_width=True)
                
                fig_drift = plot_explanation_drift(levels, drift_scores)
                st.plotly_chart(fig_drift, use_container_width=True)
    else:
        st.info("Train a model first.")

# Tab 5: Visualizations
with tabs[4]:
    st.header("Stability Radar Chart")
    if st.session_state.metrics is not None:
        fig_radar = plot_radar_chart(st.session_state.metrics, title=f"Stability of {st.session_state.model_name}")
        st.plotly_chart(fig_radar, use_container_width=True)
    else:
        st.info("Run Perturbation Analysis to generate charts.")

# Tab 6: Benchmark Comparison
with tabs[5]:
    st.header("🏆 Benchmark Leaderboard")
    st.markdown("Run `experiments.py` to generate the full benchmark suite across all datasets.")
    
    if os.path.exists("benchmark_results.csv"):
        leaderboard = pd.read_csv("benchmark_results.csv")
        # Format the dataframe for display
        display_df = leaderboard[["Dataset", "Model", "Score_Str"]].rename(columns={"Score_Str": "OSS"})
        st.dataframe(display_df, use_container_width=True)
    else:
        st.info("No benchmark results found. Run `python experiments.py` locally.")

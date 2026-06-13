import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from xai_sa.perturbations import add_noise
from xai_sa.explainer import SHAPExplainer
from xai_sa.metrics import (calculate_ev, calculate_cs, calculate_frs, calculate_spearman, 
                            calculate_prs, calculate_oss)

def run_benchmark():
    print("Starting Benchmark Experiments...\n")
    
    datasets = {
        "Iris": (load_iris(as_frame=True), True),
        "Wine": (load_wine(as_frame=True), True),
        "Breast Cancer": (load_breast_cancer(as_frame=True), True),
        "California Housing": (fetch_california_housing(as_frame=True), False)
    }
    
    results = []
    
    noise_levels_for_curve = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]
    eval_noise = 0.20 # Main noise level for leaderboard
    n_bootstrap_runs = 5 # Number of runs for confidence intervals
    
    for ds_name, (data, is_clf) in datasets.items():
        print(f"{"="*40}\nEvaluating Dataset: {ds_name}\n{"="*40}")
        X, y = data.data, data.target
        # Subsample for speed during experiment script if it's large
        if len(X) > 1000:
            X, _, y, _ = train_test_split(X, y, train_size=500, random_state=42)
            
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        models = {}
        if is_clf:
            models["Logistic Regression"] = (Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]), False)
            models["Random Forest"] = (RandomForestClassifier(random_state=42), True)
            models["XGBoost"] = (xgb.XGBClassifier(random_state=42, eval_metric='logloss'), True)
        else:
            models["Linear Regression"] = (Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]), False)
            models["Random Forest Regressor"] = (RandomForestRegressor(random_state=42), True)
            
        for model_name, (model, is_tree) in models.items():
            print(f"  Training {model_name}...")
            model.fit(X_train, y_train)
            
            explainer = SHAPExplainer(model, X_train, is_tree_model=is_tree)
            
            X_sample = X_test.sample(n=min(50, len(X_test)), random_state=42)
            
            # Baseline SHAP
            E0 = explainer.get_explanations(X_sample)
            
            # Generate Sensitivity Curve (for the first run, to demonstrate degradation)
            print(f"    Sensitivity Curve (Noise vs OSS):")
            curve_scores = []
            for level in noise_levels_for_curve:
                X_perturbed_curve = add_noise(X_sample, [level])[level]
                Ei_curve = explainer.get_explanations(X_perturbed_curve)
                m = {
                    'ev': calculate_ev(E0, Ei_curve),
                    'cs': calculate_cs(E0, Ei_curve),
                    'frs': calculate_frs(E0, Ei_curve),
                    'spearman': calculate_spearman(E0, Ei_curve),
                    'prs': calculate_prs(E0, Ei_curve)
                }
                curve_scores.append(f"{level}: {calculate_oss(m):.2f}")
            print(f"      {', '.join(curve_scores)}")
            
            # Benchmark Run (with confidence intervals)
            run_scores = []
            for run_idx in range(n_bootstrap_runs):
                # Add different noise realizations
                X_perturbed = add_noise(X_sample, [eval_noise])[eval_noise]
                Ei = explainer.get_explanations(X_perturbed)
                
                metrics = {
                    'ev': calculate_ev(E0, Ei),
                    'cs': calculate_cs(E0, Ei),
                    'frs': calculate_frs(E0, Ei),
                    'spearman': calculate_spearman(E0, Ei),
                    'prs': calculate_prs(E0, Ei)
                }
                run_scores.append(calculate_oss(metrics))
            
            mean_oss = np.mean(run_scores)
            std_oss = np.std(run_scores)
            
            print(f"    Leaderboard Score (Noise={eval_noise}): {mean_oss:.4f} ± {std_oss:.3f}\n")
            
            results.append({
                "Dataset": ds_name,
                "Model": model_name,
                "OSS Mean": mean_oss,
                "OSS Std": std_oss,
                "Score_Str": f"{mean_oss:.4f} ± {std_oss:.3f}"
            })
            
    df_results = pd.DataFrame(results)
    
    # Calculate Ranking
    df_results = df_results.sort_values(by=["Dataset", "OSS Mean"], ascending=[True, False])
    
    print("\n" + "="*50)
    print("Benchmark Leaderboard (OSS Mean ± Std at Noise=0.20)")
    print("="*50)
    
    # Clean output for leaderboard
    leaderboard = df_results[["Dataset", "Model", "Score_Str"]].rename(columns={"Score_Str": "OSS"})
    print(leaderboard.to_string(index=False))
    
    df_results.to_csv("benchmark_results.csv", index=False)
    print("\nResults saved to benchmark_results.csv")

if __name__ == "__main__":
    run_benchmark()

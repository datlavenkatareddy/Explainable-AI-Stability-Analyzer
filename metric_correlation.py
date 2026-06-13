import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from xai_sa.perturbations import add_noise
from xai_sa.explainer import SHAPExplainer
from xai_sa.metrics import calculate_ev, calculate_cs, calculate_frs, calculate_spearman, calculate_prs

def run_correlation_analysis():
    print("Running Metric Correlation Analysis...")
    
    # Load dataset
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    explainer = SHAPExplainer(model, X_train, is_tree_model=True)
    
    # Sample for performance
    X_sample = X_test.sample(n=min(100, len(X_test)), random_state=42)
    E0 = explainer.get_explanations(X_sample)
    
    n_runs = 50
    noise_level = 0.20
    
    results = {
        'EV': [],
        'CS': [],
        'FRS': [],
        'Spearman': [],
        'PRS': []
    }
    
    print(f"Generating {n_runs} perturbed samples to compute metrics...")
    for i in range(n_runs):
        X_perturbed = add_noise(X_sample, [noise_level])[noise_level]
        Ei = explainer.get_explanations(X_perturbed)
        
        results['EV'].append(calculate_ev(E0, Ei))
        results['CS'].append(calculate_cs(E0, Ei))
        results['FRS'].append(calculate_frs(E0, Ei))
        results['Spearman'].append(calculate_spearman(E0, Ei))
        results['PRS'].append(calculate_prs(E0, Ei))
        
        if (i+1) % 10 == 0:
            print(f"  Completed {i+1}/{n_runs} runs...")
            
    df_metrics = pd.DataFrame(results)
    
    # Compute correlation matrix
    corr_matrix = df_metrics.corr()
    
    print("\nMetric Correlation Matrix:")
    print(corr_matrix)
    
    # Generate Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1, center=0)
    plt.title("Stability Metric Correlation Heatmap")
    plt.tight_layout()
    
    # Save Heatmap
    import os
    if not os.path.exists("docs"):
        os.makedirs("docs")
    heatmap_path = "docs/metric_correlation_heatmap.png"
    plt.savefig(heatmap_path)
    print(f"\nHeatmap saved to {heatmap_path}")

if __name__ == "__main__":
    run_correlation_analysis()

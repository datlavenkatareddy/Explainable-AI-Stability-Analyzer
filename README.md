# Explainable AI Stability Analyzer (XAI-SA)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/username/xai-sa/actions/workflows/test.yml/badge.svg)](https://github.com/username/xai-sa/actions/workflows/test.yml)

**Quantifying the robustness of machine learning explanations under real-world data perturbations.**

---

## 1. Motivation

While explainability tools like SHAP and LIME tell us *how* models make decisions, they don't answer a critical question for production systems: **Will these explanations remain trustworthy if the data shifts slightly?**

In real-world environments, sensor noise occurs, values go missing, and data distributions drift. If an explanation changes drastically due to minor noise, it becomes untrustworthy. XAI-SA is a framework to measure that fragility.

## 2. Research Question

*Which machine learning models produce the most stable explanations under realistic data perturbations?*

## 3. Architecture

```mermaid
graph TD
    A[Dataset] --> B[Train ML Model]
    B --> C[Generate Explanations <br/> e.g., SHAP E0]
    A --> D[Apply Perturbations]
    D --> E(Noise, Missing Values, Outliers)
    E --> F[Regenerate Explanations <br/> e.g., SHAP Ei]
    C --> G[Compare Explanation Drift]
    F --> G
    G --> H[Compute Stability Metrics]
    H --> I[Generate Overall Stability Score OSS]
    I --> J[Interactive Dashboard]
```

## 4. Stability Metrics Formulation

The Overall Stability Score (OSS) is a weighted combination of multiple independent stability dimensions:

$$ OSS = w_1 EV + w_2 CS + w_3 FRS + w_4 PRS + w_5 Spearman $$

- **EV (Explanation Variance):** Sensitivity to explanation spread.
- **CS (Cosine Stability):** Directional consistency of the explanation vectors.
- **FRS (Feature Rank Stability):** Consistency of the top-K most important features.
- **Spearman Rank Correlation:** Overall global feature importance ranking consistency.
- **PRS (Perturbation Robustness Score):** Resistance to degradation, mapped from Mean Squared Error.

## 5. Experimental Results

We evaluated 4 benchmark datasets across 4 models (Logistic Regression, Linear Regression, Random Forest, XGBoost) under severe data perturbations (Noise Level = 0.20) using 5 bootstrap iterations to compute Confidence Intervals.

**Key Findings:**
* **Random Forest** achieved the highest stability on Iris and Breast Cancer datasets.
* **Logistic Regression** achieved the highest stability on Wine.
* **Linear Regression** achieved the highest stability on California Housing.

**Conclusion:** Explanation stability is highly dataset-dependent, but Random Forest consistently exhibits superior explanatory resilience over Gradient Boosting architectures.

### Benchmark Leaderboard (Noise=0.20)

Evaluated with 5 bootstrap runs at noise level = 0.20. Models ranked by OSS Mean within each dataset.

| Dataset | Best Model | OSS Mean ± Std |
|---------|------------|----------------|
| Iris | XGBoost | **0.9560 ± 0.010** |
| Wine | Logistic Regression | **0.9600 ± 0.015** |
| Breast Cancer | Random Forest | **0.8524 ± 0.024** |
| California Housing | Linear Regression | **0.9511 ± 0.005** |

> **Key Finding:** No single model dominates across all datasets — explanation stability is **dataset-dependent**. XGBoost excels on Iris, Logistic Regression leads on Wine, while Random Forest performs best on the high-dimensional Breast Cancer dataset.

## 6. Installation & Quick Start

```bash
git clone https://github.com/username/xai-sa.git
cd xai-sa
pip install -r requirements.txt
```

**Launch the Interactive Dashboard:**
```bash
streamlit run app.py
```

**Run the Benchmark Suite Locally:**
```bash
python experiments.py
```

## 7. Dashboard & Visualizations

Explore the interactive Streamlit dashboard which features perturbation controls, feature stability heatmaps, and noise sensitivity curves. 

*(Note: Add screenshots to the `docs/` folder to populate these views)*
- ![Metric Correlation Heatmap](docs/metric_correlation_heatmap.png)
- *Add Radar Chart Screenshot here*
- *Add Dashboard Screenshot here*

Check out the `examples/` directory for Jupyter Notebooks demonstrating programmatic usage.

## 8. Future Work

- **LIME Integration:** Compare the stability of SHAP vs. LIME.
- **Categorical Perturbations:** Implement random category swapping for mixed-type datasets.
- **Time-Series Drift:** Measure explanation stability across temporal batches.

  # Explainable AI Stability Analyzer (XAI-SA)

🚀 Live Demo:
https://explainable-ai-stability-analyzer-jfyamujryvqv8u465msxzv.streamlit.app

📂 GitHub Repository:
https://github.com/datlavenkatareddy/Explainable-AI-Stability-Analyzer

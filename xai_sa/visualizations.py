import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def plot_radar_chart(metrics_dict, title="Stability Metrics"):
    """
    Creates a radar chart for the stability metrics.
    """
    categories = ['EV', 'CS', 'FRS', 'Spearman', 'PRS']
    values = [
        metrics_dict.get('ev', 0),
        metrics_dict.get('cs', 0),
        metrics_dict.get('frs', 0),
        metrics_dict.get('spearman', 0),
        metrics_dict.get('prs', 0)
    ]
    
    # Close the loop
    categories = categories + [categories[0]]
    values = values + [values[0]]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Model Stability'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        title=title
    )
    
    return fig

def plot_feature_stability_heatmap(stabilities_dict):
    """
    Creates a heatmap of feature stabilities.
    """
    df = pd.DataFrame([stabilities_dict]).T
    df.columns = ['Stability']
    df = df.sort_values(by='Stability', ascending=False)
    
    fig = px.imshow(
        df,
        text_auto=True,
        aspect="auto",
        labels=dict(x="", y="Feature", color="Stability"),
        color_continuous_scale="RdYlGn",
        zmin=0, zmax=1,
        title="Feature Stability Heatmap"
    )
    return fig

def plot_sensitivity_curve(levels, oss_scores, x_label="Perturbation Level"):
    """
    Plots the sensitivity curve (e.g., Noise vs OSS).
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=levels, y=oss_scores, mode='lines+markers', name='OSS'))
    
    # Add confidence bands
    fig.add_hrect(y0=0.90, y1=1.0, fillcolor="green", opacity=0.2, line_width=0, annotation_text="Very Stable")
    fig.add_hrect(y0=0.75, y1=0.90, fillcolor="lightgreen", opacity=0.2, line_width=0, annotation_text="Stable")
    fig.add_hrect(y0=0.50, y1=0.75, fillcolor="yellow", opacity=0.2, line_width=0, annotation_text="Moderately Stable")
    fig.add_hrect(y0=0.0, y1=0.50, fillcolor="red", opacity=0.2, line_width=0, annotation_text="Unstable")
    
    fig.update_layout(
        title="Perturbation Sensitivity Curve",
        xaxis_title=x_label,
        yaxis_title="Overall Stability Score (OSS)",
        yaxis_range=[0, 1]
    )
    
    return fig

def plot_explanation_drift(levels, drift_scores, x_label="Perturbation Level"):
    """
    Plots the explanation drift curve.
    """
    fig = px.line(
        x=levels, y=drift_scores, markers=True,
        labels={'x': x_label, 'y': 'Explanation Drift (L2 Norm)'},
        title="Explanation Drift Curve"
    )
    return fig

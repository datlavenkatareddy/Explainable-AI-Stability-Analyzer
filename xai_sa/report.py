import os
import io
import math
import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend, no display needed
import matplotlib.pyplot as plt
from fpdf import FPDF

class StabilityReportPDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Explainable AI Stability Analyzer (XAI-SA) Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()} | Generated on {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}', 0, 0, 'C')

def _generate_radar_chart_matplotlib(metrics, save_path):
    """
    Generates a radar chart using matplotlib (no kaleido needed).
    Much faster than Plotly write_image - renders in milliseconds.
    """
    labels = {
        'ev': 'EV', 'cs': 'CS', 'frs': 'FRS',
        'spearman': 'Spearman', 'prs': 'PRS'
    }
    keys = [k for k in labels if k in metrics]
    values = [metrics[k] for k in keys]
    names = [labels[k] for k in keys]

    N = len(keys)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#1A1D24')
    ax.set_facecolor('#1A1D24')

    ax.plot(angles, values, linewidth=2, linestyle='solid', color='#6C63FF')
    ax.fill(angles, values, alpha=0.25, color='#6C63FF')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(names, color='white', fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], color='grey', fontsize=8)
    ax.tick_params(colors='white')
    ax.spines['polar'].set_color('#444')
    ax.grid(color='#444', linestyle='--', linewidth=0.5)

    plt.title('Stability Radar', color='white', fontsize=13, pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)

def generate_pdf_report(model_name, dataset_name, metrics, oss, confidence, radar_path=None, drift_path=None):
    """
    Generates a PDF report containing the stability analysis results.
    Uses matplotlib for the radar chart (fast, no kaleido required).
    """
    # Generate radar chart with matplotlib
    _temp_radar = "temp/_radar_report.png"
    if not os.path.exists("temp"):
        os.makedirs("temp")
    _generate_radar_chart_matplotlib(metrics, _temp_radar)

    pdf = StabilityReportPDF()
    pdf.add_page()

    # 1. Overview
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '1. Overview', 0, 1)
    pdf.set_font('Arial', '', 11)
    pdf.cell(0, 8, f'Model: {model_name}', 0, 1)
    pdf.cell(0, 8, f'Dataset: {dataset_name}', 0, 1)
    pdf.cell(0, 8, f'Overall Stability Score (OSS): {oss:.4f}', 0, 1)
    pdf.cell(0, 8, f'Confidence Level: {confidence}', 0, 1)
    pdf.ln(5)

    # 2. Detailed Metrics
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '2. Detailed Stability Metrics', 0, 1)
    pdf.set_font('Arial', '', 11)

    label_map = {
        'ev': 'Explanation Variance (EV)',
        'cs': 'Cosine Stability (CS)',
        'frs': 'Feature Rank Stability (FRS)',
        'prs': 'Perturbation Robustness Score (PRS)',
        'spearman': 'Spearman Rank Correlation',
        'drift': 'Explanation Drift'
    }
    for k, v in metrics.items():
        name = label_map.get(k, k.upper())
        pdf.cell(0, 8, f'{name}: {v:.4f}', 0, 1)
    pdf.ln(5)

    # 3. Radar Chart
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '3. Stability Radar Chart', 0, 1)
    if os.path.exists(_temp_radar):
        pdf.image(_temp_radar, x=30, w=140)
        pdf.ln(5)

    # 4. Drift Curve (optional)
    if drift_path and os.path.exists(drift_path):
        if pdf.get_y() > 200:
            pdf.add_page()
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 10, '4. Explanation Drift Curve', 0, 1)
        pdf.image(drift_path, x=10, w=150)

    return bytes(pdf.output())

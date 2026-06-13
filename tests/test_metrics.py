import pandas as pd
import numpy as np
from xai_sa.metrics import calculate_ev, calculate_prs, calculate_oss

def test_calculate_ev_perfect():
    """Test Explanation Variance when E0 and Ei are identical."""
    E0 = pd.DataFrame({'f1': [0.1, 0.2], 'f2': [0.3, 0.4]})
    Ei = pd.DataFrame({'f1': [0.1, 0.2], 'f2': [0.3, 0.4]})
    
    score = calculate_ev(E0, Ei)
    assert score == 1.0, f"Expected 1.0 for identical explanations, got {score}"

def test_calculate_prs_perfect():
    """Test Perturbation Robustness Score when E0 and Ei are identical."""
    E0 = pd.DataFrame({'f1': [0.1, 0.2], 'f2': [0.3, 0.4]})
    Ei = pd.DataFrame({'f1': [0.1, 0.2], 'f2': [0.3, 0.4]})
    
    score = calculate_prs(E0, Ei)
    assert score == 1.0, f"Expected 1.0 for identical explanations, got {score}"

def test_calculate_oss():
    """Test Overall Stability Score weights and calculations."""
    metrics = {
        'ev': 0.8,
        'cs': 0.9,
        'frs': 0.7,
        'spearman': 0.6,
        'prs': 0.5
    }
    weights = {'ev': 0.2, 'cs': 0.2, 'frs': 0.2, 'spearman': 0.2, 'prs': 0.2}
    
    score = calculate_oss(metrics, weights)
    expected = (0.8+0.9+0.7+0.6+0.5) / 5
    assert np.isclose(score, expected), f"Expected {expected}, got {score}"

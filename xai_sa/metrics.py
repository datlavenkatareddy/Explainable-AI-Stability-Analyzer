import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import mean_squared_error

def calculate_ev(E0, Ei):
    """
    Explanation Variance (EV).
    Lower variance is better (more stable).
    Returns a score normalized to [0, 1] where 1 is best (low variance).
    """
    # Variance of the differences
    diff = E0 - Ei
    var = np.var(diff.values)
    var_E0 = np.var(E0.values) + 1e-6
    # Convert variance to a [0, 1] score. High variance relative to E0 -> score near 0
    score = np.exp(-5.0 * (var / var_E0))
    return score

def calculate_cs(E0, Ei):
    """
    Cosine Stability (CS).
    Measures the directional consistency of explanations.
    Returns mean cosine similarity across all samples [0, 1].
    """
    similarities = []
    for i in range(len(E0)):
        vec0 = E0.iloc[i].values
        veci = Ei.iloc[i].values
        
        # Handle zero vectors to avoid division by zero
        if np.all(vec0 == 0) and np.all(veci == 0):
            similarities.append(1.0)
        elif np.all(vec0 == 0) or np.all(veci == 0):
            similarities.append(0.0)
        else:
            # cosine distance is 1 - cosine similarity
            # we want similarity
            sim = 1 - cosine(vec0, veci)
            # Clip to [0, 1] to avoid floating point issues giving > 1 or < 0
            sim = max(0.0, min(1.0, sim))
            similarities.append(sim)
            
    return np.mean(similarities)

def calculate_frs(E0, Ei):
    """
    Feature Rank Stability (FRS).
    Measures per-sample rank consistency of feature importances
    using Kendall's tau rank correlation, averaged across all samples.
    Returns a score in [0, 1] where 1 = perfect rank stability.
    """
    taus = []
    for i in range(len(E0)):
        vec0 = np.abs(E0.iloc[i].values)
        veci = np.abs(Ei.iloc[i].values)
        
        # Kendall tau measures agreement between two rankings
        if np.all(vec0 == 0) and np.all(veci == 0):
            taus.append(1.0)
        elif np.std(vec0) == 0 or np.std(veci) == 0:
            # Constant vector — no ranking information
            taus.append(0.5)  # Neutral score
        else:
            tau, _ = kendalltau(vec0, veci)
            # Map from [-1, 1] to [0, 1]
            taus.append((tau + 1) / 2)
            
    return float(np.mean(taus))

def calculate_spearman(E0, Ei):
    """
    Spearman Rank Correlation.
    Measures whether global feature importance rankings stay consistent.
    """
    rank_0 = E0.abs().mean().sort_values(ascending=False).index.tolist()
    rank_i = Ei.abs().mean().sort_values(ascending=False).index.tolist()
    
    # Create rank arrays aligned by column names
    cols = E0.columns
    r0 = [rank_0.index(c) for c in cols]
    ri = [rank_i.index(c) for c in cols]
    
    corr, _ = spearmanr(r0, ri)
    
    # Map from [-1, 1] to [0, 1]
    return (corr + 1) / 2

def calculate_prs(E0, Ei):
    """
    Perturbation Robustness Score (PRS).
    Measures degradation resistance. 1 - (MSE / variance of E0).
    Bounded to [0, 1].
    """
    mse = mean_squared_error(E0, Ei)
    var_E0 = np.var(E0.values)
    
    if var_E0 == 0:
        return 1.0 if mse == 0 else 0.0
        
    prs = 1 - (mse / var_E0)
    return max(0.0, min(1.0, prs))

def calculate_drift(E0, Ei):
    """
    Explanation Drift. L2 norm of the difference.
    """
    return np.linalg.norm((E0 - Ei).values, ord=2)

def calculate_feature_stability(E0, Ei):
    """
    Feature Stability Analysis.
    Calculates a stability score [0,1] for each individual feature.
    Using normalized absolute difference.
    """
    stabilities = {}
    for col in E0.columns:
        diff = np.abs(E0[col] - Ei[col]).mean()
        mean_abs_0 = np.abs(E0[col]).mean()
        
        if mean_abs_0 == 0:
            stabilities[col] = 1.0 if diff == 0 else 0.0
        else:
            # Score: 1 - (diff / (mean_abs_0 + epsilon))
            score = 1 - min(1.0, diff / (mean_abs_0 + 1e-6))
            stabilities[col] = max(0.0, score)
            
    return stabilities

def calculate_oss(metrics_dict, weights=None):
    """
    Overall Stability Score (OSS).
    Weighted combination of EV, CS, FRS, PRS, Spearman.
    """
    if weights is None:
        weights = {'ev': 0.2, 'cs': 0.2, 'frs': 0.2, 'prs': 0.2, 'spearman': 0.2}
        
    oss = (
        weights['ev'] * metrics_dict.get('ev', 0) +
        weights['cs'] * metrics_dict.get('cs', 0) +
        weights['frs'] * metrics_dict.get('frs', 0) +
        weights['prs'] * metrics_dict.get('prs', 0) +
        weights['spearman'] * metrics_dict.get('spearman', 0)
    )
    
    return oss

def get_confidence_level(oss):
    """
    Returns the human-readable confidence level based on OSS.
    """
    if oss > 0.90:
        return "Very Stable"
    elif oss > 0.75:
        return "Stable"
    elif oss > 0.50:
        return "Moderately Stable"
    else:
        return "Unstable"

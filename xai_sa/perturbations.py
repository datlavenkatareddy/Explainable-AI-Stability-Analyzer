import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer

def add_noise(X, noise_levels=[0.01, 0.05, 0.1, 0.2, 0.3]):
    """
    Adds Gaussian noise to numerical features based on their standard deviation.
    Returns a dictionary of perturbed datasets for each noise level.
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
        
    perturbed_datasets = {}
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    stds = X[numerical_cols].std()
    
    for level in noise_levels:
        X_perturbed = X.copy()
        noise = np.random.normal(0, stds * level, size=(len(X), len(numerical_cols)))
        X_perturbed[numerical_cols] += noise
        perturbed_datasets[level] = X_perturbed
        
    return perturbed_datasets

def add_missing_values(X, missing_rates=[0.01, 0.05, 0.1, 0.2], mode='nan'):
    """
    Introduces missing values and optionally imputes them.
    Modes:
    - 'nan': Leaves as NaN
    - 'mean': Mean imputation
    - 'knn': KNN imputation
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
        
    perturbed_datasets = {}
    
    for rate in missing_rates:
        X_perturbed = X.copy()
        
        # Introduce NaNs randomly
        mask = np.random.rand(*X_perturbed.shape) < rate
        X_perturbed[mask] = np.nan
        
        if mode == 'mean':
            imputer = SimpleImputer(strategy='mean')
            X_perturbed = pd.DataFrame(imputer.fit_transform(X_perturbed), columns=X.columns)
        elif mode == 'knn':
            imputer = KNNImputer(n_neighbors=5)
            X_perturbed = pd.DataFrame(imputer.fit_transform(X_perturbed), columns=X.columns)
            
        perturbed_datasets[rate] = X_perturbed
        
    return perturbed_datasets

def add_outliers(X, outlier_rates=[0.01, 0.02, 0.05, 0.1]):
    """
    Injects outliers by scaling random values by a large factor (e.g., 5x std).
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
        
    perturbed_datasets = {}
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    stds = X[numerical_cols].std()
    means = X[numerical_cols].mean()
    
    for rate in outlier_rates:
        X_perturbed = X.copy()
        
        # Determine number of outliers per column based on rate
        n_outliers = int(len(X) * rate)
        
        for col in numerical_cols:
            outlier_indices = np.random.choice(X.index, n_outliers, replace=False)
            # Create outliers: either 5 stds above or below mean randomly
            directions = np.random.choice([-1, 1], n_outliers)
            X_perturbed.loc[outlier_indices, col] = means[col] + directions * 5 * stds[col]
            
        perturbed_datasets[rate] = X_perturbed
        
    return perturbed_datasets

def bootstrap_sample(X, y=None, bootstrap_samples=20):
    """
    Generates bootstrap samples (sampling with replacement).
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
        
    samples = []
    
    for _ in range(bootstrap_samples):
        indices = np.random.choice(X.index, len(X), replace=True)
        X_boot = X.loc[indices].copy()
        X_boot.reset_index(drop=True, inplace=True)
        
        if y is not None:
            if isinstance(y, pd.Series):
                y_boot = y.loc[indices].copy()
                y_boot.reset_index(drop=True, inplace=True)
            else:
                y_boot = y[indices].copy()
            samples.append((X_boot, y_boot))
        else:
            samples.append(X_boot)
            
    return samples

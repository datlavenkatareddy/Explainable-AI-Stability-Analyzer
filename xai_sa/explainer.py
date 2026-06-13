import shap
import pandas as pd
import numpy as np

class SHAPExplainer:
    def __init__(self, model, X_train=None, is_tree_model=True):
        """
        Initializes the SHAP Explainer.
        
        Args:
            model: The trained machine learning model.
            X_train: The training data (needed for Linear/Kernel explainers).
            is_tree_model: Boolean indicating if the model is tree-based (RF, XGBoost) 
                           or linear (Logistic Regression, Linear Regression).
        """
        self.model = model
        self.is_tree_model = is_tree_model
        
        if self.is_tree_model:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            if X_train is None:
                raise ValueError("X_train must be provided for non-tree models.")
            # For linear models
            try:
                # If it's a pipeline, we try to pass just the underlying linear model
                # but this means the SHAP values won't account for the scaler.
                # Since we want to account for the scaler, we go straight to KernelExplainer
                raise Exception("Force fallback to KernelExplainer for Pipelines")
            except Exception:
                # Fallback to KernelExplainer if Linear fails or model is a pipeline
                # Subsample X_train for performance
                X_train_summary = shap.sample(X_train, 100) if len(X_train) > 100 else X_train
                
                # Wrap the predict function to avoid SHAP trying to set feature_names_in_ on Pipeline
                def predict_fn(X_data):
                    # Convert to DataFrame if it's a numpy array to keep feature names
                    if isinstance(X_data, np.ndarray) and hasattr(X_train, 'columns'):
                        X_data = pd.DataFrame(X_data, columns=X_train.columns)
                    return self.model.predict(X_data)
                    
                self.explainer = shap.KernelExplainer(predict_fn, X_train_summary)
                
    def get_explanations(self, X):
        """
        Generates SHAP values for the given dataset X.
        Returns a DataFrame of SHAP values matching the columns of X.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        shap_values = self.explainer.shap_values(X)
        
        # Handle multi-class classification outputs (list of arrays)
        if isinstance(shap_values, list):
            # For simplicity in stability analysis, we'll often just take the mean 
            # across classes or focus on class 1 for binary classification.
            # Here we sum the absolute values across classes to get overall importance
            shap_values = np.sum(np.abs(shap_values), axis=0)
        elif len(shap_values.shape) == 3:
            # Another format for multi-class (samples, features, classes)
            shap_values = np.sum(np.abs(shap_values), axis=2)
            
        return pd.DataFrame(shap_values, columns=X.columns)
        
    def get_global_importance(self, X):
        """
        Returns the global feature importance as the mean absolute SHAP value per feature.
        """
        shap_values = self.get_explanations(X)
        return shap_values.abs().mean().sort_values(ascending=False)

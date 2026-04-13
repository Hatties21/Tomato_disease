"""
SHAP Analyzer for Tabular Data Explainability

Provides SHAP (SHapley Additive exPlanations) values for tabular branch predictions
to explain which clinical features contribute most to the risk assessment.
"""

import numpy as np
import shap
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SHAPResult:
    """SHAP analysis result"""
    shap_values: np.ndarray  # SHAP values for each feature
    feature_names: List[str]  # Feature names
    feature_values: np.ndarray  # Actual feature values
    base_value: float  # Base prediction value
    top_features: List[Tuple[str, float]]  # Top contributing features


class SHAPAnalyzer:
    """
    SHAP Analyzer for explaining tabular model predictions.
    
    Implements:
    - Requirement 6.1: SHAP values computation
    - Requirement 6.2: Top risk factors identification
    - Requirement 6.3: SHAP visualization
    - Requirement 6.4: Feature contribution aggregation
    - Property 13: SHAP Values Completeness
    - Property 14: SHAP Feature Ranking
    """
    
    def __init__(self, model, background_data: Optional[np.ndarray] = None):
        """
        Initialize SHAP Analyzer.
        
        Args:
            model: Trained XGBoost/LightGBM model
            background_data: Background dataset for SHAP (optional)
        """
        self.model = model
        
        # Initialize TreeExplainer
        if background_data is not None:
            self.explainer = shap.TreeExplainer(model, background_data)
        else:
            self.explainer = shap.TreeExplainer(model)
        
        # Feature names (from UCI Heart Disease dataset)
        self.feature_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal',
            'age_group', 'chol_hdl_ratio', 'bp_category'
        ]
        
        # Human-readable feature names
        self.feature_labels = {
            'age': 'Age',
            'sex': 'Sex',
            'cp': 'Chest Pain Type',
            'trestbps': 'Resting Blood Pressure',
            'chol': 'Cholesterol',
            'fbs': 'Fasting Blood Sugar',
            'restecg': 'Resting ECG',
            'thalach': 'Max Heart Rate',
            'exang': 'Exercise Angina',
            'oldpeak': 'ST Depression',
            'slope': 'ST Slope',
            'ca': 'Major Vessels',
            'thal': 'Thalassemia',
            'age_group': 'Age Group',
            'chol_hdl_ratio': 'Cholesterol/HDL Ratio',
            'bp_category': 'BP Category'
        }
    
    def compute_shap_values(self, input_data: np.ndarray) -> SHAPResult:
        """
        Compute SHAP values for input data.
        
        Args:
            input_data: Feature array (1D or 2D)
        
        Returns:
            SHAPResult with SHAP values and metadata
        
        Implements:
            - Property 13: SHAP Values Completeness (N features → N SHAP values)
        """
        # Ensure 2D array
        if input_data.ndim == 1:
            input_data = input_data.reshape(1, -1)
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(input_data)
        
        # For binary classification, shap_values might be a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class
        
        # Get base value
        base_value = self.explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1]  # Positive class
        
        # Get top features
        top_features = self.get_top_features(shap_values[0], top_k=10)
        
        return SHAPResult(
            shap_values=shap_values[0],
            feature_names=self.feature_names,
            feature_values=input_data[0],
            base_value=float(base_value),
            top_features=top_features
        )
    
    def get_top_features(self, shap_values: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Get top K features by absolute SHAP value.
        
        Args:
            shap_values: SHAP values array
            top_k: Number of top features to return
        
        Returns:
            List of (feature_name, shap_value) tuples sorted by importance
        
        Implements:
            - Requirement 6.2: Top risk factors identification
            - Property 14: SHAP Feature Ranking (sorted by absolute value)
        """
        # Get absolute SHAP values
        abs_shap = np.abs(shap_values)
        
        # Get top K indices
        top_indices = np.argsort(abs_shap)[::-1][:top_k]
        
        # Create list of (feature_name, shap_value) tuples
        top_features = [
            (self.feature_names[idx], float(shap_values[idx]))
            for idx in top_indices
        ]
        
        return top_features
    
    def visualize_waterfall(self, 
                           shap_result: SHAPResult,
                           output_path: str,
                           max_display: int = 10) -> str:
        """
        Create waterfall plot showing feature contributions.
        
        Args:
            shap_result: SHAP analysis result
            output_path: Path to save visualization
            max_display: Maximum features to display
        
        Returns:
            Path to saved visualization
        
        Implements:
            - Requirement 6.3: SHAP visualization
        """
        plt.figure(figsize=(10, 8))
        
        # Create SHAP Explanation object
        explanation = shap.Explanation(
            values=shap_result.shap_values,
            base_values=shap_result.base_value,
            data=shap_result.feature_values,
            feature_names=shap_result.feature_names
        )
        
        # Create waterfall plot
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def visualize_bar(self,
                     shap_result: SHAPResult,
                     output_path: str,
                     top_k: int = 10) -> str:
        """
        Create bar plot of top features.
        
        Args:
            shap_result: SHAP analysis result
            output_path: Path to save visualization
            top_k: Number of top features to show
        
        Returns:
            Path to saved visualization
        """
        # Get top features
        top_features = shap_result.top_features[:top_k]
        
        # Prepare data
        feature_names = [self.feature_labels.get(name, name) for name, _ in top_features]
        shap_values = [value for _, value in top_features]
        
        # Create colors (red for positive, blue for negative)
        colors = ['#ff6b6b' if v > 0 else '#4ecdc4' for v in shap_values]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        y_pos = np.arange(len(feature_names))
        ax.barh(y_pos, shap_values, color=colors, alpha=0.8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names)
        ax.set_xlabel('SHAP Value (Impact on Risk)', fontsize=12)
        ax.set_title('Top Risk Factors', fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#ff6b6b', alpha=0.8, label='Increases Risk'),
            Patch(facecolor='#4ecdc4', alpha=0.8, label='Decreases Risk')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def get_feature_contributions(self, shap_result: SHAPResult) -> Dict[str, float]:
        """
        Get feature contributions as dictionary.
        
        Args:
            shap_result: SHAP analysis result
        
        Returns:
            Dictionary mapping feature names to SHAP values
        
        Implements:
            - Requirement 6.4: Feature contribution aggregation
        """
        return {
            name: float(value)
            for name, value in zip(shap_result.feature_names, shap_result.shap_values)
        }
    
    def explain_prediction(self, shap_result: SHAPResult, top_k: int = 5) -> str:
        """
        Generate human-readable explanation of prediction.
        
        Args:
            shap_result: SHAP analysis result
            top_k: Number of top features to explain
        
        Returns:
            Text explanation
        """
        top_features = shap_result.top_features[:top_k]
        
        explanation = "Top risk factors:\n\n"
        
        for i, (feature, shap_value) in enumerate(top_features, 1):
            feature_label = self.feature_labels.get(feature, feature)
            feature_value = shap_result.feature_values[shap_result.feature_names.index(feature)]
            
            if shap_value > 0:
                direction = "increases"
                impact = "higher"
            else:
                direction = "decreases"
                impact = "lower"
            
            explanation += f"{i}. {feature_label} = {feature_value:.2f}\n"
            explanation += f"   This {direction} risk by {abs(shap_value):.3f} ({impact} than average)\n\n"
        
        return explanation

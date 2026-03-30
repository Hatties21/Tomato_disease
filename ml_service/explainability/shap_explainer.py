"""
SHAP Explainability for Tabular Models
Provides feature importance and explanations for tree-based models
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
import warnings

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger
from exceptions import MLServiceException

# Suppress SHAP warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


@dataclass
class SHAPExplainerConfig:
    """Configuration for SHAP explainer"""
    top_k_features: int = 5  # Number of top features to return
    check_additivity: bool = False  # Check SHAP value additivity (slow)
    approximate: bool = True  # Use approximate SHAP values for speed


class SHAPExplainer:
    """
    SHAP explainer for tree-based models (Random Forest, XGBoost, etc.)
    Provides feature importance and local explanations
    """
    
    def __init__(self, config: Optional[SHAPExplainerConfig] = None):
        """
        Initialize SHAP explainer
        
        Args:
            config: Configuration (uses defaults if None)
        """
        self.config = config or SHAPExplainerConfig()
        self.explainer = None
        self.feature_names = None
        
        logger.info("Initialized SHAP Explainer")
    
    def initialize_explainer(
        self,
        model: Any,
        feature_names: List[str],
        background_data: Optional[np.ndarray] = None
    ):
        """
        Initialize SHAP TreeExplainer for a model
        
        Args:
            model: Trained tree-based model (RandomForest, XGBoost, etc.)
            feature_names: List of feature names
            background_data: Optional background dataset for KernelExplainer
        """
        try:
            import shap
            
            logger.info(f"Initializing SHAP explainer for model with {len(feature_names)} features...")
            
            self.feature_names = feature_names
            
            # Try TreeExplainer first (faster for tree models)
            try:
                self.explainer = shap.TreeExplainer(
                    model,
                    model_output='raw'  # Use 'raw' for tree_path_dependent
                )
                logger.info("Using TreeExplainer (fast)")
            except Exception as e:
                logger.warning(f"TreeExplainer failed: {str(e)}, trying KernelExplainer...")
                
                # Fallback to KernelExplainer (slower but works for any model)
                if background_data is None:
                    raise ValueError("KernelExplainer requires background_data")
                
                self.explainer = shap.KernelExplainer(
                    model.predict_proba,
                    background_data
                )
                logger.info("Using KernelExplainer (slower)")
            
            logger.info("SHAP explainer initialized successfully")
        
        except ImportError:
            logger.error("SHAP library not installed. Install with: pip install shap")
            raise MLServiceException("SHAP library not available", sys)
        except Exception as e:
            logger.error(f"Failed to initialize SHAP explainer: {str(e)}")
            raise MLServiceException(e, sys)
    
    def explain_prediction(
        self,
        input_data: np.ndarray,
        base_value: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single prediction
        
        Args:
            input_data: Input features (1D array or 2D array with 1 row)
            base_value: Optional base value (expected value)
            
        Returns:
            Dictionary with SHAP values and feature importance
        """
        try:
            if self.explainer is None:
                raise ValueError("Explainer not initialized. Call initialize_explainer() first.")
            
            logger.info("Generating SHAP explanation...")
            
            # Ensure input is 2D
            if input_data.ndim == 1:
                input_data = input_data.reshape(1, -1)
            
            # Calculate SHAP values
            shap_values = self.explainer.shap_values(
                input_data,
                check_additivity=self.config.check_additivity
            )
            
            # Handle different SHAP value formats
            if isinstance(shap_values, list):
                # Multi-class: take positive class (index 1)
                shap_values = shap_values[1]
            
            # Get SHAP values for the single prediction
            if shap_values.ndim > 1:
                if shap_values.shape[0] == 1:
                    # Single prediction: (1, n_features) -> (n_features,)
                    shap_values = shap_values[0]
                else:
                    # Multiple outputs per feature: take mean or first
                    if shap_values.shape[1] == len(self.feature_names):
                        # (n_samples, n_features) - take first sample
                        shap_values = shap_values[0]
                    else:
                        # (n_features, n_outputs) - take mean across outputs
                        shap_values = shap_values.mean(axis=1)
            
            # Get base value (expected value)
            if base_value is None:
                try:
                    base_value = self.explainer.expected_value
                    if isinstance(base_value, (list, np.ndarray)):
                        base_value = base_value[1]  # Positive class
                except:
                    base_value = 0.5  # Default for binary classification
            
            # Create feature importance dictionary
            feature_importance = {}
            for i, (feature_name, shap_value) in enumerate(zip(self.feature_names, shap_values)):
                # Ensure shap_value is scalar
                if isinstance(shap_value, np.ndarray):
                    shap_value = shap_value.item() if shap_value.size == 1 else float(shap_value.mean())
                
                feature_importance[feature_name] = {
                    'shap_value': float(shap_value),
                    'feature_value': float(input_data[0, i]),
                    'abs_shap_value': abs(float(shap_value))
                }
            
            # Sort by absolute SHAP value
            sorted_features = sorted(
                feature_importance.items(),
                key=lambda x: x[1]['abs_shap_value'],
                reverse=True
            )
            
            # Get top K features
            top_features = dict(sorted_features[:self.config.top_k_features])
            
            # Calculate prediction from SHAP values
            prediction = base_value + sum(shap_values)
            if isinstance(prediction, np.ndarray):
                prediction = prediction.item() if prediction.size == 1 else float(prediction.mean())
            
            result = {
                'base_value': float(base_value),
                'prediction': float(prediction),
                'all_features': feature_importance,
                'top_features': top_features,
                'top_feature_names': [f[0] for f in sorted_features[:self.config.top_k_features]],
                'interpretation': self._generate_interpretation(top_features, base_value)
            }
            
            logger.info(f"Generated SHAP explanation with {len(top_features)} top features")
            return result
        
        except Exception as e:
            logger.error(f"SHAP explanation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def _generate_interpretation(
        self,
        top_features: Dict[str, Dict[str, float]],
        base_value: float
    ) -> str:
        """
        Generate human-readable interpretation of SHAP values
        
        Args:
            top_features: Dictionary of top features with SHAP values
            base_value: Base value (expected value)
            
        Returns:
            Human-readable interpretation string
        """
        interpretation_parts = []
        
        interpretation_parts.append(f"Base risk: {base_value*100:.1f}%")
        
        for feature_name, feature_data in top_features.items():
            shap_value = feature_data['shap_value']
            feature_value = feature_data['feature_value']
            
            direction = "increases" if shap_value > 0 else "decreases"
            impact = abs(shap_value) * 100
            
            interpretation_parts.append(
                f"{feature_name}={feature_value:.2f} {direction} risk by {impact:.1f}%"
            )
        
        return " | ".join(interpretation_parts)
    
    def explain_multiple_predictions(
        self,
        input_data: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Generate SHAP explanations for multiple predictions
        
        Args:
            input_data: Input features (2D array)
            
        Returns:
            List of explanation dictionaries
        """
        logger.info(f"Generating SHAP explanations for {len(input_data)} predictions...")
        
        explanations = []
        for i, row in enumerate(input_data):
            try:
                explanation = self.explain_prediction(row)
                explanations.append(explanation)
            except Exception as e:
                logger.warning(f"Failed to explain prediction {i}: {str(e)}")
                explanations.append({'error': str(e)})
        
        logger.info(f"Generated {len(explanations)} explanations")
        return explanations
    
    def get_global_feature_importance(
        self,
        input_data: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate global feature importance across multiple samples
        
        Args:
            input_data: Input features (2D array)
            
        Returns:
            Dictionary with mean absolute SHAP values per feature
        """
        try:
            logger.info(f"Calculating global feature importance for {len(input_data)} samples...")
            
            # Calculate SHAP values for all samples
            shap_values = self.explainer.shap_values(input_data)
            
            # Handle different formats
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Positive class
            
            # Calculate mean absolute SHAP value per feature
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            # Create feature importance dictionary
            feature_importance = {}
            for feature_name, importance in zip(self.feature_names, mean_abs_shap):
                # Ensure importance is scalar
                if isinstance(importance, np.ndarray):
                    importance = importance.item() if importance.size == 1 else float(importance.mean())
                feature_importance[feature_name] = float(importance)
            
            # Sort by importance
            sorted_importance = dict(
                sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            )
            
            logger.info(f"Top 3 important features: {list(sorted_importance.keys())[:3]}")
            return sorted_importance
        
        except Exception as e:
            logger.error(f"Global feature importance calculation failed: {str(e)}")
            raise MLServiceException(e, sys)


def main():
    """Test SHAP explainer"""
    print("\n" + "=" * 80)
    print("SHAP EXPLAINER - TEST")
    print("=" * 80)
    
    try:
        import shap
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.datasets import make_classification
        
        # Create synthetic dataset
        X, y = make_classification(
            n_samples=100,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            random_state=42
        )
        
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Train a simple Random Forest
        print("\nTraining Random Forest model...")
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        print("✅ Model trained")
        
        # Initialize SHAP explainer
        print("\nInitializing SHAP explainer...")
        explainer = SHAPExplainer()
        explainer.initialize_explainer(model, feature_names)
        print("✅ SHAP explainer initialized")
        
        # Explain a single prediction
        print("\nExplaining single prediction...")
        test_sample = X[0]
        explanation = explainer.explain_prediction(test_sample)
        
        print("\n" + "=" * 80)
        print("EXPLANATION RESULTS")
        print("=" * 80)
        print(f"Base value: {explanation['base_value']:.3f}")
        print(f"Prediction: {explanation['prediction']:.3f}")
        print(f"\nTop {len(explanation['top_features'])} features:")
        for feature_name, feature_data in explanation['top_features'].items():
            print(f"  {feature_name}: SHAP={feature_data['shap_value']:.3f}, Value={feature_data['feature_value']:.2f}")
        
        print(f"\nInterpretation:")
        print(f"  {explanation['interpretation']}")
        
        # Global feature importance
        print("\n" + "=" * 80)
        print("GLOBAL FEATURE IMPORTANCE")
        print("=" * 80)
        global_importance = explainer.get_global_feature_importance(X[:20])
        for i, (feature, importance) in enumerate(list(global_importance.items())[:5], 1):
            print(f"{i}. {feature}: {importance:.3f}")
        
        print("\n" + "=" * 80)
        print("✅ Test completed successfully!")
        print("=" * 80)
        
    except ImportError as e:
        print(f"\n❌ Error: {str(e)}")
        print("Install SHAP with: pip install shap")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

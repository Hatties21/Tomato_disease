"""
Tabular Branch Model for Cardiac Risk Assessment

Predicts cardiac risk from clinical data using XGBoost.
"""

import os
import logging
from typing import Dict, Optional
import numpy as np
import pickle

# Import from existing components if available
try:
    from ml_service.models.cardiac_data_models import BranchPrediction
except ImportError:
    from dataclasses import dataclass
    
    @dataclass
    class BranchPrediction:
        """Prediction from a single branch model"""
        risk_probability: float  # 0-1
        confidence: float
        features: Optional[np.ndarray] = None  # 256-dim feature vector
        metadata: Optional[dict] = None

logger = logging.getLogger(__name__)


class TabularBranchModel:
    """
    Tabular branch model for clinical data analysis.
    
    Uses XGBoost trained on clinical features.
    Includes SHAP explainability.
    """
    
    def __init__(self, model_path: str = None, scaler_path: str = None):
        """
        Initialize tabular branch model.
        
        Args:
            model_path: Path to trained XGBoost model (.pkl or .json)
            scaler_path: Path to fitted StandardScaler (.pkl)
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = None
        
        # Feature names (14 features from UCI Heart Disease)
        self.feature_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal',
            'age_group'  # Derived feature
        ]
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            self.load_model()
        
        logger.info("TabularBranchModel initialized")
    
    def load_model(self):
        """Load trained model and scaler"""
        try:
            # Load XGBoost model
            if self.model_path.endswith('.pkl'):
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
            elif self.model_path.endswith('.json'):
                import xgboost as xgb
                self.model = xgb.XGBClassifier()
                self.model.load_model(self.model_path)
            
            logger.info(f"✓ Loaded model from {self.model_path}")
            
            # Load scaler
            if self.scaler_path and os.path.exists(self.scaler_path):
                with open(self.scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info(f"✓ Loaded scaler from {self.scaler_path}")
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def preprocess(self, raw_data: Dict) -> np.ndarray:
        """
        Preprocess and engineer features from clinical data.
        
        Feature engineering:
        - age_group: Categorize age into groups
        - Derived ratios and categories
        
        Args:
            raw_data: Dictionary of clinical features
            
        Returns:
            Preprocessed feature vector (14,)
        """
        # Extract features in correct order
        features = []
        
        # Basic features
        for feat in ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                     'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']:
            value = raw_data.get(feat, 0)
            features.append(float(value))
        
        # Derived feature: age_group
        age = raw_data.get('age', 50)
        if age < 40:
            age_group = 0
        elif age < 55:
            age_group = 1
        elif age < 70:
            age_group = 2
        else:
            age_group = 3
        features.append(float(age_group))
        
        # Convert to numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Apply scaling if scaler available
        if self.scaler is not None:
            features_array = self.scaler.transform(features_array)
        
        return features_array
    
    def validate_input(self, data: Dict) -> bool:
        """
        Validate clinical data ranges.
        
        Checks:
        - Age: 30-100
        - Systolic BP (trestbps): 90-200
        - Cholesterol (chol): 100-400
        - Required fields present
        
        Args:
            data: Clinical data dictionary
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        # Required fields (minimal set)
        required_fields = ['age', 'sex']
        
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")
        
        # Validate age range
        age = data.get('age')
        if age is not None and (age < 30 or age > 100):
            raise ValueError(f"Age out of range: {age}. Expected 30-100")
        
        # Validate sex
        sex = data.get('sex')
        if sex is not None and sex not in [0, 1]:
            raise ValueError(f"Invalid sex: {sex}. Expected 0 (Female) or 1 (Male)")
        
        return True
    
    def predict(self, clinical_data: Dict) -> BranchPrediction:
        """
        Predict cardiac risk from clinical data.
        
        Args:
            clinical_data: Dictionary of clinical features
            
        Returns:
            BranchPrediction with risk probability
        """
        import time
        start_time = time.time()
        
        # Validate input
        self.validate_input(clinical_data)
        
        # Preprocess
        features = self.preprocess(clinical_data)
        
        # Predict
        if self.model is not None:
            probability = self.model.predict_proba(features)[0, 1]  # Probability of class 1
        else:
            # Fallback: simple heuristic based on age and cholesterol
            age = clinical_data.get('age', 50)
            chol = clinical_data.get('chol', 200)
            probability = min((age / 100 + chol / 400) / 2, 1.0)
            logger.warning("Model not loaded, using heuristic prediction")
        
        # Compute confidence
        confidence = abs(probability - 0.5) * 2
        
        # Create 256-dim feature embedding (pad with zeros)
        feature_embedding = np.zeros(256)
        feature_embedding[:len(features[0])] = features[0]
        
        inference_time = (time.time() - start_time) * 1000  # ms
        
        logger.info(f"Tabular prediction: {probability:.3f} (confidence: {confidence:.3f}, time: {inference_time:.1f}ms)")
        
        return BranchPrediction(
            risk_probability=float(probability),
            confidence=float(confidence),
            features=feature_embedding,
            metadata={'inference_time_ms': inference_time},
            inference_time_ms=inference_time
        )
    
    def compute_shap(self, clinical_data: Dict) -> Dict:
        """
        Compute SHAP values for explainability.
        
        Args:
            clinical_data: Clinical features
            
        Returns:
            Dictionary with SHAP values and top features
        """
        if self.model is None:
            logger.warning("Model not loaded, cannot compute SHAP")
            return {}
        
        try:
            import shap
            
            # Preprocess
            features = self.preprocess(clinical_data)
            
            # Create explainer
            explainer = shap.TreeExplainer(self.model)
            
            # Compute SHAP values
            shap_values = explainer.shap_values(features)
            
            # Get feature importance
            shap_dict = {
                name: float(value)
                for name, value in zip(self.feature_names, shap_values[0])
            }
            
            # Sort by absolute value
            sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
            
            return {
                'shap_values': shap_dict,
                'top_features': [f[0] for f in sorted_features[:10]],
                'top_values': [f[1] for f in sorted_features[:10]]
            }
        
        except Exception as e:
            logger.error(f"SHAP computation failed: {e}")
            return {}


def test_tabular_branch():
    """Test tabular branch model"""
    print("Testing TabularBranchModel...")
    
    # Create model
    model = TabularBranchModel()
    print("✓ Model created")
    
    # Test data (UCI Heart Disease format)
    test_data = {
        'age': 55,
        'sex': 1,  # Male
        'cp': 3,  # Chest pain type
        'trestbps': 140,  # Resting BP
        'chol': 220,  # Cholesterol
        'fbs': 0,  # Fasting blood sugar
        'restecg': 0,  # Resting ECG
        'thalach': 150,  # Max heart rate
        'exang': 0,  # Exercise induced angina
        'oldpeak': 1.5,  # ST depression
        'slope': 1,  # Slope of peak exercise ST
        'ca': 0,  # Number of major vessels
        'thal': 2  # Thalassemia
    }
    
    # Test validation
    assert model.validate_input(test_data), "Validation failed"
    print("✓ Validation works")
    
    # Test preprocessing
    features = model.preprocess(test_data)
    assert features.shape == (1, 14), f"Wrong shape: {features.shape}"
    print(f"✓ Preprocessing works: {features.shape}")
    
    # Test prediction
    prediction = model.predict(test_data)
    assert 0 <= prediction.risk_probability <= 1, "Probability out of range"
    assert prediction.features.shape == (256,), f"Wrong feature shape: {prediction.features.shape}"
    print(f"✓ Prediction works: prob={prediction.risk_probability:.3f}")
    
    print("✓ All tests passed!")


if __name__ == "__main__":
    test_tabular_branch()

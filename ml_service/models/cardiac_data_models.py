"""
Data Models for Cardiac Risk Assessment

Defines input and output dataclasses with validation.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
import numpy as np
from datetime import datetime


# ========================================
# Input Models
# ========================================

@dataclass
class XrayInput:
    """Input data for X-ray branch"""
    image: np.ndarray  # (H, W) or (H, W, C)
    patient_id: Optional[str] = None
    view_position: Optional[str] = None  # PA, AP, Lateral
    image_quality: Optional[str] = None  # Good, Fair, Poor
    
    def validate(self) -> bool:
        """Validate X-ray input"""
        if self.image is None:
            raise ValueError("X-ray image cannot be None")
        
        if len(self.image.shape) not in [2, 3]:
            raise ValueError(f"Invalid image shape: {self.image.shape}. Expected (H, W) or (H, W, C)")
        
        if len(self.image.shape) == 3 and self.image.shape[2] not in [1, 3]:
            raise ValueError(f"Invalid number of channels: {self.image.shape[2]}. Expected 1 or 3")
        
        # Check minimum size
        if self.image.shape[0] < 224 or self.image.shape[1] < 224:
            raise ValueError(f"Image too small: {self.image.shape}. Minimum size: 224x224")
        
        return True


@dataclass
class TabularInput:
    """Input data for tabular branch"""
    # Demographics
    age: int
    sex: int  # 0: Female, 1: Male
    
    # Vital Signs
    systolic_bp: float
    diastolic_bp: float
    heart_rate: Optional[float] = None
    
    # Cholesterol
    total_cholesterol: float
    hdl_cholesterol: float
    ldl_cholesterol: Optional[float] = None
    triglycerides: Optional[float] = None
    
    # Blood Sugar
    glucose: Optional[float] = None
    hba1c: Optional[float] = None
    
    # Body Measurements
    weight: Optional[float] = None
    height: Optional[float] = None
    bmi: Optional[float] = None
    
    # Risk Factors
    smoking: Optional[int] = 0  # 0: No, 1: Yes
    diabetes: Optional[int] = 0
    hypertension: Optional[int] = 0
    family_history: Optional[int] = 0
    
    # Patient ID
    patient_id: Optional[str] = None
    
    def validate(self) -> bool:
        """Validate tabular input ranges"""
        # Age validation
        if not (30 <= self.age <= 100):
            raise ValueError(f"Age out of range: {self.age}. Expected 30-100")
        
        # Sex validation
        if self.sex not in [0, 1]:
            raise ValueError(f"Invalid sex: {self.sex}. Expected 0 (Female) or 1 (Male)")
        
        # Blood pressure validation
        if not (90 <= self.systolic_bp <= 200):
            raise ValueError(f"Systolic BP out of range: {self.systolic_bp}. Expected 90-200")
        
        if not (60 <= self.diastolic_bp <= 120):
            raise ValueError(f"Diastolic BP out of range: {self.diastolic_bp}. Expected 60-120")
        
        # Cholesterol validation
        if not (100 <= self.total_cholesterol <= 400):
            raise ValueError(f"Total cholesterol out of range: {self.total_cholesterol}. Expected 100-400")
        
        if not (20 <= self.hdl_cholesterol <= 100):
            raise ValueError(f"HDL cholesterol out of range: {self.hdl_cholesterol}. Expected 20-100")
        
        return True
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for model input"""
        return {
            'age': self.age,
            'sex': self.sex,
            'systolic_bp': self.systolic_bp,
            'diastolic_bp': self.diastolic_bp,
            'heart_rate': self.heart_rate,
            'total_cholesterol': self.total_cholesterol,
            'hdl_cholesterol': self.hdl_cholesterol,
            'ldl_cholesterol': self.ldl_cholesterol,
            'triglycerides': self.triglycerides,
            'glucose': self.glucose,
            'hba1c': self.hba1c,
            'weight': self.weight,
            'height': self.height,
            'bmi': self.bmi,
            'smoking': self.smoking,
            'diabetes': self.diabetes,
            'hypertension': self.hypertension,
            'family_history': self.family_history
        }


@dataclass
class ECGInput:
    """Input data for ECG branch"""
    signal: np.ndarray  # (5000, 12) - 10 seconds, 12 leads
    sampling_rate: int = 500  # Hz
    patient_id: Optional[str] = None
    signal_quality: Optional[str] = None  # Good, Fair, Poor
    
    def validate(self) -> bool:
        """Validate ECG input"""
        if self.signal is None:
            raise ValueError("ECG signal cannot be None")
        
        expected_shape = (5000, 12)
        if self.signal.shape != expected_shape:
            raise ValueError(
                f"Invalid ECG shape: {self.signal.shape}. Expected {expected_shape}"
            )
        
        # Check for NaN or Inf
        if np.any(np.isnan(self.signal)) or np.any(np.isinf(self.signal)):
            raise ValueError("ECG signal contains NaN or Inf values")
        
        return True


# ========================================
# Output Models
# ========================================

@dataclass
class BranchPrediction:
    """Prediction from a single branch model"""
    risk_probability: float  # 0-1
    confidence: float  # 0-1
    features: Optional[np.ndarray] = None  # 256-dim feature vector
    metadata: Optional[Dict] = None
    inference_time_ms: Optional[float] = None
    
    def validate(self) -> bool:
        """Validate prediction values"""
        if not (0.0 <= self.risk_probability <= 1.0):
            raise ValueError(f"Risk probability out of range: {self.risk_probability}")
        
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence out of range: {self.confidence}")
        
        if self.features is not None and self.features.shape != (256,):
            raise ValueError(f"Invalid feature shape: {self.features.shape}. Expected (256,)")
        
        return True


@dataclass
class FusionResult:
    """Result from fusion module"""
    risk_score: float  # 0-100
    risk_category: str  # Low, Medium, High, Critical
    fusion_method: str  # 'ensemble' or 'late_fusion'
    weights_used: Optional[Dict[str, float]] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    
    def validate(self) -> bool:
        """Validate fusion result"""
        if not (0.0 <= self.risk_score <= 100.0):
            raise ValueError(f"Risk score out of range: {self.risk_score}")
        
        valid_categories = ['Low', 'Medium', 'High', 'Critical']
        if self.risk_category not in valid_categories:
            raise ValueError(f"Invalid risk category: {self.risk_category}")
        
        valid_methods = ['ensemble', 'late_fusion']
        if self.fusion_method not in valid_methods:
            raise ValueError(f"Invalid fusion method: {self.fusion_method}")
        
        return True


@dataclass
class ExplanationResult:
    """Explainability results from all modalities"""
    # SHAP (Tabular)
    shap_values: Optional[Dict[str, float]] = None
    top_risk_factors: Optional[List[str]] = None
    shap_visualization_path: Optional[str] = None
    
    # Grad-CAM (X-ray)
    gradcam_heatmap_path: Optional[str] = None
    cardiac_region_bbox: Optional[Tuple[int, int, int, int]] = None
    
    # Attention (ECG)
    attention_weights: Optional[np.ndarray] = None  # (5000, 12)
    lead_importance: Optional[Dict[str, float]] = None
    important_segments: Optional[List[Tuple[int, int]]] = None
    attention_visualization_path: Optional[str] = None
    
    # Aggregated
    top_contributors: Optional[List[Dict]] = None


@dataclass
class CardiacRiskResult:
    """Complete cardiac risk assessment result"""
    # Assessment ID
    assessment_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Risk Assessment
    risk_score: float  # 0-100
    risk_category: str  # Low, Medium, High, Critical
    confidence_interval: Optional[Tuple[float, float]] = None
    
    # Branch Predictions
    branch_predictions: Dict[str, BranchPrediction] = field(default_factory=dict)
    
    # Fusion
    fusion_method: str = 'ensemble'
    fusion_weights: Optional[Dict[str, float]] = None
    modalities_used: List[str] = field(default_factory=list)
    
    # Explainability
    explanations: Optional[ExplanationResult] = None
    
    # Performance
    inference_time_ms: Optional[float] = None
    preprocessing_time_ms: Optional[float] = None
    postprocessing_time_ms: Optional[float] = None
    
    # Patient Info
    patient_id: Optional[str] = None
    
    def validate(self) -> bool:
        """Validate complete result"""
        if not (0.0 <= self.risk_score <= 100.0):
            raise ValueError(f"Risk score out of range: {self.risk_score}")
        
        valid_categories = ['Low', 'Medium', 'High', 'Critical']
        if self.risk_category not in valid_categories:
            raise ValueError(f"Invalid risk category: {self.risk_category}")
        
        if len(self.modalities_used) == 0:
            raise ValueError("At least one modality must be used")
        
        valid_modalities = ['xray', 'tabular', 'ecg']
        for modality in self.modalities_used:
            if modality not in valid_modalities:
                raise ValueError(f"Invalid modality: {modality}")
        
        return True
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'assessment_id': self.assessment_id,
            'timestamp': self.timestamp.isoformat(),
            'risk_score': float(self.risk_score),
            'risk_category': self.risk_category,
            'confidence_interval': self.confidence_interval,
            'fusion_method': self.fusion_method,
            'fusion_weights': self.fusion_weights,
            'modalities_used': self.modalities_used,
            'branch_predictions': {
                k: {
                    'risk_probability': float(v.risk_probability),
                    'confidence': float(v.confidence),
                    'inference_time_ms': v.inference_time_ms
                }
                for k, v in self.branch_predictions.items()
            },
            'performance': {
                'inference_time_ms': self.inference_time_ms,
                'preprocessing_time_ms': self.preprocessing_time_ms,
                'postprocessing_time_ms': self.postprocessing_time_ms
            },
            'patient_id': self.patient_id
        }


# ========================================
# Helper Functions
# ========================================

def categorize_risk(risk_score: float) -> str:
    """
    Map risk score to category.
    
    Args:
        risk_score: Risk score 0-100
        
    Returns:
        Risk category: Low, Medium, High, or Critical
    """
    if risk_score < 25:
        return 'Low'
    elif risk_score < 50:
        return 'Medium'
    elif risk_score < 75:
        return 'High'
    else:
        return 'Critical'


def generate_assessment_id() -> str:
    """Generate unique assessment ID"""
    from uuid import uuid4
    return f"cardiac_{uuid4().hex[:12]}"


if __name__ == "__main__":
    # Test data models
    print("Testing data models...")
    
    # Test TabularInput
    tabular = TabularInput(
        age=55,
        sex=1,
        systolic_bp=140,
        diastolic_bp=90,
        total_cholesterol=220,
        hdl_cholesterol=45
    )
    assert tabular.validate()
    print("✓ TabularInput validated")
    
    # Test risk categorization
    assert categorize_risk(10) == 'Low'
    assert categorize_risk(35) == 'Medium'
    assert categorize_risk(60) == 'High'
    assert categorize_risk(85) == 'Critical'
    print("✓ Risk categorization working")
    
    print("✓ All data models working correctly")

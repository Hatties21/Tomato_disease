"""
Cardiac Risk Assessment Pipeline

Main orchestrator that coordinates all branch models and fusion to produce
final cardiac risk assessment.
"""

import os
import yaml
import torch
import numpy as np
import pickle
import xgboost as xgb
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion import EnsembleFusion, BranchPrediction, FusionResult
from fusion.late_fusion import LateFusion


@dataclass
class XrayInput:
    """Input for X-ray branch"""
    image: np.ndarray  # RGB image array
    image_path: Optional[str] = None


@dataclass
class TabularInput:
    """Input for Tabular branch"""
    age: int
    sex: int  # 0=female, 1=male
    cp: int  # Chest pain type (0-3)
    trestbps: int  # Resting blood pressure
    chol: int  # Cholesterol
    fbs: int  # Fasting blood sugar > 120 mg/dl (0/1)
    restecg: int  # Resting ECG results (0-2)
    thalach: int  # Max heart rate achieved
    exang: int  # Exercise induced angina (0/1)
    oldpeak: float  # ST depression
    slope: int  # Slope of peak exercise ST segment (0-2)
    ca: int  # Number of major vessels (0-3)
    thal: int  # Thalassemia (0-3)


@dataclass
class ECGInput:
    """Input for ECG branch"""
    signal: np.ndarray  # Shape: (12, 5000) - 12 leads, 5000 samples


@dataclass
class CardiacRiskResult:
    """Final cardiac risk assessment result"""
    risk_score: float  # 0-100
    risk_category: str  # Low/Medium/High/Critical
    confidence_interval: tuple  # (lower, upper)
    modalities_used: List[str]
    branch_scores: Dict[str, float]
    fusion_method: str  # 'ensemble' or 'late_fusion'


class CardiacRiskPipeline:
    """
    Main pipeline for cardiac risk assessment.
    
    Coordinates:
    - Loading of branch models
    - Parallel inference across modalities
    - Fusion of predictions
    - Error handling and graceful degradation
    
    Implements:
    - Requirement 12.1: Pipeline orchestration
    - Requirement 15.1-15.4: Multi-modal support
    - Requirement 17.1: Configuration loading
    - Requirement 18.3: Error handling
    """
    
    def __init__(self, config_path: str = "ml_service/config/cardiac_risk_config.yaml", 
                 fusion_mode: str = 'ensemble'):
        """
        Initialize pipeline with configuration.
        
        Args:
            config_path: Path to YAML configuration file
            fusion_mode: 'ensemble' or 'late_fusion' (default: 'ensemble')
        
        Implements:
            - Task 10.1.1: Support fusion mode switching
            - Requirement 3.4: Late fusion integration
        """
        self.config = self._load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize models (lazy loading)
        self.xray_model = None
        self.tabular_model = None
        self.ecg_model = None
        
        # Initialize fusion based on mode
        self.fusion_mode = fusion_mode
        fusion_config = self.config.get('fusion', {})
        
        if fusion_mode == 'late_fusion':
            # Load Late Fusion MLP
            fusion_mlp_path = fusion_config.get('fusion_mlp_path')
            if not fusion_mlp_path or not os.path.exists(fusion_mlp_path):
                print(f"⚠ Late fusion model not found: {fusion_mlp_path}")
                print("  Falling back to ensemble fusion")
                self.fusion_mode = 'ensemble'
                self.fusion = EnsembleFusion(
                    weights=fusion_config.get('weights'),
                    fallback_weights=fusion_config.get('fallback_weights')
                )
            else:
                self.fusion = LateFusion(
                    feature_dim=256,
                    device=self.device
                )
                self.fusion.load_model(fusion_mlp_path)
                print(f"✓ Late Fusion MLP loaded from {fusion_mlp_path}")
        else:
            # Default: Ensemble Fusion
            self.fusion = EnsembleFusion(
                weights=fusion_config.get('weights'),
                fallback_weights=fusion_config.get('fallback_weights')
            )
        
        print(f"✓ CardiacRiskPipeline initialized")
        print(f"  Device: {self.device}")
        print(f"  Fusion mode: {self.fusion_mode}")
        print(f"  Config: {config_path}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        # Try multiple possible paths
        possible_paths = [
            config_path,
            os.path.join(os.path.dirname(__file__), '..', 'config', 'cardiac_risk_config.yaml'),
            os.path.join(os.getcwd(), 'ml_service', 'config', 'cardiac_risk_config.yaml'),
            os.path.join(os.getcwd(), 'config', 'cardiac_risk_config.yaml')
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                with open(path, 'r') as f:
                    config = yaml.safe_load(f)
                return config
        
        print(f"⚠ Config file not found in any of these locations:")
        for path in possible_paths:
            print(f"  - {path}")
        print("  Using default configuration")
        return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'models': {
                'xray': {
                    'path': 'models/xray_branch/xray_branch/xray_branch_model.pth',
                    'config': 'models/xray_branch/xray_branch/config.json'
                },
                'tabular': {
                    'path': 'models/tabular_branch/tabular_branch/tabular_branch_model.pkl',
                    'scaler': 'models/tabular_branch/tabular_branch/scaler.pkl',
                    'config': 'models/tabular_branch/tabular_branch/config.json'
                },
                'ecg': {
                    'path': 'models/ecg_branch/ecg_branch/ecg_branch_model.pth',
                    'config': 'models/ecg_branch/ecg_branch/config.json'
                }
            },
            'fusion': {
                'weights': {
                    'xray': 0.4,
                    'tabular': 0.3,
                    'ecg': 0.3
                }
            },
            'preprocessing': {
                'xray': {
                    'img_size': 512,
                    'mean': [0.485, 0.456, 0.406],
                    'std': [0.229, 0.224, 0.225]
                },
                'ecg': {
                    'target_length': 5000,
                    'num_leads': 12
                }
            }
        }
    
    def _load_xray_model(self):
        """Lazy load X-ray model"""
        if self.xray_model is not None:
            return
        
        try:
            from torchvision import models
            import torch.nn as nn
            
            model_path = self.config['models']['xray']['path']
            
            # Handle relative paths - try multiple locations
            if not os.path.isabs(model_path):
                possible_paths = [
                    model_path,
                    os.path.join(os.path.dirname(__file__), '..', '..', model_path),
                    os.path.join(os.getcwd(), model_path)
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Create model architecture (same as training)
            class XrayBranchModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone = models.resnet50(pretrained=False)
                    num_features = self.backbone.fc.in_features
                    self.backbone.fc = nn.Sequential(
                        nn.Linear(num_features, 256),
                        nn.ReLU(),
                        nn.Dropout(0.3),
                        nn.Linear(256, 1)
                    )
                
                def forward(self, x):
                    return self.backbone(x)
            
            self.xray_model = XrayBranchModel()
            self.xray_model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.xray_model.to(self.device)
            self.xray_model.eval()
            
            print("✓ X-ray model loaded")
        except Exception as e:
            print(f"⚠ Failed to load X-ray model: {e}")
            self.xray_model = None
    
    def _load_tabular_model(self):
        """Lazy load Tabular model"""
        if self.tabular_model is not None:
            return
        
        try:
            model_path = self.config['models']['tabular']['path']
            scaler_path = self.config['models']['tabular']['scaler']
            
            # Handle relative paths
            if not os.path.isabs(model_path):
                possible_paths = [
                    model_path,
                    os.path.join(os.path.dirname(__file__), '..', '..', model_path),
                    os.path.join(os.getcwd(), model_path)
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
            
            if not os.path.isabs(scaler_path):
                possible_paths = [
                    scaler_path,
                    os.path.join(os.path.dirname(__file__), '..', '..', scaler_path),
                    os.path.join(os.getcwd(), scaler_path)
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        scaler_path = path
                        break
            
            with open(model_path, 'rb') as f:
                self.tabular_model = pickle.load(f)
            
            with open(scaler_path, 'rb') as f:
                self.tabular_scaler = pickle.load(f)
            
            print("✓ Tabular model loaded")
        except Exception as e:
            print(f"⚠ Failed to load Tabular model: {e}")
            self.tabular_model = None
    
    def _load_ecg_model(self):
        """Lazy load ECG model"""
        if self.ecg_model is not None:
            return
        
        try:
            import torch.nn as nn
            
            model_path = self.config['models']['ecg']['path']
            
            # Handle relative paths
            if not os.path.isabs(model_path):
                possible_paths = [
                    model_path,
                    os.path.join(os.path.dirname(__file__), '..', '..', model_path),
                    os.path.join(os.getcwd(), model_path)
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Create model architecture (same as training)
            class ECGAttention(nn.Module):
                def __init__(self, hidden_size):
                    super().__init__()
                    self.attention = nn.Linear(hidden_size, 1)
                
                def forward(self, lstm_output):
                    attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
                    context = torch.sum(attention_weights * lstm_output, dim=1)
                    return context, attention_weights
            
            class ECGBranchModel(nn.Module):
                def __init__(self, num_leads=12, seq_length=5000):
                    super().__init__()
                    
                    self.conv1 = nn.Conv1d(num_leads, 64, kernel_size=7, padding=3)
                    self.bn1 = nn.BatchNorm1d(64)
                    self.pool1 = nn.MaxPool1d(2)
                    
                    self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
                    self.bn2 = nn.BatchNorm1d(128)
                    self.pool2 = nn.MaxPool1d(2)
                    
                    self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
                    self.bn3 = nn.BatchNorm1d(256)
                    self.pool3 = nn.MaxPool1d(2)
                    
                    self.lstm = nn.LSTM(256, 128, num_layers=2, 
                                       batch_first=True, bidirectional=True, dropout=0.3)
                    
                    self.attention = ECGAttention(256)
                    
                    self.fc = nn.Sequential(
                        nn.Linear(256, 128),
                        nn.ReLU(),
                        nn.Dropout(0.3),
                        nn.Linear(128, 1)
                    )
                
                def forward(self, x):
                    x = torch.relu(self.bn1(self.conv1(x)))
                    x = self.pool1(x)
                    
                    x = torch.relu(self.bn2(self.conv2(x)))
                    x = self.pool2(x)
                    
                    x = torch.relu(self.bn3(self.conv3(x)))
                    x = self.pool3(x)
                    
                    x = x.permute(0, 2, 1)
                    lstm_out, _ = self.lstm(x)
                    context, attention_weights = self.attention(lstm_out)
                    output = self.fc(context)
                    
                    return output.squeeze(), attention_weights
            
            self.ecg_model = ECGBranchModel()
            self.ecg_model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.ecg_model.to(self.device)
            self.ecg_model.eval()
            
            print("✓ ECG model loaded")
        except Exception as e:
            print(f"⚠ Failed to load ECG model: {e}")
            self.ecg_model = None
    
    def predict(self,
                xray_input: Optional[XrayInput] = None,
                tabular_input: Optional[TabularInput] = None,
                ecg_input: Optional[ECGInput] = None,
                parallel: bool = True) -> CardiacRiskResult:
        """
        Predict cardiac risk from available modalities.
        
        Args:
            xray_input: X-ray image input
            tabular_input: Clinical data input
            ecg_input: ECG signal input
            parallel: Whether to run branch inference in parallel
        
        Returns:
            CardiacRiskResult with risk score and metadata
        
        Implements:
            - Requirement 12.1: Multi-modal prediction
            - Requirement 15.1-15.4: Modality support
            - Requirement 18.3: Error handling
            - Property 6: Risk Score Range Constraint
        """
        # Validate at least one modality
        if not any([xray_input, tabular_input, ecg_input]):
            raise ValueError("At least one modality input is required")
        
        # Collect predictions
        predictions = {}
        
        if parallel and sum([xray_input is not None, tabular_input is not None, ecg_input is not None]) > 1:
            # Parallel inference
            predictions = self._predict_parallel(xray_input, tabular_input, ecg_input)
        else:
            # Sequential inference
            if xray_input:
                pred = self._predict_xray(xray_input)
                if pred:
                    predictions['xray'] = pred
            
            if tabular_input:
                pred = self._predict_tabular(tabular_input)
                if pred:
                    predictions['tabular'] = pred
            
            if ecg_input:
                pred = self._predict_ecg(ecg_input)
                if pred:
                    predictions['ecg'] = pred
        
        # Check if we have any predictions
        if not predictions:
            raise RuntimeError("All branch predictions failed")
        
        # Fuse predictions
        fusion_result = self.fusion.fuse(predictions)
        
        # Convert to CardiacRiskResult
        return CardiacRiskResult(
            risk_score=fusion_result.risk_score,
            risk_category=fusion_result.risk_category,
            confidence_interval=fusion_result.confidence_interval,
            modalities_used=fusion_result.modalities_used,
            branch_scores=fusion_result.branch_scores,
            fusion_method=self.fusion_mode  # Use actual fusion mode
        )
    
    def _predict_parallel(self,
                         xray_input: Optional[XrayInput],
                         tabular_input: Optional[TabularInput],
                         ecg_input: Optional[ECGInput]) -> Dict[str, BranchPrediction]:
        """Run branch predictions in parallel"""
        predictions = {}
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {}
            
            if xray_input:
                futures['xray'] = executor.submit(self._predict_xray, xray_input)
            if tabular_input:
                futures['tabular'] = executor.submit(self._predict_tabular, tabular_input)
            if ecg_input:
                futures['ecg'] = executor.submit(self._predict_ecg, ecg_input)
            
            for modality, future in futures.items():
                try:
                    result = future.result(timeout=30)
                    if result:
                        predictions[modality] = result
                except Exception as e:
                    print(f"⚠ {modality} prediction failed: {e}")
        
        return predictions
    
    def switch_fusion_mode(self, mode: str):
        """
        Switch between ensemble and late fusion modes.
        
        Args:
            mode: 'ensemble' or 'late_fusion'
        
        Implements:
            - Task 10.1.1: Fusion mode switching
        """
        if mode not in ['ensemble', 'late_fusion']:
            raise ValueError(f"Invalid fusion mode: {mode}. Must be 'ensemble' or 'late_fusion'")
        
        if mode == self.fusion_mode:
            print(f"Already using {mode} fusion")
            return
        
        fusion_config = self.config.get('fusion', {})
        
        if mode == 'late_fusion':
            fusion_mlp_path = fusion_config.get('fusion_mlp_path')
            if not fusion_mlp_path or not os.path.exists(fusion_mlp_path):
                raise FileNotFoundError(f"Late fusion model not found: {fusion_mlp_path}")
            
            self.fusion = LateFusion(
                feature_dim=256,
                device=self.device
            )
            self.fusion.load_model(fusion_mlp_path)
            print(f"✓ Switched to late fusion mode")
        else:
            self.fusion = EnsembleFusion(
                weights=fusion_config.get('weights'),
                fallback_weights=fusion_config.get('fallback_weights')
            )
            print(f"✓ Switched to ensemble fusion mode")
        
        self.fusion_mode = mode
    
    def _predict_xray(self, xray_input: XrayInput) -> Optional[BranchPrediction]:
        """Predict from X-ray image"""
        try:
            self._load_xray_model()
            
            if self.xray_model is None:
                return None
            
            # Preprocess image
            image = self._preprocess_xray(xray_input.image)
            
            # Inference
            with torch.no_grad():
                image_tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)
                output = self.xray_model(image_tensor)
                risk_score = torch.sigmoid(output).item()
            
            return BranchPrediction(
                risk_score=risk_score,
                confidence=0.85,  # Can be computed from model uncertainty
                modality='xray'
            )
        
        except Exception as e:
            print(f"⚠ X-ray prediction error: {e}")
            return None
    
    def _predict_tabular(self, tabular_input: TabularInput) -> Optional[BranchPrediction]:
        """Predict from clinical data"""
        try:
            self._load_tabular_model()
            
            if self.tabular_model is None:
                return None
            
            # Prepare features
            features = self._prepare_tabular_features(tabular_input)
            
            # Scale features
            features_scaled = self.tabular_scaler.transform([features])
            
            # Inference
            risk_proba = self.tabular_model.predict_proba(features_scaled)[0][1]
            
            return BranchPrediction(
                risk_score=risk_proba,
                confidence=0.90,
                modality='tabular'
            )
        
        except Exception as e:
            print(f"⚠ Tabular prediction error: {e}")
            return None
    
    def _predict_ecg(self, ecg_input: ECGInput) -> Optional[BranchPrediction]:
        """Predict from ECG signal"""
        try:
            self._load_ecg_model()
            
            if self.ecg_model is None:
                return None
            
            # Preprocess signal
            signal = self._preprocess_ecg(ecg_input.signal)
            
            # Inference
            with torch.no_grad():
                signal_tensor = torch.from_numpy(signal).unsqueeze(0).to(self.device)
                output, _ = self.ecg_model(signal_tensor)
                risk_score = torch.sigmoid(output).item()
            
            return BranchPrediction(
                risk_score=risk_score,
                confidence=0.75,
                modality='ecg'
            )
        
        except Exception as e:
            print(f"⚠ ECG prediction error: {e}")
            return None
    
    def _preprocess_xray(self, image: np.ndarray) -> np.ndarray:
        """Preprocess X-ray image"""
        from torchvision import transforms
        
        config = self.config['preprocessing']['xray']
        
        # Convert to PIL
        if image.dtype == np.uint8:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray((image * 255).astype(np.uint8))
        
        # Apply transforms
        transform = transforms.Compose([
            transforms.Resize((config['img_size'], config['img_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=config['mean'], std=config['std'])
        ])
        
        return transform(pil_image).numpy()
    
    def _prepare_tabular_features(self, input_data: TabularInput) -> List[float]:
        """Prepare tabular features with engineering"""
        # Base features
        features = [
            input_data.age,
            input_data.sex,
            input_data.cp,
            input_data.trestbps,
            input_data.chol,
            input_data.fbs,
            input_data.restecg,
            input_data.thalach,
            input_data.exang,
            input_data.oldpeak,
            input_data.slope,
            input_data.ca,
            input_data.thal
        ]
        
        # Engineered features
        age_group = 0 if input_data.age <= 40 else (1 if input_data.age <= 55 else (2 if input_data.age <= 70 else 3))
        chol_hdl_ratio = input_data.chol / 50
        bp_category = 0 if input_data.trestbps <= 120 else (1 if input_data.trestbps <= 140 else (2 if input_data.trestbps <= 160 else 3))
        
        features.extend([age_group, chol_hdl_ratio, bp_category])
        
        return features
    
    def _preprocess_ecg(self, signal: np.ndarray) -> np.ndarray:
        """Preprocess ECG signal"""
        config = self.config['preprocessing']['ecg']
        target_length = config['target_length']
        
        # Ensure correct shape (12, length)
        if signal.shape[0] != 12:
            raise ValueError(f"Expected 12 leads, got {signal.shape[0]}")
        
        # Pad or truncate to target length
        current_length = signal.shape[1]
        if current_length < target_length:
            pad_width = target_length - current_length
            signal = np.pad(signal, ((0, 0), (0, pad_width)), mode='constant')
        elif current_length > target_length:
            signal = signal[:, :target_length]
        
        # Normalize per lead
        signal = (signal - signal.mean(axis=1, keepdims=True)) / (signal.std(axis=1, keepdims=True) + 1e-8)
        
        return signal.astype(np.float32)

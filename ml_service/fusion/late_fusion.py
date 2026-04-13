"""
Late Fusion Module for Multi-Modal Cardiac Risk Assessment

Implements a Multi-Layer Perceptron (MLP) that learns optimal weights
for fusing features from X-ray, Tabular, and ECG branch models.

Architecture:
    Input: 771-dim (768 features + 3 modality masks)
    Hidden Layer 1: 512 units + BatchNorm + Dropout(0.3) + ReLU
    Hidden Layer 2: 256 units + BatchNorm + Dropout(0.3) + ReLU
    Hidden Layer 3: 128 units + BatchNorm + Dropout(0.3) + ReLU
    Output: 4 classes (Low, Medium, High, Critical)

Implements Requirements:
    - 3.1: Feature concatenation from all modalities
    - 3.2: MLP architecture with BatchNorm and Dropout
    - 3.3: Output risk score and category
    - 3.4: Training with frozen/unfrozen branches
    - 3.5: Missing modality handling with zero-padding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class FusionResult:
    """Result from late fusion"""
    risk_score: float  # 0-100
    risk_category: str  # Low/Medium/High/Critical
    class_probabilities: np.ndarray  # (4,) probabilities for each class
    confidence: float  # Max probability
    modalities_used: List[str]


class LateFusionMLP(nn.Module):
    """
    Late Fusion MLP for multi-modal cardiac risk assessment
    
    Learns optimal weights for combining features from 3 modalities.
    Handles missing modalities gracefully using modality masks.
    """
    
    def __init__(
        self,
        input_dim: int = 771,  # 768 features + 3 masks
        hidden_dims: List[int] = [512, 256, 128],
        num_classes: int = 4,
        dropout_rate: float = 0.3
    ):
        """
        Initialize Late Fusion MLP
        
        Args:
            input_dim: Input feature dimension (default: 771)
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of output classes (default: 4)
            dropout_rate: Dropout probability (default: 0.3)
        """
        super(LateFusionMLP, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            # Batch normalization
            layers.append(nn.BatchNorm1d(hidden_dim))
            # ReLU activation
            layers.append(nn.ReLU(inplace=True))
            # Dropout
            layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Output layer for classification
        self.classifier = nn.Linear(prev_dim, num_classes)
        
        # Output layer for regression (risk score 0-1)
        self.regressor = nn.Linear(prev_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, 771)
            
        Returns:
            class_logits: (batch_size, 4) class logits
            risk_scores: (batch_size, 1) risk scores (0-1)
        """
        # Extract features
        features = self.feature_extractor(x)
        
        # Classification output
        class_logits = self.classifier(features)
        
        # Regression output (sigmoid to constrain to 0-1)
        risk_scores = torch.sigmoid(self.regressor(features))
        
        return class_logits, risk_scores


class LateFusion:
    """
    Late Fusion wrapper for cardiac risk prediction
    
    Handles feature preparation, model inference, and result formatting.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cpu'
    ):
        """
        Initialize Late Fusion
        
        Args:
            model_path: Path to trained model weights
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.device = torch.device(device)
        self.model = LateFusionMLP().to(self.device)
        
        if model_path:
            self.load_model(model_path)
        
        self.model.eval()
        
        # Risk category thresholds (same as ensemble fusion)
        self.risk_thresholds = {
            'Low': (0, 25),
            'Medium': (25, 50),
            'High': (50, 75),
            'Critical': (75, 100)
        }
    
    def load_model(self, model_path: str):
        """Load trained model weights"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded model from {model_path}")
    
    def _prepare_features(
        self,
        xray_features: Optional[np.ndarray] = None,
        tabular_features: Optional[np.ndarray] = None,
        ecg_features: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare features for fusion
        
        Args:
            xray_features: (256,) X-ray features or None
            tabular_features: (256,) Tabular features or None
            ecg_features: (256,) ECG features or None
            
        Returns:
            fusion_features: (771,) concatenated features + masks
            modalities_used: List of modality names
        
        Implements Requirement 3.5: Missing modality handling
        """
        # Initialize with zeros
        xray_feat = np.zeros(256, dtype=np.float32)
        tabular_feat = np.zeros(256, dtype=np.float32)
        ecg_feat = np.zeros(256, dtype=np.float32)
        
        # Modality masks
        xray_mask = 0.0
        tabular_mask = 0.0
        ecg_mask = 0.0
        
        modalities_used = []
        
        # Fill in available features
        if xray_features is not None:
            xray_feat = xray_features.astype(np.float32)
            xray_mask = 1.0
            modalities_used.append('xray')
        
        if tabular_features is not None:
            tabular_feat = tabular_features.astype(np.float32)
            tabular_mask = 1.0
            modalities_used.append('tabular')
        
        if ecg_features is not None:
            ecg_feat = ecg_features.astype(np.float32)
            ecg_mask = 1.0
            modalities_used.append('ecg')
        
        # Concatenate features (768-dim) + masks (3-dim)
        fusion_features = np.concatenate([
            xray_feat,      # 256-dim
            tabular_feat,   # 256-dim
            ecg_feat,       # 256-dim
            [xray_mask, tabular_mask, ecg_mask]  # 3-dim
        ])  # Total: 771-dim
        
        return fusion_features, modalities_used
    
    def _categorize_risk(self, risk_score: float) -> str:
        """
        Map risk score to category
        
        Args:
            risk_score: Risk score (0-100)
            
        Returns:
            category: 'Low', 'Medium', 'High', or 'Critical'
        """
        for category, (low, high) in self.risk_thresholds.items():
            if low <= risk_score < high:
                return category
        
        # Edge case: exactly 100
        if risk_score >= 75:
            return 'Critical'
        
        return 'Low'
    
    def fuse(
        self,
        xray_features: Optional[np.ndarray] = None,
        tabular_features: Optional[np.ndarray] = None,
        ecg_features: Optional[np.ndarray] = None
    ) -> FusionResult:
        """
        Fuse features from multiple modalities
        
        Args:
            xray_features: (256,) X-ray features or None
            tabular_features: (256,) Tabular features or None
            ecg_features: (256,) ECG features or None
            
        Returns:
            FusionResult with risk score, category, and probabilities
            
        Implements Requirements:
            - 3.1: Feature concatenation
            - 3.3: Output risk score and category
            - 3.5: Missing modality handling
        """
        # Prepare features
        fusion_features, modalities_used = self._prepare_features(
            xray_features, tabular_features, ecg_features
        )
        
        # Convert to tensor
        x = torch.from_numpy(fusion_features).unsqueeze(0).to(self.device)
        
        # Forward pass
        with torch.no_grad():
            class_logits, risk_score_tensor = self.model(x)
            
            # Get class probabilities
            class_probs = F.softmax(class_logits, dim=1).cpu().numpy()[0]
            
            # Get risk score (0-1) and convert to 0-100
            risk_score_01 = risk_score_tensor.cpu().numpy()[0, 0]
            risk_score = float(risk_score_01 * 100)
        
        # Determine risk category
        risk_category = self._categorize_risk(risk_score)
        
        # Confidence is max probability
        confidence = float(np.max(class_probs))
        
        return FusionResult(
            risk_score=risk_score,
            risk_category=risk_category,
            class_probabilities=class_probs,
            confidence=confidence,
            modalities_used=modalities_used
        )
    
    def predict_batch(
        self,
        features_batch: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Batch prediction for training/evaluation
        
        Args:
            features_batch: (batch_size, 771) features
            
        Returns:
            class_logits: (batch_size, 4) class logits
            risk_scores: (batch_size,) risk scores (0-1)
        """
        x = torch.from_numpy(features_batch).to(self.device)
        
        with torch.no_grad():
            class_logits, risk_scores = self.model(x)
            
            class_logits = class_logits.cpu().numpy()
            risk_scores = risk_scores.cpu().numpy().squeeze()
        
        return class_logits, risk_scores


# Example usage
if __name__ == '__main__':
    print("=" * 60)
    print("Late Fusion MLP Test")
    print("=" * 60)
    
    # Create model
    model = LateFusionMLP()
    print(f"\n✅ Model created")
    print(f"   Input dim: {model.input_dim}")
    print(f"   Hidden dims: {model.hidden_dims}")
    print(f"   Num classes: {model.num_classes}")
    print(f"   Dropout rate: {model.dropout_rate}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📊 Model Parameters:")
    print(f"   Total: {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 771)
    
    class_logits, risk_scores = model(x)
    
    print(f"\n🧪 Test Forward Pass:")
    print(f"   Input shape: {x.shape}")
    print(f"   Class logits shape: {class_logits.shape}")
    print(f"   Risk scores shape: {risk_scores.shape}")
    
    # Test LateFusion wrapper
    fusion = LateFusion()
    
    # Test with all modalities
    xray_feat = np.random.randn(256).astype(np.float32)
    tabular_feat = np.random.randn(256).astype(np.float32)
    ecg_feat = np.random.randn(256).astype(np.float32)
    
    result = fusion.fuse(xray_feat, tabular_feat, ecg_feat)
    
    print(f"\n🎯 Test Fusion (All Modalities):")
    print(f"   Risk Score: {result.risk_score:.2f}%")
    print(f"   Risk Category: {result.risk_category}")
    print(f"   Confidence: {result.confidence:.3f}")
    print(f"   Modalities Used: {result.modalities_used}")
    print(f"   Class Probabilities: {result.class_probabilities}")
    
    # Test with missing modalities
    result2 = fusion.fuse(tabular_features=tabular_feat)
    
    print(f"\n🎯 Test Fusion (Tabular Only):")
    print(f"   Risk Score: {result2.risk_score:.2f}%")
    print(f"   Risk Category: {result2.risk_category}")
    print(f"   Modalities Used: {result2.modalities_used}")
    
    print("\n" + "=" * 60)
    print("✅ Late Fusion MLP test complete!")
    print("=" * 60)

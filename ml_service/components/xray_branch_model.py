"""
X-ray Branch Model for Cardiac Risk Assessment

Detects cardiomegaly from chest X-ray images using ResNet50.
"""

import os
import logging
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2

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


class XrayBranchModel(nn.Module):
    """
    X-ray branch model for cardiomegaly detection.
    
    Architecture:
    - ResNet50 backbone (pretrained on ImageNet)
    - Custom classifier head: 2048 -> 256 -> 1
    - Sigmoid activation for binary classification
    """
    
    def __init__(self, model_path: str = None, device: str = 'cpu', pretrained: bool = True):
        """
        Initialize X-ray branch model.
        
        Args:
            model_path: Path to trained model weights (.pth file)
            device: 'cpu' or 'cuda'
            pretrained: Use ImageNet pretrained weights
        """
        super().__init__()
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.img_size = 512
        
        # Build model architecture
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Replace final layer with custom head
        num_features = self.backbone.fc.in_features  # 2048 for ResNet50
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
        # Move to device
        self.to(self.device)
        
        # Load trained weights if provided
        if model_path and os.path.exists(model_path):
            self.load_model()
        
        # Set to eval mode by default
        self.eval()
        
        logger.info(f"XrayBranchModel initialized on {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")
    
    def load_model(self):
        """Load trained model weights"""
        if not os.path.exists(self.model_path):
            logger.warning(f"Model file not found: {self.model_path}")
            return
        
        try:
            state_dict = torch.load(self.model_path, map_location=self.device)
            self.load_state_dict(state_dict)
            logger.info(f"✓ Loaded model weights from {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess X-ray image.
        
        Steps:
        1. Convert to PIL Image
        2. Resize to 512x512 with aspect ratio preservation
        3. Convert grayscale to 3-channel if needed
        4. Normalize with ImageNet stats
        5. Convert to tensor
        
        Args:
            image: Input image (H, W) or (H, W, C) as numpy array
            
        Returns:
            Preprocessed tensor (1, 3, 512, 512)
        """
        # Convert numpy to PIL
        if isinstance(image, np.ndarray):
            # Handle grayscale
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)
            elif image.shape[2] == 1:
                image = np.concatenate([image] * 3, axis=-1)
            
            # Ensure uint8
            if image.dtype != np.uint8:
                image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
            
            image = Image.fromarray(image)
        
        # Define transforms
        transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Apply transforms
        tensor = transform(image)
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor.to(self.device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through model.
        
        Args:
            x: Input tensor (B, 3, 512, 512)
            
        Returns:
            Logits (B, 1)
        """
        return self.backbone(x)
    
    def predict(self, image: np.ndarray) -> BranchPrediction:
        """
        Predict cardiomegaly risk from X-ray image.
        
        Args:
            image: Chest X-ray image (H, W) or (H, W, C)
            
        Returns:
            BranchPrediction with risk probability and features
        """
        import time
        start_time = time.time()
        
        # Preprocess
        tensor = self.preprocess(image)
        
        # Inference
        with torch.no_grad():
            logits = self.forward(tensor)
            probability = torch.sigmoid(logits).item()
        
        # Extract features
        features = self.extract_features(tensor)
        
        # Compute confidence (using probability distance from 0.5)
        confidence = abs(probability - 0.5) * 2  # 0.0 to 1.0
        
        inference_time = (time.time() - start_time) * 1000  # ms
        
        logger.info(f"X-ray prediction: {probability:.3f} (confidence: {confidence:.3f}, time: {inference_time:.1f}ms)")
        
        return BranchPrediction(
            risk_probability=float(probability),
            confidence=float(confidence),
            features=features,
            metadata={'inference_time_ms': inference_time},
            inference_time_ms=inference_time
        )
    
    def extract_features(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Extract 256-dim feature vector from penultimate layer.
        
        Args:
            tensor: Preprocessed image tensor (1, 3, 512, 512)
            
        Returns:
            Feature vector (256,)
        """
        with torch.no_grad():
            # Forward through backbone up to penultimate layer
            x = self.backbone.conv1(tensor)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            x = self.backbone.layer4(x)
            
            x = self.backbone.avgpool(x)
            x = torch.flatten(x, 1)
            
            # Get 256-dim features from first FC layer
            features = self.backbone.fc[0](x)  # Linear(2048, 256)
            features = features.cpu().numpy().flatten()
        
        return features


def test_xray_branch():
    """Test X-ray branch model"""
    print("Testing XrayBranchModel...")
    
    # Create model
    model = XrayBranchModel(device='cpu', pretrained=False)
    print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test with random image
    test_image = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
    
    # Test preprocessing
    tensor = model.preprocess(test_image)
    assert tensor.shape == (1, 3, 512, 512), f"Wrong shape: {tensor.shape}"
    print(f"✓ Preprocessing works: {tensor.shape}")
    
    # Test prediction
    prediction = model.predict(test_image)
    assert 0 <= prediction.risk_probability <= 1, "Probability out of range"
    assert prediction.features.shape == (256,), f"Wrong feature shape: {prediction.features.shape}"
    print(f"✓ Prediction works: prob={prediction.risk_probability:.3f}, features={prediction.features.shape}")
    
    print("✓ All tests passed!")


if __name__ == "__main__":
    test_xray_branch()

"""
Hierarchical Classifier for Tomato Disease Detection

Implements 3-level classification:
1. Binary: Healthy vs Diseased (high confidence gate)
2. Multi-class: 10 disease types (current approach)
3. Multi-label: Multiple diseases per leaf (advanced)

This improves accuracy and Grad-CAM focus by:
- Filtering out healthy leaves early
- Reducing confusion between healthy and diseased
- Detecting multiple diseases on same leaf
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from pathlib import Path
import numpy as np

from config import NUM_CLASSES, DEVICE, get_device
from __init__ import DISEASE_CLASSES


class HierarchicalTomatoClassifier(nn.Module):
    """
    Hierarchical classifier with 3 levels:
    
    Level 1: Binary (Healthy vs Diseased)
    Level 2: Multi-class (10 disease types)
    Level 3: Multi-label (Multiple diseases)
    """
    
    def __init__(self, backbone='densenet121', pretrained=True):
        super().__init__()
        
        # Shared backbone
        if backbone == 'densenet121':
            base_model = models.densenet121(pretrained=pretrained)
            self.features = base_model.features
            num_features = base_model.classifier.in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Level 1: Binary classifier (Healthy vs Diseased)
        self.binary_head = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # 2 classes: Healthy, Diseased
        )
        
        # Level 2: Multi-class classifier (10 disease types)
        self.multiclass_head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES)  # 10 classes
        )
        
        # Level 3: Multi-label classifier (co-occurring diseases)
        # Each disease can be present or absent independently
        self.multilabel_head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES - 1)  # 9 diseases (exclude Healthy)
        )
    
    def forward(self, x):
        """
        Forward pass through all 3 levels
        
        Returns:
            dict: {
                'features': Feature maps for Grad-CAM,
                'binary': Binary logits (2,),
                'multiclass': Multi-class logits (10,),
                'multilabel': Multi-label logits (9,)
            }
        """
        # Extract features
        features = self.features(x)  # (B, C, H, W)
        
        # Global pooling
        pooled = self.global_pool(features)  # (B, C, 1, 1)
        pooled = torch.flatten(pooled, 1)    # (B, C)
        
        # Level 1: Binary
        binary_logits = self.binary_head(pooled)
        
        # Level 2: Multi-class
        multiclass_logits = self.multiclass_head(pooled)
        
        # Level 3: Multi-label
        multilabel_logits = self.multilabel_head(pooled)
        
        return {
            'features': features,
            'binary': binary_logits,
            'multiclass': multiclass_logits,
            'multilabel': multilabel_logits
        }


class HierarchicalInference:
    """
    Inference engine for hierarchical classifier
    
    Uses 3-level decision making:
    1. Check if healthy (binary)
    2. If diseased, classify disease type (multi-class)
    3. Check for multiple diseases (multi-label)
    """
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device if device else get_device()
        self.model.to(self.device)
        self.model.eval()
        
        # Thresholds
        self.binary_threshold = 0.7  # High confidence for healthy
        self.multilabel_threshold = 0.3  # Lower threshold for co-occurring diseases
    
    def predict(self, image_tensor):
        """
        Hierarchical prediction
        
        Args:
            image_tensor: Preprocessed image (1, 3, H, W)
        
        Returns:
            dict: {
                'is_healthy': bool,
                'binary_confidence': float,
                'primary_disease': str,
                'primary_confidence': float,
                'secondary_diseases': List[Dict],
                'all_probabilities': Dict,
                'decision_path': str
            }
        """
        image_tensor = image_tensor.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
        
        # Level 1: Binary classification
        binary_probs = F.softmax(outputs['binary'], dim=1)[0]  # (2,)
        healthy_prob = binary_probs[0].item()
        diseased_prob = binary_probs[1].item()
        
        # Decision: Is it healthy?
        is_healthy = healthy_prob > self.binary_threshold
        
        if is_healthy:
            # High confidence healthy leaf
            return {
                'is_healthy': True,
                'binary_confidence': healthy_prob,
                'primary_disease': 'Healthy',
                'primary_confidence': healthy_prob * 100,
                'secondary_diseases': [],
                'all_probabilities': {'Healthy': healthy_prob * 100},
                'decision_path': 'BINARY_HEALTHY'
            }
        
        # Level 2: Multi-class classification (diseased)
        multiclass_probs = F.softmax(outputs['multiclass'], dim=1)[0]  # (10,)
        
        # Get primary disease
        primary_idx = multiclass_probs.argmax().item()
        primary_disease = DISEASE_CLASSES[primary_idx]
        primary_confidence = multiclass_probs[primary_idx].item()
        
        # Get all probabilities
        all_probs = {}
        for idx, disease in enumerate(DISEASE_CLASSES):
            all_probs[disease] = multiclass_probs[idx].item() * 100
        
        # Level 3: Multi-label classification (co-occurring diseases)
        multilabel_probs = torch.sigmoid(outputs['multilabel'])[0]  # (9,)
        
        # Find secondary diseases (exclude Healthy and primary disease)
        secondary_diseases = []
        disease_classes_no_healthy = [d for d in DISEASE_CLASSES if d != 'Healthy']
        
        for idx, disease in enumerate(disease_classes_no_healthy):
            if disease == primary_disease:
                continue
            
            prob = multilabel_probs[idx].item()
            if prob > self.multilabel_threshold:
                secondary_diseases.append({
                    'disease': disease,
                    'confidence': prob * 100
                })
        
        # Sort secondary diseases by confidence
        secondary_diseases.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Determine decision path
        if len(secondary_diseases) > 0:
            decision_path = 'MULTILABEL_MULTIPLE'
        else:
            decision_path = 'MULTICLASS_SINGLE'
        
        return {
            'is_healthy': False,
            'binary_confidence': diseased_prob,
            'primary_disease': primary_disease,
            'primary_confidence': primary_confidence * 100,
            'secondary_diseases': secondary_diseases,
            'all_probabilities': all_probs,
            'decision_path': decision_path
        }


def convert_single_model_to_hierarchical(single_model_path, output_path):
    """
    Convert existing single-head model to hierarchical model
    
    This initializes the hierarchical model with weights from the trained model
    and adds new heads for binary and multi-label classification.
    
    Args:
        single_model_path: Path to trained single-head model
        output_path: Path to save hierarchical model
    """
    print("Converting single-head model to hierarchical...")
    
    # Load single-head model weights
    checkpoint = torch.load(single_model_path, map_location='cpu')
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Create hierarchical model
    hierarchical_model = HierarchicalTomatoClassifier(backbone='densenet121', pretrained=False)
    
    # Transfer backbone weights
    backbone_state = {}
    for key, value in state_dict.items():
        if key.startswith('features.'):
            backbone_state[key] = value
    
    hierarchical_model.features.load_state_dict(backbone_state, strict=False)
    
    # Initialize multi-class head with original classifier weights
    # Map: classifier.weight -> multiclass_head.2.weight
    if 'classifier.weight' in state_dict:
        hierarchical_model.multiclass_head[2].weight.data = state_dict['classifier.weight']
        hierarchical_model.multiclass_head[2].bias.data = state_dict['classifier.bias']
    
    # Binary head: Initialize with heuristic
    # Healthy class (index 0) -> Binary class 0
    # All disease classes -> Binary class 1
    with torch.no_grad():
        if 'classifier.weight' in state_dict:
            original_weights = state_dict['classifier.weight']  # (10, features)
            
            # Binary head: Healthy vs Diseased
            healthy_weight = original_weights[0:1, :]  # (1, features)
            diseased_weight = original_weights[1:, :].mean(dim=0, keepdim=True)  # (1, features)
            
            # Set binary head weights (last layer)
            hierarchical_model.binary_head[3].weight.data[0] = healthy_weight[0]
            hierarchical_model.binary_head[3].weight.data[1] = diseased_weight[0]
    
    # Multi-label head: Initialize randomly (will need fine-tuning)
    # Already initialized by PyTorch
    
    # Save hierarchical model
    torch.save({
        'model_state_dict': hierarchical_model.state_dict(),
        'architecture': 'hierarchical',
        'backbone': 'densenet121',
        'num_classes': NUM_CLASSES
    }, output_path)
    
    print(f"✅ Hierarchical model saved to: {output_path}")
    print("⚠️  Note: Binary and multi-label heads need fine-tuning for best results")
    
    return hierarchical_model


if __name__ == "__main__":
    print("=" * 80)
    print("Hierarchical Classifier - Conversion")
    print("=" * 80)
    
    # Convert existing model
    single_model_path = Path("models/best_model.pth")
    hierarchical_model_path = Path("models/hierarchical_model.pth")
    
    if not single_model_path.exists():
        print(f"❌ Model not found: {single_model_path}")
        print("Please train the model first")
        exit(1)
    
    # Convert
    model = convert_single_model_to_hierarchical(single_model_path, hierarchical_model_path)
    
    print("\n" + "=" * 80)
    print("Model Architecture:")
    print("=" * 80)
    print(f"Backbone: DenseNet121")
    print(f"Binary Head: 2 classes (Healthy, Diseased)")
    print(f"Multi-class Head: {NUM_CLASSES} classes")
    print(f"Multi-label Head: {NUM_CLASSES - 1} diseases")
    print("=" * 80)

"""
Multi-Modal Fusion with Attention Mechanism

This module implements attention-based fusion of multiple medical data modalities
for integrated cardiopulmonary diagnosis.

Architecture:
1. Modality-specific encoders (lung, cardiac, lab, symptom)
2. Multi-head attention mechanism for modality weighting
3. Fusion layers with dropout for regularization
4. 20-class integrated diagnosis output

Author: Advanced Cardiopulmonary Diagnosis System
Date: January 27, 2026
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import pickle

from ml_service.logger import logging
from ml_service.exceptions import FusionException
import sys


class ModalityEncoder(nn.Module):
    """
    Modality-specific encoder that transforms raw modality data
    into a common embedding space.
    
    Each modality (lung, cardiac, lab, symptom) has its own encoder
    to learn modality-specific representations.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        dropout: float = 0.3
    ):
        """
        Initialize modality encoder
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output embedding dimension
            dropout: Dropout rate for regularization
        """
        super(ModalityEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder
        
        Args:
            x: Input tensor [batch_size, input_dim]
            
        Returns:
            Encoded tensor [batch_size, output_dim]
        """
        return self.encoder(x)


class AttentionFusion(nn.Module):
    """
    Multi-head attention mechanism for fusing multiple modalities.
    
    Learns to weight different modalities based on their relevance
    for the current diagnosis task.
    """
    
    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.2
    ):
        """
        Initialize attention fusion
        
        Args:
            embed_dim: Embedding dimension (must be divisible by num_heads)
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(AttentionFusion, self).__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(
        self,
        modalities: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through attention fusion
        
        Args:
            modalities: Tensor of modality embeddings [batch_size, num_modalities, embed_dim]
            mask: Optional mask for missing modalities [batch_size, num_modalities]
            
        Returns:
            fused: Fused representation [batch_size, embed_dim]
            attention_weights: Attention weights [batch_size, num_modalities]
        """
        # Self-attention over modalities
        attn_output, attn_weights = self.attention(
            modalities, modalities, modalities,
            key_padding_mask=mask
        )
        
        # Residual connection + layer norm
        attn_output = self.norm(attn_output + modalities)
        
        # Global average pooling over modalities
        fused = torch.mean(attn_output, dim=1)  # [batch_size, embed_dim]
        
        # Average attention weights across heads
        attn_weights = torch.mean(attn_weights, dim=1)  # [batch_size, num_modalities]
        
        return fused, attn_weights


class MultiModalFusion(nn.Module):
    """
    Complete multi-modal fusion model for integrated diagnosis.
    
    Combines lung imaging, cardiac data, lab tests, and symptoms
    using attention-based fusion for 20-class diagnosis.
    """
    
    # Disease classes (20 integrated diagnoses)
    DISEASE_CLASSES = [
        # Lung diseases (14)
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
        'Effusion', 'Emphysema', 'Fibrosis', 'Hernia',
        'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening',
        'Pneumonia', 'Pneumothorax',
        # Cardiac diseases (6)
        'Heart_Disease', 'Arrhythmia', 'Heart_Failure',
        'Coronary_Artery_Disease', 'Valvular_Disease', 'Myocardial_Infarction'
    ]
    
    def __init__(
        self,
        lung_dim: int = 14,  # 14 lung disease probabilities
        cardiac_dim: int = 10,  # Cardiac features (tabular + risk scores)
        lab_dim: int = 8,  # Lab test results
        symptom_dim: int = 12,  # Clinical symptoms
        embed_dim: int = 64,
        num_heads: int = 4,
        hidden_dim: int = 128,
        num_classes: int = 20,
        dropout: float = 0.3
    ):
        """
        Initialize multi-modal fusion model
        
        Args:
            lung_dim: Lung modality input dimension
            cardiac_dim: Cardiac modality input dimension
            lab_dim: Lab modality input dimension
            symptom_dim: Symptom modality input dimension
            embed_dim: Embedding dimension for all modalities
            num_heads: Number of attention heads
            hidden_dim: Hidden layer dimension
            num_classes: Number of output disease classes
            dropout: Dropout rate
        """
        super(MultiModalFusion, self).__init__()
        
        # Modality-specific encoders
        self.lung_encoder = ModalityEncoder(lung_dim, hidden_dim, embed_dim, dropout)
        self.cardiac_encoder = ModalityEncoder(cardiac_dim, hidden_dim, embed_dim, dropout)
        self.lab_encoder = ModalityEncoder(lab_dim, hidden_dim, embed_dim, dropout)
        self.symptom_encoder = ModalityEncoder(symptom_dim, hidden_dim, embed_dim, dropout)
        
        # Attention fusion
        self.attention_fusion = AttentionFusion(embed_dim, num_heads, dropout)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self.num_classes = num_classes
        
    def forward(
        self,
        lung_data: Optional[torch.Tensor] = None,
        cardiac_data: Optional[torch.Tensor] = None,
        lab_data: Optional[torch.Tensor] = None,
        symptom_data: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through multi-modal fusion
        
        Args:
            lung_data: Lung predictions [batch_size, lung_dim]
            cardiac_data: Cardiac features [batch_size, cardiac_dim]
            lab_data: Lab test results [batch_size, lab_dim]
            symptom_data: Clinical symptoms [batch_size, symptom_dim]
            
        Returns:
            Dictionary containing:
                - logits: Raw logits [batch_size, num_classes]
                - probabilities: Disease probabilities [batch_size, num_classes]
                - attention_weights: Modality attention weights [batch_size, num_modalities]
                - fused_embedding: Fused representation [batch_size, embed_dim]
        """
        batch_size = (
            lung_data.size(0) if lung_data is not None else
            cardiac_data.size(0) if cardiac_data is not None else
            lab_data.size(0) if lab_data is not None else
            symptom_data.size(0)
        )
        
        # Encode each modality
        modality_embeddings = []
        modality_mask = []
        
        if lung_data is not None:
            lung_embed = self.lung_encoder(lung_data)
            modality_embeddings.append(lung_embed)
            modality_mask.append(False)
        else:
            # Create zero embedding for missing modality
            modality_embeddings.append(torch.zeros(batch_size, 64, device=self.get_device()))
            modality_mask.append(True)
            
        if cardiac_data is not None:
            cardiac_embed = self.cardiac_encoder(cardiac_data)
            modality_embeddings.append(cardiac_embed)
            modality_mask.append(False)
        else:
            modality_embeddings.append(torch.zeros(batch_size, 64, device=self.get_device()))
            modality_mask.append(True)
            
        if lab_data is not None:
            lab_embed = self.lab_encoder(lab_data)
            modality_embeddings.append(lab_embed)
            modality_mask.append(False)
        else:
            modality_embeddings.append(torch.zeros(batch_size, 64, device=self.get_device()))
            modality_mask.append(True)
            
        if symptom_data is not None:
            symptom_embed = self.symptom_encoder(symptom_data)
            modality_embeddings.append(symptom_embed)
            modality_mask.append(False)
        else:
            modality_embeddings.append(torch.zeros(batch_size, 64, device=self.get_device()))
            modality_mask.append(True)
        
        # Stack modality embeddings
        modalities = torch.stack(modality_embeddings, dim=1)  # [batch_size, 4, embed_dim]
        mask = torch.tensor(modality_mask, device=self.get_device()).unsqueeze(0).expand(batch_size, -1)
        
        # Attention fusion
        fused, attention_weights = self.attention_fusion(modalities, mask)
        
        # Classification
        logits = self.classifier(fused)
        probabilities = torch.sigmoid(logits)  # Multi-label classification
        
        return {
            'logits': logits,
            'probabilities': probabilities,
            'attention_weights': attention_weights,
            'fused_embedding': fused
        }
    
    def get_device(self) -> torch.device:
        """Get device of model parameters"""
        return next(self.parameters()).device
    
    def predict(
        self,
        lung_data: Optional[np.ndarray] = None,
        cardiac_data: Optional[np.ndarray] = None,
        lab_data: Optional[np.ndarray] = None,
        symptom_data: Optional[np.ndarray] = None,
        threshold: float = 0.5
    ) -> Dict:
        """
        Make prediction with numpy inputs
        
        Args:
            lung_data: Lung predictions [lung_dim]
            cardiac_data: Cardiac features [cardiac_dim]
            lab_data: Lab test results [lab_dim]
            symptom_data: Clinical symptoms [symptom_dim]
            threshold: Probability threshold for positive prediction
            
        Returns:
            Dictionary containing predictions and explanations
        """
        try:
            self.eval()
            
            with torch.no_grad():
                # Convert to tensors
                lung_tensor = torch.FloatTensor(lung_data).unsqueeze(0) if lung_data is not None else None
                cardiac_tensor = torch.FloatTensor(cardiac_data).unsqueeze(0) if cardiac_data is not None else None
                lab_tensor = torch.FloatTensor(lab_data).unsqueeze(0) if lab_data is not None else None
                symptom_tensor = torch.FloatTensor(symptom_data).unsqueeze(0) if symptom_data is not None else None
                
                # Forward pass
                outputs = self.forward(lung_tensor, cardiac_tensor, lab_tensor, symptom_tensor)
                
                # Get predictions
                probs = outputs['probabilities'].cpu().numpy()[0]
                attn_weights = outputs['attention_weights'].cpu().numpy()[0]
                
                # Threshold predictions
                predictions = (probs >= threshold).astype(int)
                
                # Get detected diseases
                detected_diseases = [
                    {
                        'disease': self.DISEASE_CLASSES[i],
                        'probability': float(probs[i]),
                        'confidence': 'High' if probs[i] >= 0.7 else 'Medium' if probs[i] >= 0.5 else 'Low'
                    }
                    for i in range(len(probs))
                    if predictions[i] == 1
                ]
                
                # Sort by probability
                detected_diseases.sort(key=lambda x: x['probability'], reverse=True)
                
                # Modality contributions
                modality_names = ['Lung Imaging', 'Cardiac Data', 'Lab Tests', 'Clinical Symptoms']
                modality_contributions = [
                    {
                        'modality': modality_names[i],
                        'weight': float(attn_weights[i]),
                        'importance': 'High' if attn_weights[i] >= 0.4 else 'Medium' if attn_weights[i] >= 0.2 else 'Low'
                    }
                    for i in range(len(attn_weights))
                ]
                
                # Sort by weight
                modality_contributions.sort(key=lambda x: x['weight'], reverse=True)
                
                return {
                    'detected_diseases': detected_diseases,
                    'all_probabilities': probs.tolist(),
                    'modality_contributions': modality_contributions,
                    'num_diseases_detected': len(detected_diseases),
                    'primary_diagnosis': detected_diseases[0]['disease'] if detected_diseases else 'No Disease Detected',
                    'confidence_level': detected_diseases[0]['confidence'] if detected_diseases else 'N/A'
                }
                
        except Exception as e:
            raise FusionException(e, sys)
    
    def save_model(self, path: str):
        """Save model to file"""
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.state_dict(), path)
            logging.info(f"Model saved to {path}")
        except Exception as e:
            raise FusionException(e, sys)
    
    def load_model(self, path: str):
        """Load model from file"""
        try:
            self.load_state_dict(torch.load(path))
            self.eval()
            logging.info(f"Model loaded from {path}")
        except Exception as e:
            raise FusionException(e, sys)


def create_fusion_model(
    model_path: Optional[str] = None,
    **kwargs
) -> MultiModalFusion:
    """
    Factory function to create and optionally load fusion model
    
    Args:
        model_path: Path to saved model weights (optional)
        **kwargs: Additional arguments for model initialization
        
    Returns:
        MultiModalFusion model
    """
    try:
        model = MultiModalFusion(**kwargs)
        
        if model_path and Path(model_path).exists():
            model.load_model(model_path)
            logging.info(f"Loaded fusion model from {model_path}")
        else:
            logging.info("Created new fusion model")
        
        return model
        
    except Exception as e:
        raise FusionException(e, sys)


if __name__ == "__main__":
    # Test fusion model
    print("Testing Multi-Modal Fusion Model...")
    
    # Create model
    model = MultiModalFusion()
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test forward pass
    batch_size = 4
    lung_data = torch.randn(batch_size, 14)
    cardiac_data = torch.randn(batch_size, 10)
    lab_data = torch.randn(batch_size, 8)
    symptom_data = torch.randn(batch_size, 12)
    
    outputs = model(lung_data, cardiac_data, lab_data, symptom_data)
    
    print(f"\nOutput shapes:")
    print(f"  Logits: {outputs['logits'].shape}")
    print(f"  Probabilities: {outputs['probabilities'].shape}")
    print(f"  Attention weights: {outputs['attention_weights'].shape}")
    print(f"  Fused embedding: {outputs['fused_embedding'].shape}")
    
    print(f"\nAttention weights (first sample):")
    attn = outputs['attention_weights'][0].detach().numpy()
    modalities = ['Lung', 'Cardiac', 'Lab', 'Symptom']
    for i, (mod, weight) in enumerate(zip(modalities, attn)):
        print(f"  {mod}: {weight:.3f}")
    
    print("\n✓ Multi-Modal Fusion Model test passed!")

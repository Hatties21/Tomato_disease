"""
Multi-Modal Fusion Module

This module provides attention-based fusion of multiple medical data modalities:
- Lung imaging (chest X-ray predictions)
- Cardiac data (heart disease predictions, ECG)
- Laboratory tests
- Clinical symptoms

The fusion module uses multi-head attention to learn optimal weighting
of different modalities for integrated diagnosis.
"""

from ml_service.fusion.multimodal_fusion import (
    MultiModalFusion,
    ModalityEncoder,
    AttentionFusion,
    create_fusion_model
)

from ml_service.fusion.pathophysiology_rules import (
    PathophysiologyRules,
    ComorbidityDetection
)

from ml_service.fusion.urgency_classifier import (
    UrgencyClassifier,
    UrgencyClassification,
    UrgencyLevel
)

__all__ = [
    'MultiModalFusion',
    'ModalityEncoder',
    'AttentionFusion',
    'create_fusion_model',
    'PathophysiologyRules',
    'ComorbidityDetection',
    'UrgencyClassifier',
    'UrgencyClassification',
    'UrgencyLevel'
]

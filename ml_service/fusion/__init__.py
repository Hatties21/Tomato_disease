"""Fusion module for combining predictions from multiple modalities"""

from .ensemble_fusion import EnsembleFusion, BranchPrediction, FusionResult

__all__ = ['EnsembleFusion', 'BranchPrediction', 'FusionResult']

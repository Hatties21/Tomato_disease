"""
Ensemble Fusion Module for Cardiac Risk Assessment

This module implements weighted average fusion of predictions from multiple
modalities (X-ray, Tabular, ECG) to produce a final cardiac risk score.
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class BranchPrediction:
    """Prediction from a single branch model"""
    risk_score: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    modality: str  # 'xray', 'tabular', or 'ecg'
    features: Optional[np.ndarray] = None  # For late fusion


@dataclass
class FusionResult:
    """Result from fusion module"""
    risk_score: float  # 0.0 to 100.0
    risk_category: str  # 'Low', 'Medium', 'High', 'Critical'
    confidence_interval: Tuple[float, float]  # (lower, upper)
    modalities_used: List[str]
    branch_scores: Dict[str, float]  # Individual branch scores


class EnsembleFusion:
    """
    Ensemble Fusion using weighted average of branch predictions.
    
    Implements Requirements:
    - 2.1: Weighted average fusion
    - 2.2: Risk score calculation (0-100)
    - 2.3: Risk score range constraint
    - 2.4: Missing modality handling
    - 15.4: Weight normalization
    """
    
    def __init__(self, 
                 weights: Optional[Dict[str, float]] = None,
                 fallback_weights: Optional[Dict[str, Dict[str, float]]] = None):
        """
        Initialize Ensemble Fusion.
        
        Args:
            weights: Default weights for each modality
                    {'xray': 0.4, 'tabular': 0.3, 'ecg': 0.3}
            fallback_weights: Weights for different modality combinations
                    {'xray_only': {'xray': 1.0}, ...}
        """
        # Default weights (all modalities available)
        self.default_weights = weights or {
            'xray': 0.4,
            'tabular': 0.3,
            'ecg': 0.3
        }
        
        # Fallback weights for missing modalities
        self.fallback_weights = fallback_weights or {
            # Single modality
            'xray_only': {'xray': 1.0},
            'tabular_only': {'tabular': 1.0},
            'ecg_only': {'ecg': 1.0},
            
            # Two modalities
            'xray_tabular': {'xray': 0.6, 'tabular': 0.4},
            'xray_ecg': {'xray': 0.6, 'ecg': 0.4},
            'tabular_ecg': {'tabular': 0.5, 'ecg': 0.5},
        }
    
    def fuse(self, 
             predictions: Dict[str, BranchPrediction],
             compute_ci: bool = True) -> FusionResult:
        """
        Fuse predictions from multiple branches.
        
        Args:
            predictions: Dictionary of branch predictions
                        {'xray': BranchPrediction, 'tabular': BranchPrediction, ...}
            compute_ci: Whether to compute confidence interval
        
        Returns:
            FusionResult with risk score, category, and metadata
        
        Implements:
            - Property 4: Ensemble Fusion Weighted Average
            - Property 6: Risk Score Range Constraint
            - Property 7: Weight Normalization for Missing Modalities
        """
        if not predictions:
            raise ValueError("At least one modality prediction is required")
        
        # Get available modalities
        available_modalities = list(predictions.keys())
        
        # Select appropriate weights
        weights = self._get_weights(available_modalities)
        
        # Normalize weights to sum to 1.0
        weights = self._normalize_weights(weights, available_modalities)
        
        # Compute weighted average
        weighted_sum = 0.0
        branch_scores = {}
        
        for modality in available_modalities:
            pred = predictions[modality]
            weight = weights[modality]
            weighted_sum += pred.risk_score * weight
            branch_scores[modality] = pred.risk_score * 100  # Convert to 0-100
        
        # Convert to 0-100 scale
        risk_score = weighted_sum * 100
        
        # Ensure risk score is in valid range [0.0, 100.0]
        risk_score = np.clip(risk_score, 0.0, 100.0)
        
        # Determine risk category
        risk_category = self._categorize_risk(risk_score)
        
        # Compute confidence interval
        if compute_ci:
            ci = self._compute_confidence_interval(predictions, weights)
        else:
            ci = (risk_score, risk_score)
        
        return FusionResult(
            risk_score=float(risk_score),
            risk_category=risk_category,
            confidence_interval=ci,
            modalities_used=available_modalities,
            branch_scores=branch_scores
        )
    
    def _get_weights(self, available_modalities: List[str]) -> Dict[str, float]:
        """
        Get appropriate weights based on available modalities.
        
        Args:
            available_modalities: List of available modality names
        
        Returns:
            Dictionary of weights for each modality
        """
        # Sort for consistent key generation
        sorted_modalities = sorted(available_modalities)
        
        # All modalities available
        if len(sorted_modalities) == 3:
            return self.default_weights.copy()
        
        # Generate fallback key
        if len(sorted_modalities) == 1:
            key = f"{sorted_modalities[0]}_only"
        else:
            key = "_".join(sorted_modalities)
        
        # Return fallback weights or default
        return self.fallback_weights.get(key, self.default_weights).copy()
    
    def _normalize_weights(self, 
                          weights: Dict[str, float],
                          available_modalities: List[str]) -> Dict[str, float]:
        """
        Normalize weights to sum to 1.0 for available modalities.
        
        Args:
            weights: Original weights
            available_modalities: List of available modalities
        
        Returns:
            Normalized weights
        
        Implements:
            - Property 7: Weight Normalization for Missing Modalities
        """
        # Filter weights for available modalities
        filtered_weights = {
            mod: weights[mod] 
            for mod in available_modalities 
            if mod in weights
        }
        
        # Compute sum
        total = sum(filtered_weights.values())
        
        if total == 0:
            # Equal weights if all are zero
            return {mod: 1.0 / len(available_modalities) for mod in available_modalities}
        
        # Normalize to sum to 1.0
        return {mod: w / total for mod, w in filtered_weights.items()}
    
    def _categorize_risk(self, risk_score: float) -> str:
        """
        Map risk score to risk category.
        
        Args:
            risk_score: Risk score (0-100)
        
        Returns:
            Risk category string
        
        Implements:
            - Requirements 5.1-5.5: Risk category mapping
            - Property 11: Risk Category Mapping
        """
        if risk_score < 25:
            return "Low"
        elif risk_score < 50:
            return "Medium"
        elif risk_score < 75:
            return "High"
        else:
            return "Critical"
    
    def _compute_confidence_interval(self,
                                    predictions: Dict[str, BranchPrediction],
                                    weights: Dict[str, float],
                                    confidence_level: float = 0.95) -> Tuple[float, float]:
        """
        Compute confidence interval using bootstrap method.
        
        Args:
            predictions: Branch predictions
            weights: Normalized weights
            confidence_level: Confidence level (default 0.95)
        
        Returns:
            (lower_bound, upper_bound) tuple
        
        Implements:
            - Requirement 4.5: Confidence interval computation
        """
        # Simple confidence interval based on prediction confidence
        # More sophisticated bootstrap can be added later
        
        # Compute weighted average confidence
        weighted_confidence = sum(
            predictions[mod].confidence * weights[mod]
            for mod in predictions.keys()
        )
        
        # Compute weighted risk score
        weighted_risk = sum(
            predictions[mod].risk_score * weights[mod]
            for mod in predictions.keys()
        ) * 100
        
        # Estimate uncertainty (inverse of confidence)
        uncertainty = (1.0 - weighted_confidence) * 20  # Max ±20 points
        
        # Compute bounds
        lower = max(0.0, weighted_risk - uncertainty)
        upper = min(100.0, weighted_risk + uncertainty)
        
        return (float(lower), float(upper))

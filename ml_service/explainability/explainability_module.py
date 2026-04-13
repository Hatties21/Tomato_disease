"""
Explainability Module Aggregator

Aggregates explanations from all modalities (SHAP, Grad-CAM, Attention)
to provide comprehensive understanding of cardiac risk predictions.
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from .shap_analyzer import SHAPAnalyzer, SHAPResult
from .gradcam import CardiacGradCAM, GradCAMResult
from .attention_visualizer import AttentionVisualizer, AttentionResult


@dataclass
class ExplanationResult:
    """
    Comprehensive explanation result from all modalities.
    
    Implements:
    - Requirement 6.4: Aggregated explanations
    - Requirement 7.5: X-ray explanations
    - Requirement 8.5: ECG explanations
    - Property 16: Explainability Output Completeness
    """
    # SHAP (Tabular)
    shap_result: Optional[SHAPResult] = None
    shap_waterfall_path: Optional[str] = None
    shap_bar_path: Optional[str] = None
    
    # Grad-CAM (X-ray)
    gradcam_result: Optional[GradCAMResult] = None
    gradcam_overlay_path: Optional[str] = None
    
    # Attention (ECG)
    attention_result: Optional[AttentionResult] = None
    attention_ecg_path: Optional[str] = None
    attention_lead_path: Optional[str] = None
    attention_temporal_path: Optional[str] = None
    
    # Aggregated
    top_contributors: List[Dict[str, Any]] = field(default_factory=list)
    modalities_explained: List[str] = field(default_factory=list)


class ExplainabilityModule:
    """
    Aggregator for all explainability methods.
    
    Integrates:
    - SHAP for tabular data
    - Grad-CAM for X-ray images
    - Attention for ECG signals
    
    Implements:
    - Requirement 6.4: Feature contribution aggregation
    - Requirement 7.5: X-ray explainability integration
    - Requirement 8.5: ECG explainability integration
    - Property 16: Explainability Output Completeness
    """
    
    def __init__(self,
                 tabular_model=None,
                 xray_model=None,
                 ecg_model=None,
                 output_dir: str = "outputs/explanations"):
        """
        Initialize Explainability Module.
        
        Args:
            tabular_model: Trained tabular model
            xray_model: Trained X-ray model
            ecg_model: Trained ECG model
            output_dir: Directory to save visualizations
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize analyzers
        self.shap_analyzer = None
        if tabular_model is not None:
            self.shap_analyzer = SHAPAnalyzer(tabular_model)
        
        self.gradcam = None
        if xray_model is not None:
            self.gradcam = CardiacGradCAM(xray_model)
        
        self.attention_visualizer = AttentionVisualizer()
        self.ecg_model = ecg_model
    
    def generate_explanations(self,
                            branch_predictions: Dict[str, Any],
                            original_inputs: Dict[str, Any],
                            assessment_id: str) -> ExplanationResult:
        """
        Generate explanations for all available modalities.
        
        Args:
            branch_predictions: Dictionary of branch predictions
            original_inputs: Dictionary of original inputs
            assessment_id: Unique assessment ID for file naming
        
        Returns:
            ExplanationResult with all explanations
        
        Implements:
            - Property 16: Explainability Output Completeness
        """
        result = ExplanationResult()
        
        # SHAP for tabular
        if 'tabular' in branch_predictions and 'tabular' in original_inputs:
            try:
                shap_result = self._explain_tabular(
                    original_inputs['tabular'],
                    assessment_id
                )
                result.shap_result = shap_result['result']
                result.shap_waterfall_path = shap_result['waterfall_path']
                result.shap_bar_path = shap_result['bar_path']
                result.modalities_explained.append('tabular')
            except Exception as e:
                print(f"⚠ SHAP explanation failed: {e}")
        
        # Grad-CAM for X-ray
        if 'xray' in branch_predictions and 'xray' in original_inputs:
            try:
                gradcam_result = self._explain_xray(
                    original_inputs['xray'],
                    assessment_id
                )
                result.gradcam_result = gradcam_result['result']
                result.gradcam_overlay_path = gradcam_result['overlay_path']
                result.modalities_explained.append('xray')
            except Exception as e:
                print(f"⚠ Grad-CAM explanation failed: {e}")
        
        # Attention for ECG
        if 'ecg' in branch_predictions and 'ecg' in original_inputs:
            try:
                attention_result = self._explain_ecg(
                    original_inputs['ecg'],
                    assessment_id
                )
                result.attention_result = attention_result['result']
                result.attention_ecg_path = attention_result['ecg_path']
                result.attention_lead_path = attention_result['lead_path']
                result.attention_temporal_path = attention_result['temporal_path']
                result.modalities_explained.append('ecg')
            except Exception as e:
                print(f"⚠ Attention explanation failed: {e}")
        
        # Aggregate top contributors
        result.top_contributors = self._aggregate_contributors(result)
        
        return result
    
    def _explain_tabular(self,
                        tabular_input: np.ndarray,
                        assessment_id: str) -> Dict[str, Any]:
        """Generate SHAP explanations for tabular data"""
        if self.shap_analyzer is None:
            raise ValueError("SHAP analyzer not initialized")
        
        # Compute SHAP values
        shap_result = self.shap_analyzer.compute_shap_values(tabular_input)
        
        # Generate visualizations
        waterfall_path = os.path.join(
            self.output_dir,
            f"{assessment_id}_shap_waterfall.png"
        )
        self.shap_analyzer.visualize_waterfall(shap_result, waterfall_path)
        
        bar_path = os.path.join(
            self.output_dir,
            f"{assessment_id}_shap_bar.png"
        )
        self.shap_analyzer.visualize_bar(shap_result, bar_path)
        
        return {
            'result': shap_result,
            'waterfall_path': waterfall_path,
            'bar_path': bar_path
        }
    
    def _explain_xray(self,
                     xray_input: Dict[str, Any],
                     assessment_id: str) -> Dict[str, Any]:
        """Generate Grad-CAM explanations for X-ray"""
        if self.gradcam is None:
            raise ValueError("Grad-CAM not initialized")
        
        # Get input tensor and original image
        input_tensor = xray_input['tensor']  # (1, 3, 512, 512)
        original_image = xray_input['original']  # (H, W, 3)
        
        # Generate Grad-CAM
        overlay_path = os.path.join(
            self.output_dir,
            f"{assessment_id}_gradcam_overlay.png"
        )
        
        self.gradcam.generate_cardiac_heatmap(
            input_tensor,
            original_image,
            overlay_path,
            alpha=0.4
        )
        
        # Get full result for cardiac region
        gradcam_result = self.gradcam.gradcam(
            input_tensor,
            original_image,
            alpha=0.4
        )
        
        return {
            'result': gradcam_result,
            'overlay_path': overlay_path
        }
    
    def _explain_ecg(self,
                    ecg_input: Dict[str, Any],
                    assessment_id: str) -> Dict[str, Any]:
        """Generate Attention explanations for ECG"""
        if self.ecg_model is None:
            raise ValueError("ECG model not initialized")
        
        # Get input tensor and numpy array
        input_tensor = ecg_input['tensor']  # (1, 12, 5000)
        signal_np = ecg_input['signal']  # (12, 5000)
        
        # Analyze attention
        attention_result = self.attention_visualizer.analyze(
            self.ecg_model,
            input_tensor,
            signal_np
        )
        
        # Generate visualizations
        ecg_path = os.path.join(
            self.output_dir,
            f"{assessment_id}_ecg_attention.png"
        )
        self.attention_visualizer.visualize_ecg_attention(
            signal_np,
            attention_result.attention_weights,
            ecg_path
        )
        
        lead_path = os.path.join(
            self.output_dir,
            f"{assessment_id}_lead_importance.png"
        )
        self.attention_visualizer.visualize_lead_importance(
            attention_result.lead_importance,
            lead_path
        )
        
        temporal_path = os.path.join(
            self.output_dir,
            f"{assessment_id}_temporal_attention.png"
        )
        self.attention_visualizer.visualize_temporal_attention(
            attention_result.attention_weights,
            temporal_path
        )
        
        return {
            'result': attention_result,
            'ecg_path': ecg_path,
            'lead_path': lead_path,
            'temporal_path': temporal_path
        }
    
    def _aggregate_contributors(self, result: ExplanationResult) -> List[Dict[str, Any]]:
        """
        Aggregate top contributors from all modalities.
        
        Args:
            result: ExplanationResult with individual explanations
        
        Returns:
            List of top contributors sorted by importance
        
        Implements:
            - Requirement 6.4: Top contributors aggregation
        """
        contributors = []
        
        # Add SHAP contributors
        if result.shap_result:
            for feature, value in result.shap_result.top_features[:5]:
                contributors.append({
                    'modality': 'tabular',
                    'feature': feature,
                    'contribution': abs(value),
                    'direction': 'increase' if value > 0 else 'decrease'
                })
        
        # Add Grad-CAM contributor
        if result.gradcam_result and result.gradcam_result.cardiac_region:
            x_min, y_min, x_max, y_max = result.gradcam_result.cardiac_region
            contributors.append({
                'modality': 'xray',
                'feature': 'Cardiac Region',
                'contribution': 0.8,  # High importance
                'region': (x_min, y_min, x_max, y_max)
            })
        
        # Add Attention contributors
        if result.attention_result:
            top_leads = list(result.attention_result.lead_importance.items())[:3]
            for lead, importance in top_leads:
                contributors.append({
                    'modality': 'ecg',
                    'feature': f'Lead {lead}',
                    'contribution': importance,
                    'direction': 'attention'
                })
        
        # Sort by contribution
        contributors.sort(key=lambda x: x['contribution'], reverse=True)
        
        return contributors[:10]  # Top 10 overall

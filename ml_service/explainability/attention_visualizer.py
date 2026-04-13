"""
Attention Visualizer for ECG Explainability

Provides visualization of attention weights from ECG branch model to show
which temporal segments and leads contribute most to cardiac risk assessment.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class AttentionResult:
    """Attention analysis result"""
    attention_weights: np.ndarray  # (time_steps, num_leads)
    lead_importance: Dict[str, float]  # Lead name -> importance score
    important_segments: List[Tuple[int, int]]  # List of (start_idx, end_idx)
    ecg_signal: np.ndarray  # Original ECG signal


class AttentionVisualizer:
    """
    Attention Visualizer for ECG signals.
    
    Implements:
    - Requirement 8.1: Attention weights extraction
    - Requirement 8.2: Attention visualization
    - Requirement 8.3: Important segments detection
    - Requirement 8.4: Lead importance computation
    - Requirement 8.5: Integration with pipeline
    - Property 19: Attention Weights Shape
    - Property 22: Lead Importance Computation
    """
    
    def __init__(self):
        """Initialize Attention Visualizer"""
        # Standard 12-lead ECG names
        self.lead_names = [
            'I', 'II', 'III',
            'aVR', 'aVL', 'aVF',
            'V1', 'V2', 'V3', 'V4', 'V5', 'V6'
        ]
    
    def extract_attention(self,
                         model: torch.nn.Module,
                         ecg_signal: torch.Tensor) -> np.ndarray:
        """
        Extract attention weights from ECG model.
        
        Args:
            model: ECG model with attention mechanism
            ecg_signal: ECG signal tensor (1, 12, 5000)
        
        Returns:
            Attention weights (time_steps, num_leads)
        
        Implements:
            - Requirement 8.1: Attention weights extraction
            - Property 19: Attention Weights Shape (ECG (5000, 12) → attention (5000, 12))
        """
        model.eval()
        
        with torch.no_grad():
            # Forward pass to get attention weights
            _, attention_weights = model(ecg_signal)
        
        # Convert to numpy (batch, time_steps, hidden_size)
        attention = attention_weights.squeeze(0).cpu().numpy()
        
        # Average across hidden dimension if needed
        if attention.ndim == 3:
            attention = attention.mean(axis=-1)  # (time_steps, num_leads)
        
        return attention
    
    def compute_lead_importance(self, attention_weights: np.ndarray) -> Dict[str, float]:
        """
        Compute importance score for each lead.
        
        Args:
            attention_weights: Attention weights (time_steps, num_leads)
        
        Returns:
            Dictionary mapping lead names to importance scores
        
        Implements:
            - Requirement 8.4: Lead importance computation
            - Property 22: Lead Importance Computation (attention (5000, 12) → 12 scores)
        """
        # Average attention across time for each lead
        lead_scores = attention_weights.mean(axis=0)
        
        # Normalize to sum to 1.0
        lead_scores = lead_scores / (lead_scores.sum() + 1e-8)
        
        # Create dictionary
        lead_importance = {
            lead: float(score)
            for lead, score in zip(self.lead_names, lead_scores)
        }
        
        # Sort by importance
        lead_importance = dict(sorted(
            lead_importance.items(),
            key=lambda x: x[1],
            reverse=True
        ))
        
        return lead_importance
    
    def detect_important_segments(self,
                                  attention_weights: np.ndarray,
                                  threshold: float = 0.5,
                                  min_length: int = 50) -> List[Tuple[int, int]]:
        """
        Detect important temporal segments.
        
        Args:
            attention_weights: Attention weights (time_steps, num_leads)
            threshold: Threshold for importance (relative to max)
            min_length: Minimum segment length
        
        Returns:
            List of (start_idx, end_idx) tuples
        
        Implements:
            - Requirement 8.3: Important segments detection
        """
        # Average attention across leads
        temporal_attention = attention_weights.mean(axis=1)
        
        # Normalize to [0, 1]
        temporal_attention = (temporal_attention - temporal_attention.min()) / \
                            (temporal_attention.max() - temporal_attention.min() + 1e-8)
        
        # Threshold
        important_mask = temporal_attention > threshold
        
        # Find continuous segments
        segments = []
        start = None
        
        for i, is_important in enumerate(important_mask):
            if is_important and start is None:
                start = i
            elif not is_important and start is not None:
                if i - start >= min_length:
                    segments.append((start, i))
                start = None
        
        # Handle last segment
        if start is not None and len(important_mask) - start >= min_length:
            segments.append((start, len(important_mask)))
        
        return segments
    
    def visualize_ecg_attention(self,
                               ecg_signal: np.ndarray,
                               attention_weights: np.ndarray,
                               output_path: str,
                               sampling_rate: int = 500,
                               highlight_threshold: float = 0.5) -> str:
        """
        Visualize ECG with attention overlay.
        
        Args:
            ecg_signal: ECG signal (12, time_steps)
            attention_weights: Attention weights (time_steps, 12)
            output_path: Path to save visualization
            sampling_rate: Sampling rate in Hz
            highlight_threshold: Threshold for highlighting
        
        Returns:
            Path to saved visualization
        
        Implements:
            - Requirement 8.2: Attention visualization
        """
        num_leads = ecg_signal.shape[0]
        time_steps = ecg_signal.shape[1]
        time_axis = np.arange(time_steps) / sampling_rate  # Convert to seconds
        
        # Create figure with subplots for each lead
        fig, axes = plt.subplots(num_leads, 1, figsize=(15, 12), sharex=True)
        
        if num_leads == 1:
            axes = [axes]
        
        for i, (ax, lead_name) in enumerate(zip(axes, self.lead_names)):
            # Plot ECG signal
            ax.plot(time_axis, ecg_signal[i], 'k-', linewidth=0.8, alpha=0.7)
            
            # Overlay attention as background color
            attention_lead = attention_weights[:, i]
            
            # Normalize attention for this lead
            att_norm = (attention_lead - attention_lead.min()) / \
                      (attention_lead.max() - attention_lead.min() + 1e-8)
            
            # Create colored background
            for j in range(len(time_axis) - 1):
                if att_norm[j] > highlight_threshold:
                    ax.axvspan(
                        time_axis[j],
                        time_axis[j + 1],
                        alpha=att_norm[j] * 0.3,
                        color='red'
                    )
            
            # Formatting
            ax.set_ylabel(lead_name, fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_ylim(ecg_signal[i].min() - 0.5, ecg_signal[i].max() + 0.5)
        
        # Set common xlabel
        axes[-1].set_xlabel('Time (seconds)', fontsize=12)
        
        # Title
        fig.suptitle('ECG Signal with Attention Weights', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def visualize_lead_importance(self,
                                 lead_importance: Dict[str, float],
                                 output_path: str) -> str:
        """
        Visualize lead importance as bar chart.
        
        Args:
            lead_importance: Dictionary of lead importance scores
            output_path: Path to save visualization
        
        Returns:
            Path to saved visualization
        """
        leads = list(lead_importance.keys())
        scores = list(lead_importance.values())
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bar chart
        colors = plt.cm.Reds(np.array(scores) / max(scores))
        bars = ax.barh(leads, scores, color=colors, alpha=0.8)
        
        # Add value labels
        for bar, score in zip(bars, scores):
            width = bar.get_width()
            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f'{score:.3f}',
                ha='left',
                va='center',
                fontsize=9
            )
        
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title('ECG Lead Importance', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def visualize_temporal_attention(self,
                                    attention_weights: np.ndarray,
                                    output_path: str,
                                    sampling_rate: int = 500) -> str:
        """
        Visualize temporal attention pattern.
        
        Args:
            attention_weights: Attention weights (time_steps, num_leads)
            output_path: Path to save visualization
            sampling_rate: Sampling rate in Hz
        
        Returns:
            Path to saved visualization
        """
        # Average across leads
        temporal_attention = attention_weights.mean(axis=1)
        time_axis = np.arange(len(temporal_attention)) / sampling_rate
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Plot temporal attention
        ax.fill_between(time_axis, temporal_attention, alpha=0.6, color='#ff6b6b')
        ax.plot(time_axis, temporal_attention, 'r-', linewidth=1.5)
        
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Attention Weight', fontsize=12)
        ax.set_title('Temporal Attention Pattern', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def analyze(self,
               model: torch.nn.Module,
               ecg_signal: torch.Tensor,
               ecg_signal_np: np.ndarray) -> AttentionResult:
        """
        Complete attention analysis.
        
        Args:
            model: ECG model
            ecg_signal: ECG signal tensor (1, 12, 5000)
            ecg_signal_np: ECG signal numpy (12, 5000)
        
        Returns:
            AttentionResult with all analysis
        """
        # Extract attention weights
        attention_weights = self.extract_attention(model, ecg_signal)
        
        # Compute lead importance
        lead_importance = self.compute_lead_importance(attention_weights)
        
        # Detect important segments
        important_segments = self.detect_important_segments(attention_weights)
        
        return AttentionResult(
            attention_weights=attention_weights,
            lead_importance=lead_importance,
            important_segments=important_segments,
            ecg_signal=ecg_signal_np
        )

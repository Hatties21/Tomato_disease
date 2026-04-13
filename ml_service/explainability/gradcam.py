"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for X-ray Explainability

Provides visual explanations for X-ray branch predictions by highlighting
regions of the image that contribute most to the cardiac risk assessment.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class GradCAMResult:
    """Grad-CAM analysis result"""
    heatmap: np.ndarray  # Heatmap (H, W) in range [0, 1]
    overlay: np.ndarray  # Overlay image (H, W, 3) in range [0, 255]
    cardiac_region: Optional[Tuple[int, int, int, int]]  # (x_min, y_min, x_max, y_max)


class GradCAM:
    """
    Grad-CAM implementation for CNN models.
    
    Implements:
    - Requirement 7.1: Grad-CAM heatmap generation
    - Requirement 7.2: Overlay with configurable alpha
    - Requirement 7.3: Cardiac region detection
    - Requirement 7.4: Heatmap visualization
    - Property 17: Grad-CAM Heatmap Generation
    - Property 18: Grad-CAM Alpha Configuration
    """
    
    def __init__(self, model: torch.nn.Module, target_layer: str = 'layer4'):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model (e.g., ResNet)
            target_layer: Name of target layer for Grad-CAM
        """
        self.model = model
        self.model.eval()
        
        # Find target layer
        self.target_layer = self._find_layer(target_layer)
        
        # Hooks for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _find_layer(self, layer_name: str):
        """Find target layer in model"""
        # For ResNet models
        if hasattr(self.model, 'backbone'):
            model = self.model.backbone
        else:
            model = self.model
        
        # Try to find layer
        if hasattr(model, layer_name):
            return getattr(model, layer_name)
        
        # Default to last conv layer
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target = module
        
        return target
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_heatmap(self, 
                        input_tensor: torch.Tensor,
                        target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index (None for highest scoring class)
        
        Returns:
            Heatmap array (H, W) in range [0, 1]
        
        Implements:
            - Property 17: Grad-CAM Heatmap Generation
        """
        # Forward pass
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item() if output.dim() > 1 else 0
        
        # Backward pass
        if output.dim() == 1:
            # Binary classification (single output)
            output.backward()
        else:
            # Multi-class classification
            one_hot = torch.zeros_like(output)
            one_hot[0][target_class] = 1
            output.backward(gradient=one_hot)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Compute weights (global average pooling of gradients)
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def create_overlay(self,
                      original_image: np.ndarray,
                      heatmap: np.ndarray,
                      alpha: float = 0.4,
                      colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """
        Create overlay of heatmap on original image.
        
        Args:
            original_image: Original image (H, W, 3) in range [0, 255]
            heatmap: Heatmap (H', W') in range [0, 1]
            alpha: Transparency of heatmap overlay (0.0 to 1.0)
            colormap: OpenCV colormap
        
        Returns:
            Overlay image (H, W, 3) in range [0, 255]
        
        Implements:
            - Requirement 7.2: Overlay with configurable alpha
            - Property 18: Grad-CAM Alpha Configuration
        """
        # Validate alpha
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"Alpha must be in [0.0, 1.0], got {alpha}")
        
        # Resize heatmap to match original image
        h, w = original_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        
        # Convert heatmap to RGB using colormap
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8),
            colormap
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Ensure original image is uint8
        if original_image.dtype != np.uint8:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Blend images
        overlay = cv2.addWeighted(
            original_image,
            1 - alpha,
            heatmap_colored,
            alpha,
            0
        )
        
        return overlay
    
    def detect_cardiac_region(self,
                             heatmap: np.ndarray,
                             threshold: float = 0.5) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect cardiac region from heatmap.
        
        Args:
            heatmap: Heatmap (H, W) in range [0, 1]
            threshold: Threshold for binarization
        
        Returns:
            Bounding box (x_min, y_min, x_max, y_max) or None
        
        Implements:
            - Requirement 7.3: Cardiac region detection
        """
        # Threshold heatmap
        binary = (heatmap > threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return None
        
        # Find largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        return (x, y, x + w, y + h)
    
    def __call__(self,
                input_tensor: torch.Tensor,
                original_image: np.ndarray,
                alpha: float = 0.4,
                detect_region: bool = True) -> GradCAMResult:
        """
        Generate complete Grad-CAM analysis.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            original_image: Original image (H, W, 3) in range [0, 255]
            alpha: Transparency of overlay
            detect_region: Whether to detect cardiac region
        
        Returns:
            GradCAMResult with heatmap, overlay, and region
        """
        # Generate heatmap
        heatmap = self.generate_heatmap(input_tensor)
        
        # Create overlay
        overlay = self.create_overlay(original_image, heatmap, alpha)
        
        # Detect cardiac region
        cardiac_region = None
        if detect_region:
            cardiac_region = self.detect_cardiac_region(heatmap)
        
        return GradCAMResult(
            heatmap=heatmap,
            overlay=overlay,
            cardiac_region=cardiac_region
        )


class CardiacGradCAM:
    """
    Wrapper class for cardiac-specific Grad-CAM analysis.
    
    Implements:
    - Requirement 7.5: Integration with cardiac risk pipeline
    """
    
    def __init__(self, model: torch.nn.Module):
        """
        Initialize Cardiac Grad-CAM.
        
        Args:
            model: Cardiac X-ray model
        """
        self.gradcam = GradCAM(model, target_layer='layer4')
    
    def generate_cardiac_heatmap(self,
                                input_tensor: torch.Tensor,
                                original_image: np.ndarray,
                                output_path: str,
                                alpha: float = 0.4) -> str:
        """
        Generate and save cardiac heatmap.
        
        Args:
            input_tensor: Input image tensor
            original_image: Original image
            output_path: Path to save overlay
            alpha: Transparency
        
        Returns:
            Path to saved overlay
        
        Implements:
            - Requirement 7.4: Heatmap visualization
        """
        # Generate Grad-CAM
        result = self.gradcam(input_tensor, original_image, alpha=alpha)
        
        # Draw bounding box if region detected
        overlay_with_box = result.overlay.copy()
        if result.cardiac_region:
            x_min, y_min, x_max, y_max = result.cardiac_region
            cv2.rectangle(
                overlay_with_box,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )
        
        # Save overlay
        cv2.imwrite(output_path, cv2.cvtColor(overlay_with_box, cv2.COLOR_RGB2BGR))
        
        return output_path
    
    def get_cardiac_region(self,
                          input_tensor: torch.Tensor,
                          original_image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Get cardiac region bounding box.
        
        Args:
            input_tensor: Input image tensor
            original_image: Original image
        
        Returns:
            Bounding box (x_min, y_min, x_max, y_max) or None
        """
        result = self.gradcam(input_tensor, original_image)
        return result.cardiac_region

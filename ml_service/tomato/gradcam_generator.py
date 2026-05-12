"""
Grad-CAM Generator for Tomato Disease Detection

This module generates Grad-CAM (Gradient-weighted Class Activation Mapping) heatmaps
to visualize which regions of the image the model focuses on for classification.

Requirements: 4.1, 4.2, 4.5
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import time

from config import (
    HEATMAPS_DIR,
    IMAGE_SIZE,
    HEATMAP_COLORMAP,
    HEATMAP_ALPHA,
    get_gradcam_target_layer
)
from preprocessing import load_and_preprocess_image, get_inference_transforms


class GradCAM:
    """
    Grad-CAM implementation for CNN models
    
    Generates heatmaps showing which regions of the input image
    are most important for the model's prediction.
    
    Improvements:
    - Hybrid weighting (average + max pooling)
    - Non-linear enhancement for sharper focus
    - Multi-level thresholding
    """
    
    def __init__(self, model, target_layer=None):
        """
        Initialize Grad-CAM
        
        Args:
            model: PyTorch model
            target_layer: Name of target layer (default: from config)
        """
        self.model = model
        self.model.eval()
        
        # Get target layer
        if target_layer is None:
            target_layer = get_gradcam_target_layer()
        
        self.target_layer_name = target_layer
        self.target_layer = self._get_layer_by_name(target_layer)
        
        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        self._register_hooks()
    
    def _get_layer_by_name(self, layer_name):
        """
        Get layer by name from model
        
        Args:
            layer_name: Dot-separated layer name (e.g., "features.denseblock4")
            
        Returns:
            torch.nn.Module: Target layer
        """
        parts = layer_name.split('.')
        layer = self.model
        
        for part in parts:
            layer = getattr(layer, part)
        
        return layer
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layer"""
        
        def forward_hook(module, input, output):
            """Save activations from forward pass"""
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            """Save gradients from backward pass"""
            self.gradients = grad_output[0].detach()
        
        # Register hooks
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate(self, image_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap with improved focus
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target class index (default: predicted class)
            
        Returns:
            np.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        # Forward pass
        self.model.zero_grad()
        output = self.model(image_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Get activations and gradients
        activations = self.activations  # (1, C, H, W)
        gradients = self.gradients      # (1, C, H, W)
        
        # IMPROVED: Use both global average pooling AND global max pooling
        # This helps capture both average importance and peak importance
        weights_avg = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        weights_max = torch.max(gradients.view(gradients.size(0), gradients.size(1), -1), dim=2)[0]
        weights_max = weights_max.unsqueeze(-1).unsqueeze(-1)  # (1, C, 1, 1)
        
        # Combine average and max weights (70% avg, 30% max for stability)
        weights = 0.7 * weights_avg + 0.3 * weights_max
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, H, W)
        
        # Apply ReLU (only positive contributions)
        cam = F.relu(cam)
        
        # IMPROVED: Apply guided backpropagation style filtering
        # Zero out very small activations to reduce noise
        cam = cam.squeeze().cpu().numpy()
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        # IMPROVED: Apply non-linear transformation to enhance high-activation regions
        # This makes the focus sharper on important areas
        cam = np.power(cam, 1.5)  # Exponential enhancement
        
        return cam
    
    def generate_heatmap(self, image_tensor, target_class=None, resize_to=None):
        """
        Generate Grad-CAM heatmap and resize to target size with noise reduction
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target class index (default: predicted class)
            resize_to: Target size (H, W) (default: IMAGE_SIZE)
            
        Returns:
            np.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        # Generate CAM
        cam = self.generate(image_tensor, target_class)
        
        # Resize to target size
        if resize_to is None:
            resize_to = (IMAGE_SIZE, IMAGE_SIZE)
        
        cam_resized = cv2.resize(cam, resize_to)
        
        # IMPROVED: Apply Gaussian blur to reduce noise and create smoother regions
        # This helps focus on larger disease regions rather than scattered pixels
        cam_resized = cv2.GaussianBlur(cam_resized, (5, 5), 0)
        
        # Re-normalize after blur
        if cam_resized.max() > 0:
            cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min())
        
        return cam_resized


class GradCAMVisualizer:
    """
    Visualizer for Grad-CAM heatmaps
    
    Creates colored heatmaps and overlays them on original images.
    """
    
    def __init__(self, colormap=None, alpha=None):
        """
        Initialize visualizer
        
        Args:
            colormap: OpenCV colormap (default: from config)
            alpha: Overlay transparency (default: from config)
        """
        self.colormap = self._get_colormap(colormap or HEATMAP_COLORMAP)
        self.alpha = alpha if alpha is not None else HEATMAP_ALPHA
    
    def _get_colormap(self, colormap_name):
        """
        Get OpenCV colormap by name
        
        Args:
            colormap_name: Colormap name ("jet", "viridis", "hot", etc.)
            
        Returns:
            int: OpenCV colormap constant
        """
        colormap_dict = {
            'jet': cv2.COLORMAP_JET,
            'viridis': cv2.COLORMAP_VIRIDIS,
            'hot': cv2.COLORMAP_HOT,
            'cool': cv2.COLORMAP_COOL,
            'rainbow': cv2.COLORMAP_RAINBOW,
            'bone': cv2.COLORMAP_BONE,
        }
        
        return colormap_dict.get(colormap_name.lower(), cv2.COLORMAP_JET)
    
    def apply_colormap(self, heatmap):
        """
        Apply colormap to heatmap
        
        Args:
            heatmap: Grayscale heatmap (H, W) with values in [0, 1]
            
        Returns:
            np.ndarray: Colored heatmap (H, W, 3) in RGB
        """
        # Convert to uint8
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        
        # Apply colormap (returns BGR)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, self.colormap)
        
        # Convert BGR to RGB
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        
        return colored_heatmap
    
    def overlay_heatmap(self, image, heatmap):
        """
        Overlay heatmap on original image
        
        Args:
            image: Original image (H, W, 3) in RGB, values in [0, 255]
            heatmap: Colored heatmap (H, W, 3) in RGB, values in [0, 255]
            
        Returns:
            np.ndarray: Overlayed image (H, W, 3) in RGB
        """
        # Ensure same size
        if image.shape[:2] != heatmap.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Blend images (higher alpha for more visible heatmap)
        overlay = cv2.addWeighted(
            image.astype(np.uint8),
            1 - self.alpha,
            heatmap.astype(np.uint8),
            self.alpha,
            0
        )
        
        return overlay
    
    def save_visualization(self, image_path, heatmap, output_dir=None, prefix="gradcam"):
        """
        Save heatmap and overlay visualizations
        
        Args:
            image_path: Path to original image
            heatmap: Grayscale heatmap (H, W) with values in [0, 1]
            output_dir: Output directory (default: HEATMAPS_DIR)
            prefix: Filename prefix (default: "gradcam")
            
        Returns:
            dict: Paths to saved images
                {
                    "heatmap_path": str,
                    "overlay_path": str,
                    "original_size": tuple
                }
        """
        # Create output directory
        if output_dir is None:
            output_dir = HEATMAPS_DIR
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load original image
        original_image = Image.open(image_path).convert('RGB')
        original_size = original_image.size  # (W, H)
        original_array = np.array(original_image)
        
        # Resize heatmap to original size (use CUBIC to preserve edges better than LINEAR)
        heatmap_resized = cv2.resize(heatmap, original_size, interpolation=cv2.INTER_CUBIC)
        
        # IMPROVED: Multi-level thresholding for better focus
        # Step 1: Remove very weak activations (bottom 40%)
        threshold_low = np.percentile(heatmap_resized, 40)
        heatmap_resized[heatmap_resized < threshold_low] = 0
        
        # Step 2: Normalize again after removing weak activations
        if heatmap_resized.max() > 0:
            heatmap_resized = heatmap_resized / heatmap_resized.max()
        
        # Step 3: Apply sigmoid-like transformation to enhance mid-high values
        # This creates sharper boundaries between important and unimportant regions
        heatmap_resized = 1 / (1 + np.exp(-10 * (heatmap_resized - 0.5)))
        
        # Step 4: Final normalization
        if heatmap_resized.max() > 0:
            heatmap_resized = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min())
        
        # Apply colormap
        colored_heatmap = self.apply_colormap(heatmap_resized)
        
        # Create overlay
        overlay = self.overlay_heatmap(original_array, colored_heatmap)
        
        # Generate filenames
        timestamp = int(time.time() * 1000)
        image_name = Path(image_path).stem
        heatmap_filename = f"{prefix}_{image_name}_{timestamp}.png"
        overlay_filename = f"{prefix}_overlay_{image_name}_{timestamp}.png"
        
        heatmap_path = output_dir / heatmap_filename
        overlay_path = output_dir / overlay_filename
        
        # Save images
        Image.fromarray(colored_heatmap).save(heatmap_path)
        Image.fromarray(overlay).save(overlay_path)
        
        return {
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "original_size": original_size
        }


# ============================================================================
# Convenience Functions
# ============================================================================

def generate_gradcam(model, image_path, target_class=None, save=True, output_dir=None):
    """
    Generate Grad-CAM heatmap for an image
    
    Args:
        model: PyTorch model
        image_path: Path to image file
        target_class: Target class index (default: predicted class)
        save: Whether to save visualizations (default: True)
        output_dir: Output directory (default: HEATMAPS_DIR)
        
    Returns:
        dict: Result with heatmap and paths
            {
                "heatmap": np.ndarray,
                "target_class": int,
                "heatmap_path": str (if save=True),
                "overlay_path": str (if save=True),
                "generation_time": float
            }
    """
    start_time = time.time()
    
    # Load and preprocess image
    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    
    # Generate Grad-CAM
    gradcam = GradCAM(model)
    heatmap = gradcam.generate_heatmap(image_tensor, target_class)
    
    # Get actual target class
    if target_class is None:
        with torch.no_grad():
            output = model(image_tensor)
            target_class = output.argmax(dim=1).item()
    
    result = {
        "heatmap": heatmap,
        "target_class": target_class,
        "generation_time": time.time() - start_time
    }
    
    # Save visualizations
    if save:
        visualizer = GradCAMVisualizer()
        paths = visualizer.save_visualization(image_path, heatmap, output_dir)
        result.update(paths)
    
    return result


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    import sys
    from classifier import get_classifier
    
    print("=" * 80)
    print("Grad-CAM Generator - Test")
    print("=" * 80)
    
    # Check if image path provided
    if len(sys.argv) < 2:
        print("\n💡 Usage: python gradcam_generator.py <image_path>")
        print("Example: python gradcam_generator.py test_image.jpg")
        sys.exit(0)
    
    image_path = sys.argv[1]
    
    # Load classifier
    print(f"\n📁 Image: {image_path}")
    print("🔧 Loading classifier...")
    
    try:
        classifier = get_classifier()
        
        # Generate Grad-CAM
        print("🎨 Generating Grad-CAM...")
        result = generate_gradcam(classifier.model, image_path)
        
        print("\n" + "=" * 80)
        print("GRAD-CAM RESULT")
        print("=" * 80)
        print(f"Target Class: {result['target_class']}")
        print(f"Heatmap Shape: {result['heatmap'].shape}")
        print(f"Heatmap Range: [{result['heatmap'].min():.3f}, {result['heatmap'].max():.3f}]")
        print(f"Generation Time: {result['generation_time']:.3f}s")
        
        if 'heatmap_path' in result:
            print(f"\n📁 Saved Files:")
            print(f"   Heatmap: {result['heatmap_path']}")
            print(f"   Overlay: {result['overlay_path']}")
        
        print("=" * 80)
        print("✅ Grad-CAM generated successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

"""
Improved Grad-CAM with Disease Region Focus

This module improves Grad-CAM to focus specifically on disease regions
by using hierarchical attention and multi-scale feature aggregation.

Key improvements:
1. Hierarchical attention (focus on diseased regions first)
2. Multi-scale feature aggregation (capture both local and global patterns)
3. Disease-specific attention maps
4. Suppression of healthy leaf regions
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import time

try:
    from config import HEATMAPS_DIR, IMAGE_SIZE, HEATMAP_COLORMAP, HEATMAP_ALPHA
except ImportError:
    # Fallback if config doesn't have these
    HEATMAPS_DIR = Path("heatmaps")
    IMAGE_SIZE = 224
    HEATMAP_COLORMAP = "jet"
    HEATMAP_ALPHA = 0.5

from preprocessing import load_and_preprocess_image, get_inference_transforms


class ImprovedGradCAM:
    """
    Improved Grad-CAM with hierarchical attention
    
    Focuses specifically on disease regions by:
    1. Using multiple feature layers (multi-scale)
    2. Applying disease-specific attention
    3. Suppressing healthy regions
    """
    
    def __init__(self, model, target_layers=None):
        """
        Initialize Improved Grad-CAM
        
        Args:
            model: PyTorch model
            target_layers: List of layer names for multi-scale (default: auto-detect)
        """
        self.model = model
        self.model.eval()
        
        # Multi-scale target layers
        if target_layers is None:
            # For DenseNet121: use multiple dense blocks
            target_layers = [
                'features.denseblock4',  # High-level features
                'features.denseblock3',  # Mid-level features
            ]
        
        self.target_layers = []
        self.activations = {}
        self.gradients = {}
        
        # Register hooks for all target layers
        for layer_name in target_layers:
            layer = self._get_layer_by_name(layer_name)
            self.target_layers.append((layer_name, layer))
            self._register_hooks(layer_name, layer)
    
    def _get_layer_by_name(self, layer_name):
        """Get layer by name from model"""
        parts = layer_name.split('.')
        layer = self.model
        for part in parts:
            layer = getattr(layer, part)
        return layer
    
    def _register_hooks(self, layer_name, layer):
        """Register forward and backward hooks"""
        
        def forward_hook(module, input, output):
            self.activations[layer_name] = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients[layer_name] = grad_output[0].detach()
        
        layer.register_forward_hook(forward_hook)
        layer.register_full_backward_hook(backward_hook)
    
    def generate_multiscale(self, image_tensor, target_class=None):
        """
        Generate multi-scale Grad-CAM heatmap
        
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
        
        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Generate CAM for each scale
        cams = []
        weights_list = []
        
        for layer_name, layer in self.target_layers:
            activations = self.activations[layer_name]  # (1, C, H, W)
            gradients = self.gradients[layer_name]      # (1, C, H, W)
            
            # Compute weights (global average pooling of gradients)
            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            
            # Weighted combination
            cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, H, W)
            cam = F.relu(cam)
            
            # Normalize
            cam = cam.squeeze().cpu().numpy()
            if cam.max() > 0:
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            
            cams.append(cam)
            
            # Weight for this scale (higher layers get more weight)
            scale_weight = 1.0 / (len(self.target_layers))
            weights_list.append(scale_weight)
        
        # Resize all CAMs to same size (use largest)
        target_size = max([cam.shape for cam in cams], key=lambda x: x[0] * x[1])
        cams_resized = []
        
        for cam in cams:
            if cam.shape != target_size:
                cam_resized = cv2.resize(cam, (target_size[1], target_size[0]))
            else:
                cam_resized = cam
            cams_resized.append(cam_resized)
        
        # Weighted combination of multi-scale CAMs
        combined_cam = np.zeros_like(cams_resized[0])
        for cam, weight in zip(cams_resized, weights_list):
            combined_cam += weight * cam
        
        # Normalize
        if combined_cam.max() > 0:
            combined_cam = (combined_cam - combined_cam.min()) / (combined_cam.max() - combined_cam.min())
        
        # Apply non-linear enhancement (focus on high-activation regions)
        combined_cam = np.power(combined_cam, 1.2)
        
        return combined_cam
    
    def generate_disease_focused(self, image_tensor, target_class=None, healthy_class_idx=0):
        """
        Generate disease-focused Grad-CAM
        
        This version suppresses healthy regions by comparing
        activations for disease class vs healthy class.
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target disease class (default: predicted)
            healthy_class_idx: Index of healthy class (default: 0)
        
        Returns:
            np.ndarray: Disease-focused heatmap (H, W)
        """
        # Generate CAM for disease class
        disease_cam = self.generate_multiscale(image_tensor, target_class)
        
        # Generate CAM for healthy class
        healthy_cam = self.generate_multiscale(image_tensor, healthy_class_idx)
        
        # Suppress regions that activate for healthy class
        # Disease-specific regions = disease_cam - healthy_cam
        disease_focused = disease_cam - 0.5 * healthy_cam
        disease_focused = np.clip(disease_focused, 0, 1)
        
        # Normalize
        if disease_focused.max() > 0:
            disease_focused = (disease_focused - disease_focused.min()) / (disease_focused.max() - disease_focused.min())
        
        # Apply strong non-linear enhancement
        disease_focused = np.power(disease_focused, 1.5)
        
        return disease_focused
    
    def generate_heatmap(self, image_tensor, target_class=None, mode='disease_focused', resize_to=None):
        """
        Generate improved Grad-CAM heatmap
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target class index (default: predicted class)
            mode: 'multiscale' or 'disease_focused' (default: 'disease_focused')
            resize_to: Target size (H, W) (default: IMAGE_SIZE)
        
        Returns:
            np.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        # Generate CAM based on mode
        if mode == 'disease_focused':
            cam = self.generate_disease_focused(image_tensor, target_class)
        else:
            cam = self.generate_multiscale(image_tensor, target_class)
        
        # Resize to target size
        if resize_to is None:
            resize_to = (IMAGE_SIZE, IMAGE_SIZE)
        
        cam_resized = cv2.resize(cam, resize_to)
        
        # Apply Gaussian blur for smoother regions
        cam_resized = cv2.GaussianBlur(cam_resized, (7, 7), 0)
        
        # Re-normalize
        if cam_resized.max() > 0:
            cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min())
        
        # Apply adaptive thresholding to remove noise
        # Keep only top 60% of activations
        threshold = np.percentile(cam_resized, 40)
        cam_resized[cam_resized < threshold] = 0
        
        # Final normalization
        if cam_resized.max() > 0:
            cam_resized = cam_resized / cam_resized.max()
        
        return cam_resized


def generate_improved_gradcam(model, image_path, target_class=None, mode='disease_focused', save=True, output_dir=None):
    """
    Generate improved Grad-CAM heatmap
    
    Args:
        model: PyTorch model
        image_path: Path to image file
        target_class: Target class index (default: predicted class)
        mode: 'multiscale' or 'disease_focused'
        save: Whether to save visualizations
        output_dir: Output directory
    
    Returns:
        dict: Result with heatmap and paths
    """
    start_time = time.time()
    
    # Load and preprocess image
    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    
    # Generate improved Grad-CAM
    gradcam = ImprovedGradCAM(model)
    heatmap = gradcam.generate_heatmap(image_tensor, target_class, mode=mode)
    
    # Get actual target class
    if target_class is None:
        with torch.no_grad():
            output = model(image_tensor)
            target_class = output.argmax(dim=1).item()
    
    result = {
        "heatmap": heatmap,
        "target_class": target_class,
        "mode": mode,
        "generation_time": time.time() - start_time
    }
    
    # Save visualizations
    if save:
        try:
            from gradcam_generator import GradCAMVisualizer
            visualizer = GradCAMVisualizer()
            
            # Use output_dir or default to HEATMAPS_DIR
            if output_dir is None:
                output_dir = HEATMAPS_DIR
            
            paths = visualizer.save_visualization(image_path, heatmap, output_dir, prefix=f"improved_gradcam_{mode}")
            result.update(paths)
        except Exception as e:
            # If save fails, continue without saving
            result["save_error"] = str(e)
    
    return result


if __name__ == "__main__":
    import sys
    from classifier import get_classifier
    
    print("=" * 80)
    print("Improved Grad-CAM - Test")
    print("=" * 80)
    
    if len(sys.argv) < 2:
        print("\n💡 Usage: python improved_gradcam.py <image_path> [mode]")
        print("Modes: multiscale, disease_focused (default)")
        exit(0)
    
    image_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else 'disease_focused'
    
    print(f"\n📁 Image: {image_path}")
    print(f"🎨 Mode: {mode}")
    print("🔧 Loading classifier...")
    
    try:
        classifier = get_classifier()
        
        print("🎨 Generating improved Grad-CAM...")
        result = generate_improved_gradcam(classifier.model, image_path, mode=mode)
        
        print("\n" + "=" * 80)
        print("RESULT")
        print("=" * 80)
        print(f"Target Class: {result['target_class']}")
        print(f"Mode: {result['mode']}")
        print(f"Generation Time: {result['generation_time']:.3f}s")
        
        if 'heatmap_path' in result:
            print(f"\n📁 Saved:")
            print(f"   {result['heatmap_path']}")
            print(f"   {result['overlay_path']}")
        
        print("=" * 80)
        print("✅ Done!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

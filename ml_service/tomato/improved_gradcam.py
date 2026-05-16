"""
Improved Grad-CAM with Disease Region Focus

Uses pytorch-grad-cam library for multi-scale and disease-focused heatmaps.
Disease-focused mode subtracts healthy class activations to highlight only disease regions.
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import time

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

try:
    from config import HEATMAPS_DIR, IMAGE_SIZE, DISEASE_CLASSES
except ImportError:
    HEATMAPS_DIR = Path("heatmaps")
    IMAGE_SIZE = 224
    DISEASE_CLASSES = []

from preprocessing import load_and_preprocess_image, get_inference_transforms


def _get_healthy_class_idx():
    """Get index of Healthy class dynamically"""
    try:
        return DISEASE_CLASSES.index("Healthy")
    except (ValueError, AttributeError):
        return 9  # Fallback


def _get_multiscale_layers(model):
    """Get multiple target layers for multi-scale CAM"""
    layers = []
    try:
        layers.append(model.features.denseblock4)
        layers.append(model.features.denseblock3)
    except AttributeError:
        try:
            from config import get_gradcam_target_layer
            layer_name = get_gradcam_target_layer()
            parts = layer_name.split('.')
            layer = model
            for part in parts:
                layer = getattr(layer, part)
            layers.append(layer)
        except Exception:
            pass
    return layers


class ImprovedGradCAM:
    """
    Improved Grad-CAM using pytorch-grad-cam library.
    
    Supports:
    - Multi-scale: averages CAM from denseblock3 + denseblock4
    - Disease-focused: subtracts healthy class activations
    """
    
    def __init__(self, model, target_layers=None):
        self.model = model
        self.model.eval()
        self.target_layers = target_layers or _get_multiscale_layers(model)
    
    def _generate_cam(self, image_tensor, target_class=None):
        """Generate CAM for a specific class using GradCAM++"""
        targets = None
        if target_class is not None:
            targets = [ClassifierOutputTarget(target_class)]
        
        with GradCAMPlusPlus(model=self.model, target_layers=self.target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=image_tensor,
                targets=targets,
                aug_smooth=True,
                eigen_smooth=True
            )
        return grayscale_cam[0]
    
    def generate_multiscale(self, image_tensor, target_class=None):
        """Generate multi-scale CAM (library handles multi-layer averaging)"""
        return self._generate_cam(image_tensor, target_class)
    
    def generate_disease_focused(self, image_tensor, target_class=None, healthy_class_idx=None):
        """
        Disease-focused CAM: subtracts healthy class activations.
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target disease class (default: predicted)
            healthy_class_idx: Index of healthy class (default: auto-detect)
        
        Returns:
            np.ndarray: Disease-focused heatmap (H, W) [0, 1]
        """
        if healthy_class_idx is None:
            healthy_class_idx = _get_healthy_class_idx()
        
        disease_cam = self._generate_cam(image_tensor, target_class)
        healthy_cam = self._generate_cam(image_tensor, healthy_class_idx)
        
        # Suppress healthy regions
        disease_focused = disease_cam - 0.5 * healthy_cam
        disease_focused = np.clip(disease_focused, 0, 1)
        
        if disease_focused.max() > 0:
            disease_focused = (disease_focused - disease_focused.min()) / (disease_focused.max() - disease_focused.min())
        
        return disease_focused
    
    def generate_heatmap(self, image_tensor, target_class=None, mode='disease_focused', resize_to=None):
        """
        Generate improved heatmap.
        
        Args:
            mode: 'multiscale' or 'disease_focused'
        """
        if mode == 'disease_focused':
            cam = self.generate_disease_focused(image_tensor, target_class)
        else:
            cam = self.generate_multiscale(image_tensor, target_class)
        
        if resize_to is None:
            resize_to = (IMAGE_SIZE, IMAGE_SIZE)
        
        cam_resized = cv2.resize(cam, resize_to)
        
        # Normalize
        if cam_resized.max() > 0:
            cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min())
        
        return cam_resized


def generate_improved_gradcam(model, image_path, target_class=None, mode='disease_focused', save=True, output_dir=None):
    """
    Generate improved Grad-CAM heatmap.
    
    Args:
        model: PyTorch model
        image_path: Path to image file
        target_class: Target class index
        mode: 'multiscale' or 'disease_focused'
        save: Whether to save
        output_dir: Output directory
    
    Returns:
        dict: {"heatmap", "target_class", "mode", "generation_time", ...}
    """
    start_time = time.time()
    
    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    
    gradcam = ImprovedGradCAM(model)
    heatmap = gradcam.generate_heatmap(image_tensor, target_class, mode=mode)
    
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
    
    if save:
        try:
            from gradcam_generator import GradCAMVisualizer
            visualizer = GradCAMVisualizer()
            if output_dir is None:
                output_dir = HEATMAPS_DIR
            paths = visualizer.save_visualization(image_path, heatmap, output_dir, prefix=f"improved_gradcam_{mode}")
            result.update(paths)
        except Exception as e:
            result["save_error"] = str(e)
    
    return result


if __name__ == "__main__":
    import sys
    from classifier import get_classifier
    
    if len(sys.argv) < 2:
        print("Usage: python improved_gradcam.py <image_path> [mode]")
        exit(0)
    
    image_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else 'disease_focused'
    
    try:
        classifier = get_classifier()
        result = generate_improved_gradcam(classifier.model, image_path, mode=mode)
        print(f"Target: {result['target_class']}, Mode: {result['mode']}, Time: {result['generation_time']:.3f}s")
        if 'overlay_path' in result:
            print(f"Saved: {result['overlay_path']}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

"""
Grad-CAM Generator for Tomato Disease Detection

Uses pytorch-grad-cam library (9k+ stars) for robust, production-quality heatmaps.
Supports multiple CAM methods: GradCAM++, EigenCAM, AblationCAM, etc.

References:
- https://github.com/jacobgil/pytorch-grad-cam
"""

import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import time

from pytorch_grad_cam import GradCAMPlusPlus, EigenCAM, GradCAM as LibGradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from config import (
    HEATMAPS_DIR,
    IMAGE_SIZE,
    HEATMAP_COLORMAP,
    HEATMAP_ALPHA,
    get_gradcam_target_layer
)
from preprocessing import load_and_preprocess_image, get_inference_transforms


def _get_target_layers(model):
    """Get target layers for DenseNet121"""
    try:
        return [model.features.denseblock4]
    except AttributeError:
        # Fallback: use config
        layer_name = get_gradcam_target_layer()
        parts = layer_name.split('.')
        layer = model
        for part in parts:
            layer = getattr(layer, part)
        return [layer]


class GradCAM:
    """
    Grad-CAM wrapper using pytorch-grad-cam library.
    
    Supports:
    - GradCAM++ (better localization than standard GradCAM)
    - EigenCAM (no gradient needed, fast and stable)
    - Smoothing via aug_smooth and eigen_smooth
    """
    
    def __init__(self, model, target_layer=None, method='gradcam++'):
        """
        Args:
            model: PyTorch model
            target_layer: Not used (kept for backward compatibility)
            method: 'gradcam++', 'eigencam', or 'gradcam'
        """
        self.model = model
        self.model.eval()
        self.target_layers = _get_target_layers(model)
        self.method = method
    
    def _get_cam_algorithm(self):
        """Get CAM algorithm instance"""
        methods = {
            'gradcam++': GradCAMPlusPlus,
            'eigencam': EigenCAM,
            'gradcam': LibGradCAM,
        }
        algo_class = methods.get(self.method, GradCAMPlusPlus)
        return algo_class(model=self.model, target_layers=self.target_layers)
    
    def generate(self, image_tensor, target_class=None):
        """
        Generate CAM heatmap.
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target class index (default: predicted class)
            
        Returns:
            np.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        targets = None
        if target_class is not None:
            targets = [ClassifierOutputTarget(target_class)]
        
        with self._get_cam_algorithm() as cam:
            grayscale_cam = cam(
                input_tensor=image_tensor,
                targets=targets,
                aug_smooth=True,
                eigen_smooth=True
            )
        
        return grayscale_cam[0]
    
    def generate_heatmap(self, image_tensor, target_class=None, resize_to=None):
        """
        Generate heatmap resized to target size.
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target class index (default: predicted class)
            resize_to: Target size (H, W) tuple
            
        Returns:
            np.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        cam = self.generate(image_tensor, target_class)
        
        if resize_to is None:
            resize_to = (IMAGE_SIZE, IMAGE_SIZE)
        
        cam_resized = cv2.resize(cam, resize_to)
        
        # Normalize
        if cam_resized.max() > 0:
            cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min())
        
        return cam_resized


class GradCAMVisualizer:
    """Visualizer for Grad-CAM heatmaps"""
    
    def __init__(self, colormap=None, alpha=None):
        self.colormap = self._get_colormap(colormap or HEATMAP_COLORMAP)
        self.alpha = alpha if alpha is not None else HEATMAP_ALPHA
    
    def _get_colormap(self, colormap_name):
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
        """Apply colormap to heatmap (H,W) [0,1] -> (H,W,3) RGB [0,255]"""
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, self.colormap)
        return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    
    def overlay_heatmap(self, image, heatmap):
        """Overlay colored heatmap on image"""
        if image.shape[:2] != heatmap.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        return cv2.addWeighted(
            image.astype(np.uint8), 1 - self.alpha,
            heatmap.astype(np.uint8), self.alpha, 0
        )
    
    def save_visualization(self, image_path, heatmap, output_dir=None, prefix="gradcam"):
        """
        Save heatmap and overlay.
        
        Returns:
            dict: {"heatmap_path": str, "overlay_path": str, "original_size": tuple}
        """
        if output_dir is None:
            output_dir = HEATMAPS_DIR
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        original_image = Image.open(image_path).convert('RGB')
        original_size = original_image.size
        original_array = np.array(original_image)
        
        # Resize heatmap to original size
        heatmap_resized = cv2.resize(heatmap, original_size, interpolation=cv2.INTER_CUBIC)
        
        # Normalize
        if heatmap_resized.max() > 0:
            heatmap_resized = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min())
        
        # Apply colormap
        colored_heatmap = self.apply_colormap(heatmap_resized)
        
        # Create overlay using library's method for better quality
        rgb_img = original_array.astype(np.float32) / 255.0
        overlay = show_cam_on_image(rgb_img, heatmap_resized, use_rgb=True, image_weight=1 - self.alpha)
        
        # Save
        timestamp = int(time.time() * 1000)
        image_name = Path(image_path).stem
        heatmap_path = output_dir / f"{prefix}_{image_name}_{timestamp}.png"
        overlay_path = output_dir / f"{prefix}_overlay_{image_name}_{timestamp}.png"
        
        Image.fromarray(colored_heatmap).save(heatmap_path)
        Image.fromarray(overlay).save(overlay_path)
        
        return {
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "original_size": original_size
        }


# ============================================================================
# Convenience Functions (same interface as before)
# ============================================================================

def generate_gradcam(model, image_path, target_class=None, save=True, output_dir=None):
    """
    Generate Grad-CAM heatmap for an image.
    
    Args:
        model: PyTorch model
        image_path: Path to image file
        target_class: Target class index (default: predicted class)
        save: Whether to save visualizations
        output_dir: Output directory
        
    Returns:
        dict: {"heatmap", "target_class", "heatmap_path", "overlay_path", "generation_time"}
    """
    start_time = time.time()
    
    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    
    # Use GradCAM++ with smoothing
    gradcam = GradCAM(model, method='gradcam++')
    heatmap = gradcam.generate_heatmap(image_tensor, target_class)
    
    # Get target class if not specified
    if target_class is None:
        with torch.no_grad():
            output = model(image_tensor)
            target_class = output.argmax(dim=1).item()
    
    result = {
        "heatmap": heatmap,
        "target_class": target_class,
        "generation_time": time.time() - start_time
    }
    
    if save:
        visualizer = GradCAMVisualizer()
        paths = visualizer.save_visualization(image_path, heatmap, output_dir)
        result.update(paths)
    
    return result


if __name__ == "__main__":
    import sys
    from classifier import get_classifier
    
    if len(sys.argv) < 2:
        print("Usage: python gradcam_generator.py <image_path>")
        sys.exit(0)
    
    image_path = sys.argv[1]
    print(f"Image: {image_path}")
    print("Loading classifier...")
    
    try:
        classifier = get_classifier()
        print("Generating Grad-CAM++ ...")
        result = generate_gradcam(classifier.model, image_path)
        
        print(f"Target Class: {result['target_class']}")
        print(f"Heatmap Shape: {result['heatmap'].shape}")
        print(f"Time: {result['generation_time']:.3f}s")
        if 'overlay_path' in result:
            print(f"Saved: {result['overlay_path']}")
        print("Done!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

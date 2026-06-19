"""
Grad-CAM generator for Tomato Disease Detection.

This implementation is self-contained so the ML service can generate heatmaps
without requiring an optional external Grad-CAM package at import time.
"""

from pathlib import Path
import time

import cv2
import numpy as np
import torch
from PIL import Image

from config import (
    HEATMAPS_DIR,
    IMAGE_SIZE,
    HEATMAP_COLORMAP,
    HEATMAP_ALPHA,
    get_gradcam_target_layer,
)
from preprocessing import load_and_preprocess_image, get_inference_transforms


def _resolve_layer(model, layer_name):
    layer = model
    for part in layer_name.split("."):
        layer = getattr(layer, part)
    return layer


def _get_target_layer(model):
    """Resolve the configured target layer, with DenseNet fallback."""
    layer_name = get_gradcam_target_layer()
    try:
        return _resolve_layer(model, layer_name), layer_name
    except AttributeError:
        if hasattr(model, "features") and hasattr(model.features, "denseblock4"):
            return model.features.denseblock4, "features.denseblock4"
        raise


class GradCAM:
    """
    Manual Grad-CAM implementation with forward/backward hooks.
    """

    def __init__(self, model, target_layer=None, method="gradcam"):
        self.model = model
        self.model.eval()
        self.method = method

        if target_layer is None:
            self.target_layer, self.target_layer_name = _get_target_layer(model)
        else:
            self.target_layer = target_layer
            self.target_layer_name = target_layer.__class__.__name__

        self.activations = None
        self.gradients = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def close(self):
        """Remove registered hooks."""
        if getattr(self, "_forward_handle", None) is not None:
            self._forward_handle.remove()
            self._forward_handle = None
        if getattr(self, "_backward_handle", None) is not None:
            self._backward_handle.remove()
            self._backward_handle = None

    def __del__(self):
        self.close()

    def generate(self, image_tensor, target_class=None):
        """
        Generate a normalized Grad-CAM heatmap with values in [0, 1].
        """
        self.activations = None
        self.gradients = None
        self.model.zero_grad(set_to_none=True)

        output = self.model(image_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        score = output[:, target_class].sum()
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        gradients = self.gradients
        activations = self.activations
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=False)
        cam = torch.relu(cam)

        cam_np = cam[0].detach().cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32)

    def generate_heatmap(self, image_tensor, target_class=None, resize_to=None):
        """
        Generate heatmap resized to target size.
        """
        cam = self.generate(image_tensor, target_class)

        if resize_to is None:
            resize_to = (IMAGE_SIZE, IMAGE_SIZE)

        cam_resized = cv2.resize(cam, resize_to)
        if cam_resized.max() > 0:
            cam_resized = (cam_resized - cam_resized.min()) / (
                cam_resized.max() - cam_resized.min()
            )

        return cam_resized.astype(np.float32)


class GradCAMVisualizer:
    """Visualizer for Grad-CAM heatmaps."""

    def __init__(self, colormap=None, alpha=None):
        self.colormap = self._get_colormap(colormap or HEATMAP_COLORMAP)
        self.alpha = alpha if alpha is not None else HEATMAP_ALPHA

    def _get_colormap(self, colormap_name):
        colormap_dict = {
            "jet": cv2.COLORMAP_JET,
            "viridis": cv2.COLORMAP_VIRIDIS,
            "hot": cv2.COLORMAP_HOT,
            "cool": cv2.COLORMAP_COOL,
            "rainbow": cv2.COLORMAP_RAINBOW,
            "bone": cv2.COLORMAP_BONE,
        }
        return colormap_dict.get(colormap_name.lower(), cv2.COLORMAP_JET)

    def apply_colormap(self, heatmap):
        """Apply OpenCV colormap to a [0, 1] heatmap."""
        heatmap_uint8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, self.colormap)
        return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    def overlay_heatmap(self, image, heatmap):
        """Overlay colored heatmap on an image array."""
        if image.shape[:2] != heatmap.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        return cv2.addWeighted(
            image.astype(np.uint8),
            1 - self.alpha,
            heatmap.astype(np.uint8),
            self.alpha,
            0,
        )

    def save_visualization(self, image_path, heatmap, output_dir=None, prefix="gradcam"):
        """
        Save raw heatmap and overlay images.
        """
        if output_dir is None:
            output_dir = HEATMAPS_DIR
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        original_image = Image.open(image_path).convert("RGB")
        original_size = original_image.size
        original_array = np.array(original_image)

        heatmap_resized = cv2.resize(
            heatmap,
            original_size,
            interpolation=cv2.INTER_CUBIC,
        )
        if heatmap_resized.max() > 0:
            heatmap_resized = (heatmap_resized - heatmap_resized.min()) / (
                heatmap_resized.max() - heatmap_resized.min()
            )

        colored_heatmap = self.apply_colormap(heatmap_resized)
        overlay = self.overlay_heatmap(original_array, colored_heatmap)

        timestamp = int(time.time() * 1000)
        image_name = Path(image_path).stem
        heatmap_path = output_dir / f"{prefix}_{image_name}_{timestamp}.png"
        overlay_path = output_dir / f"{prefix}_overlay_{image_name}_{timestamp}.png"

        Image.fromarray(colored_heatmap).save(heatmap_path)
        Image.fromarray(overlay).save(overlay_path)

        return {
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "original_size": original_size,
        }


def generate_gradcam(model, image_path, target_class=None, save=True, output_dir=None):
    """
    Generate a Grad-CAM heatmap for an image.
    """
    start_time = time.time()

    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)

    gradcam = GradCAM(model)
    try:
        heatmap = gradcam.generate_heatmap(image_tensor, target_class)
    finally:
        gradcam.close()

    if target_class is None:
        with torch.no_grad():
            output = model(image_tensor)
            target_class = output.argmax(dim=1).item()

    result = {
        "heatmap": heatmap,
        "target_class": target_class,
        "generation_time": time.time() - start_time,
    }

    if save:
        visualizer = GradCAMVisualizer()
        result.update(visualizer.save_visualization(image_path, heatmap, output_dir))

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
        print("Generating Grad-CAM...")
        output = generate_gradcam(classifier.model, image_path)

        print(f"Target Class: {output['target_class']}")
        print(f"Heatmap Shape: {output['heatmap'].shape}")
        print(f"Time: {output['generation_time']:.3f}s")
        if "overlay_path" in output:
            print(f"Saved: {output['overlay_path']}")
        print("Done.")
    except Exception as exc:
        print(f"Error: {exc}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

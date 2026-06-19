"""
Improved Grad-CAM with disease-region focus.

Builds on the local Grad-CAM implementation instead of requiring an external
Grad-CAM package. Disease-focused mode subtracts healthy-class activation to
highlight likely disease regions.
"""

from pathlib import Path
import time

import cv2
import numpy as np
import torch

try:
    from config import HEATMAPS_DIR, IMAGE_SIZE, DISEASE_CLASSES
except ImportError:
    HEATMAPS_DIR = Path("heatmaps")
    IMAGE_SIZE = 224
    DISEASE_CLASSES = []

from gradcam_generator import GradCAM, GradCAMVisualizer
from preprocessing import load_and_preprocess_image, get_inference_transforms


def _get_healthy_class_idx():
    """Get index of Healthy class dynamically."""
    try:
        return DISEASE_CLASSES.index("Healthy")
    except (ValueError, AttributeError):
        return 9


def _get_multiscale_layers(model):
    """Get target layers for multi-scale CAM."""
    layers = []
    try:
        layers.append(model.features.denseblock4)
        layers.append(model.features.denseblock3)
    except AttributeError:
        try:
            from config import get_gradcam_target_layer

            layer = model
            for part in get_gradcam_target_layer().split("."):
                layer = getattr(layer, part)
            layers.append(layer)
        except Exception:
            pass
    return layers


class ImprovedGradCAM:
    """
    Multi-scale and disease-focused Grad-CAM wrapper.
    """

    def __init__(self, model, target_layers=None):
        self.model = model
        self.model.eval()
        self.target_layers = target_layers or _get_multiscale_layers(model)

    def _generate_cam(self, image_tensor, target_class=None):
        if not self.target_layers:
            gradcam = GradCAM(self.model)
            try:
                return gradcam.generate(image_tensor, target_class)
            finally:
                gradcam.close()

        cams = []
        for layer in self.target_layers:
            gradcam = GradCAM(self.model, target_layer=layer)
            try:
                cams.append(gradcam.generate(image_tensor, target_class))
            finally:
                gradcam.close()

        resized = [
            cv2.resize(cam, (cams[0].shape[1], cams[0].shape[0]))
            for cam in cams
        ]
        combined = np.mean(resized, axis=0)
        if combined.max() > 0:
            combined = (combined - combined.min()) / (combined.max() - combined.min())
        return combined.astype(np.float32)

    def generate_multiscale(self, image_tensor, target_class=None):
        return self._generate_cam(image_tensor, target_class)

    def generate_disease_focused(self, image_tensor, target_class=None, healthy_class_idx=None):
        if healthy_class_idx is None:
            healthy_class_idx = _get_healthy_class_idx()

        disease_cam = self._generate_cam(image_tensor, target_class)
        healthy_cam = self._generate_cam(image_tensor, healthy_class_idx)

        disease_focused = disease_cam - 0.5 * healthy_cam
        disease_focused = np.clip(disease_focused, 0, 1)

        if disease_focused.max() > 0:
            disease_focused = (
                disease_focused - disease_focused.min()
            ) / (disease_focused.max() - disease_focused.min())

        return disease_focused.astype(np.float32)

    def generate_heatmap(self, image_tensor, target_class=None, mode="disease_focused", resize_to=None):
        if mode == "disease_focused":
            cam = self.generate_disease_focused(image_tensor, target_class)
        else:
            cam = self.generate_multiscale(image_tensor, target_class)

        if resize_to is None:
            resize_to = (IMAGE_SIZE, IMAGE_SIZE)

        cam_resized = cv2.resize(cam, resize_to)
        if cam_resized.max() > 0:
            cam_resized = (cam_resized - cam_resized.min()) / (
                cam_resized.max() - cam_resized.min()
            )

        return cam_resized.astype(np.float32)


def generate_improved_gradcam(model, image_path, target_class=None, mode="disease_focused", save=True, output_dir=None):
    """
    Generate improved Grad-CAM heatmap.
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
        "generation_time": time.time() - start_time,
    }

    if save:
        try:
            if output_dir is None:
                output_dir = HEATMAPS_DIR
            paths = GradCAMVisualizer().save_visualization(
                image_path,
                heatmap,
                output_dir,
                prefix=f"improved_gradcam_{mode}",
            )
            result.update(paths)
        except Exception as exc:
            result["save_error"] = str(exc)

    return result


if __name__ == "__main__":
    import sys
    from classifier import get_classifier

    if len(sys.argv) < 2:
        print("Usage: python improved_gradcam.py <image_path> [mode]")
        raise SystemExit(0)

    image_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "disease_focused"

    try:
        classifier = get_classifier()
        output = generate_improved_gradcam(classifier.model, image_path, mode=mode)
        print(
            f"Target: {output['target_class']}, "
            f"Mode: {output['mode']}, "
            f"Time: {output['generation_time']:.3f}s"
        )
        if "overlay_path" in output:
            print(f"Saved: {output['overlay_path']}")
    except Exception as exc:
        print(f"Error: {exc}")
        import traceback

        traceback.print_exc()

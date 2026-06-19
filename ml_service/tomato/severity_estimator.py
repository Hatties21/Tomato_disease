"""
Disease severity estimation from Grad-CAM heatmaps.

Severity is estimated from the percentage of leaf area with high Grad-CAM
activation. If a leaf mask is available, only masked leaf pixels are counted.
"""

import cv2


SEVERITY_THRESHOLDS = {
    "healthy": 5,
    "mild": 20,
    "moderate": 50,
}

SEVERITY_LABELS = {
    "healthy": {"vi": "Khỏe mạnh", "en": "Healthy", "level": 0, "color": "#28a745"},
    "mild": {"vi": "Nhẹ", "en": "Mild", "level": 1, "color": "#ffc107"},
    "moderate": {"vi": "Trung bình", "en": "Moderate", "level": 2, "color": "#fd7e14"},
    "severe": {"vi": "Nặng", "en": "Severe", "level": 3, "color": "#dc3545"},
}


def estimate_severity(heatmap, leaf_mask=None, activation_threshold=0.4):
    """
    Estimate disease severity from a Grad-CAM heatmap.

    Args:
        heatmap: Grad-CAM heatmap with values in [0, 1].
        leaf_mask: Optional binary mask for the leaf region.
        activation_threshold: Minimum activation value to count as affected.

    Returns:
        dict with severity labels, level, affected percentage, and activations.
    """
    if heatmap is None or heatmap.size == 0:
        return _create_result("healthy", 0.0, 0.0, 0.0)

    if heatmap.max() > 0:
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

    if leaf_mask is not None:
        if leaf_mask.shape != heatmap.shape:
            leaf_mask = cv2.resize(leaf_mask, (heatmap.shape[1], heatmap.shape[0]))

        leaf_pixels = leaf_mask > 0.5
        total_leaf_area = leaf_pixels.sum()

        if total_leaf_area == 0:
            return _create_result("healthy", 0.0, 0.0, 0.0)

        affected_pixels = (heatmap * leaf_mask > activation_threshold) & leaf_pixels
        affected_count = affected_pixels.sum()

        affected_percentage = (affected_count / total_leaf_area) * 100
        max_activation = heatmap[leaf_pixels].max() if leaf_pixels.any() else 0.0
        mean_activation = heatmap[leaf_pixels].mean() if leaf_pixels.any() else 0.0
    else:
        total_pixels = heatmap.size
        affected_pixels = heatmap > activation_threshold
        affected_count = affected_pixels.sum()

        affected_percentage = (affected_count / total_pixels) * 100
        max_activation = float(heatmap.max())
        mean_activation = float(heatmap.mean())

    if affected_percentage < SEVERITY_THRESHOLDS["healthy"]:
        severity = "healthy"
    elif affected_percentage < SEVERITY_THRESHOLDS["mild"]:
        severity = "mild"
    elif affected_percentage < SEVERITY_THRESHOLDS["moderate"]:
        severity = "moderate"
    else:
        severity = "severe"

    return _create_result(severity, affected_percentage, max_activation, mean_activation)


def _create_result(severity, affected_percentage, max_activation, mean_activation):
    """Create a standardized severity result."""
    info = SEVERITY_LABELS[severity]
    return {
        "severity": severity,
        "severity_vi": info["vi"],
        "severity_en": info["en"],
        "severity_level": info["level"],
        "severity_color": info["color"],
        "affected_percentage": round(float(affected_percentage), 1),
        "max_activation": round(float(max_activation), 3),
        "mean_activation": round(float(mean_activation), 3),
    }


def estimate_severity_from_image(model, image_path, target_class=None):
    """
    Generate a heatmap and leaf mask, then estimate disease severity.
    """
    from gradcam_generator import GradCAM
    from leaf_masked_gradcam import create_leaf_mask
    from preprocessing import load_and_preprocess_image, get_inference_transforms

    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)

    gradcam = GradCAM(model, method="gradcam++")
    heatmap = gradcam.generate(image_tensor, target_class)

    try:
        leaf_mask = create_leaf_mask(image_path, method="green_detection")
    except Exception:
        leaf_mask = None

    return estimate_severity(heatmap, leaf_mask)

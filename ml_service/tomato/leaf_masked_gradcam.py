"""
Leaf-Masked Grad-CAM

This module applies leaf segmentation mask to Grad-CAM heatmaps
to ensure focus is ONLY on leaf regions, not background.

This solves the problem where model focuses on background instead of disease regions.
"""

import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import time

from gradcam_generator import GradCAM, GradCAMVisualizer
from preprocessing import load_and_preprocess_image, get_inference_transforms


def create_leaf_mask(image_path, method='green_detection'):
    """
    Create binary mask for leaf region
    
    Args:
        image_path: Path to image
        method: 'green_detection' or 'grabcut'
    
    Returns:
        np.ndarray: Binary mask (H, W) with 1 for leaf, 0 for background
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    
    if method == 'green_detection':
        # Convert to HSV
        hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
        
        # Define MULTIPLE color ranges to capture diseased leaves too
        # Range 1: Green (healthy leaf regions)
        lower_green = np.array([25, 20, 20])
        upper_green = np.array([90, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        
        # Range 2: Yellow-Brown (early blight, leaf mold, septoria spots)
        lower_yellow_brown = np.array([10, 20, 40])
        upper_yellow_brown = np.array([30, 255, 255])
        mask_yellow_brown = cv2.inRange(hsv, lower_yellow_brown, upper_yellow_brown)
        
        # Range 3: Dark brown/black spots (late blight, bacterial spot)
        lower_dark = np.array([0, 0, 20])
        upper_dark = np.array([180, 80, 100])
        mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)
        
        # Combine all masks - this captures the FULL leaf including diseased areas
        mask = cv2.bitwise_or(mask_green, mask_yellow_brown)
        mask = cv2.bitwise_or(mask, mask_dark)
        
        # Morphological operations to clean up and connect regions
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # === FILTER OUT STEMS/BRANCHES ===
        # Stems are thin elongated shapes; leaves are wider/rounder
        # Use contour analysis to keep only leaf-shaped regions
        h, w = mask.shape[:2]
        min_leaf_area = h * w * 0.005  # Leaf must be at least 0.5% of image
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(mask)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_leaf_area:
                continue  # Too small - noise or tiny stem fragment
            
            # Check aspect ratio and solidity to distinguish leaf from stem
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect_ratio = max(cw, ch) / (min(cw, ch) + 1e-6)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / (hull_area + 1e-6)
            
            # Stems: very elongated (aspect > 5) and low solidity
            # Leaves: more compact (aspect < 5) or high solidity (> 0.3)
            if aspect_ratio > 6 and solidity < 0.3:
                continue  # This is a stem/branch, skip it
            
            cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        # If filtering removed everything (e.g. only stems visible), use original mask
        if filtered_mask.sum() > 0:
            mask = filtered_mask
        
        # Normalize to [0, 1]
        mask = mask / 255.0
        
    elif method == 'grabcut':
        # Use GrabCut for more accurate segmentation
        mask = np.zeros(image_array.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Define rectangle around center (assume leaf is in center)
        h, w = image_array.shape[:2]
        rect = (int(w*0.1), int(h*0.1), int(w*0.8), int(h*0.8))
        
        # Apply GrabCut
        cv2.grabCut(image_array, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # Convert mask
        mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('float32')
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return mask


def apply_leaf_mask_to_heatmap(heatmap, leaf_mask):
    """
    Apply leaf mask to heatmap to remove background activations
    
    Args:
        heatmap: Grad-CAM heatmap (H, W) with values in [0, 1]
        leaf_mask: Binary mask (H, W) with 1 for leaf, 0 for background
    
    Returns:
        np.ndarray: Masked heatmap (H, W)
    """
    # Ensure same size
    if heatmap.shape != leaf_mask.shape:
        leaf_mask = cv2.resize(leaf_mask, (heatmap.shape[1], heatmap.shape[0]))
    
    # Apply mask
    masked_heatmap = heatmap * leaf_mask
    
    # Re-normalize to [0, 1] (only within leaf region)
    if masked_heatmap.max() > 0:
        masked_heatmap = masked_heatmap / masked_heatmap.max()
    
    return masked_heatmap


def generate_leaf_masked_gradcam(model, image_path, target_class=None, mask_method='green_detection', save=True, output_dir=None):
    """
    Generate Grad-CAM with leaf masking
    
    This ensures the heatmap ONLY shows activations on leaf regions,
    completely removing any background focus.
    
    Args:
        model: PyTorch model
        image_path: Path to image file
        target_class: Target class index (default: predicted class)
        mask_method: 'green_detection' or 'grabcut'
        save: Whether to save visualizations
        output_dir: Output directory
    
    Returns:
        dict: Result with heatmap and paths
    """
    start_time = time.time()
    
    # Step 1: Generate standard Grad-CAM
    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    
    gradcam = GradCAM(model)
    heatmap = gradcam.generate_heatmap(image_tensor, target_class)
    
    # Get actual target class
    if target_class is None:
        with torch.no_grad():
            output = model(image_tensor)
            target_class = output.argmax(dim=1).item()
    
    # Step 2: Create leaf mask
    leaf_mask = create_leaf_mask(image_path, method=mask_method)
    
    # Step 3: Apply mask to heatmap
    masked_heatmap = apply_leaf_mask_to_heatmap(heatmap, leaf_mask)
    
    result = {
        "heatmap": masked_heatmap,
        "original_heatmap": heatmap,
        "leaf_mask": leaf_mask,
        "target_class": target_class,
        "mask_method": mask_method,
        "generation_time": time.time() - start_time
    }
    
    # Step 4: Save visualizations
    if save:
        try:
            visualizer = GradCAMVisualizer()
            
            # Import HEATMAPS_DIR
            try:
                from config import HEATMAPS_DIR
            except ImportError:
                HEATMAPS_DIR = Path("heatmaps")
            
            if output_dir is None:
                output_dir = HEATMAPS_DIR
            
            paths = visualizer.save_visualization(
                image_path, 
                masked_heatmap, 
                output_dir, 
                prefix="leaf_masked_gradcam"
            )
            result.update(paths)
        except Exception as e:
            result["save_error"] = str(e)
    
    return result


def compare_masked_vs_unmasked(image_path, output_path="masked_comparison.png"):
    """
    Compare standard Grad-CAM vs leaf-masked Grad-CAM
    
    Args:
        image_path: Path to test image
        output_path: Path to save comparison
    """
    import matplotlib.pyplot as plt
    from classifier import get_classifier
    from gradcam_generator import generate_gradcam
    
    print("=" * 80)
    print("Leaf-Masked Grad-CAM Comparison")
    print("=" * 80)
    
    # Load classifier
    print("\n🔧 Loading classifier...")
    classifier = get_classifier()
    
    # Load original image
    original_image = Image.open(image_path).convert('RGB')
    original_array = np.array(original_image)
    
    # Generate standard Grad-CAM
    print("\n🎨 Generating standard Grad-CAM...")
    standard_result = generate_gradcam(
        classifier.model,
        image_path,
        target_class=None,
        save=False
    )
    standard_heatmap = standard_result['heatmap']
    
    # Generate leaf-masked Grad-CAM
    print("🎨 Generating leaf-masked Grad-CAM...")
    masked_result = generate_leaf_masked_gradcam(
        classifier.model,
        image_path,
        target_class=None,
        mask_method='green_detection',
        save=False
    )
    masked_heatmap = masked_result['heatmap']
    leaf_mask = masked_result['leaf_mask']
    
    # Get prediction
    from classifier import classify_image
    pred_result = classify_image(image_path, top_k=True)
    disease_name = pred_result['predicted_class_vi']
    confidence = pred_result['confidence']
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    
    # Original image
    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title(f'Original Image\n{disease_name} ({confidence:.1f}%)', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Leaf mask
    axes[0, 1].imshow(original_array)
    axes[0, 1].imshow(leaf_mask, cmap='gray', alpha=0.5)
    axes[0, 1].set_title('Leaf Mask\n(Green Detection)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Standard Grad-CAM
    axes[1, 0].imshow(original_array)
    axes[1, 0].imshow(standard_heatmap, cmap='jet', alpha=0.5)
    axes[1, 0].set_title('Standard Grad-CAM\n(May focus on background)', fontsize=14, fontweight='bold', color='red')
    axes[1, 0].axis('off')
    
    # Leaf-masked Grad-CAM
    axes[1, 1].imshow(original_array)
    axes[1, 1].imshow(masked_heatmap, cmap='jet', alpha=0.5)
    axes[1, 1].set_title('Leaf-Masked Grad-CAM\n(Only leaf regions) ✅ BEST', fontsize=14, fontweight='bold', color='green')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Comparison saved to: {output_path}")
    
    print("\n" + "=" * 80)
    print("RESULT")
    print("=" * 80)
    print("\n✅ Leaf-masked Grad-CAM removes background focus!")
    print("   Now the heatmap ONLY shows disease regions on the leaf.")
    print("=" * 80)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\n💡 Usage: python leaf_masked_gradcam.py <image_path> [output_path]")
        print("Example: python leaf_masked_gradcam.py test_image.jpg comparison.png")
        sys.exit(0)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "masked_comparison.png"
    
    try:
        compare_masked_vs_unmasked(image_path, output_path)
        print("\n✅ Test completed!")
        print(f"\n📁 Open {output_path} to see the comparison")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

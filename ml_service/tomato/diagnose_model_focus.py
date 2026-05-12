"""
Diagnose Model Focus Issues

This script analyzes why the model focuses on background instead of leaf regions.
It checks:
1. Dataset quality (background vs foreground)
2. Model attention patterns
3. Feature importance
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import cv2

from classifier import get_classifier
from gradcam_generator import generate_gradcam
from improved_gradcam import generate_improved_gradcam


def analyze_image_focus(image_path, output_path="focus_analysis.png"):
    """
    Analyze where the model focuses for a given image
    
    Args:
        image_path: Path to test image
        output_path: Path to save analysis
    """
    print("=" * 80)
    print("Model Focus Analysis")
    print("=" * 80)
    
    # Load classifier
    print("\n🔧 Loading classifier...")
    classifier = get_classifier()
    
    # Load original image
    original_image = Image.open(image_path).convert('RGB')
    original_array = np.array(original_image)
    
    # Get prediction
    from classifier import classify_image
    pred_result = classify_image(image_path, top_k=True)
    disease_name = pred_result['predicted_class_vi']
    confidence = pred_result['confidence']
    
    print(f"\n📊 Prediction: {disease_name} ({confidence:.1f}%)")
    
    # Generate standard Grad-CAM
    print("\n🎨 Generating standard Grad-CAM...")
    standard_result = generate_gradcam(
        classifier.model,
        image_path,
        target_class=None,
        save=False
    )
    standard_heatmap = standard_result['heatmap']
    
    # Resize heatmap to original size
    standard_heatmap_resized = cv2.resize(
        standard_heatmap, 
        (original_array.shape[1], original_array.shape[0])
    )
    
    # Create leaf mask (simple green detection)
    print("\n🍃 Creating leaf mask...")
    hsv = cv2.cvtColor(original_array, cv2.COLOR_RGB2HSV)
    
    # Green color range
    lower_green = np.array([25, 20, 20])
    upper_green = np.array([90, 255, 255])
    
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)
    leaf_mask = leaf_mask / 255.0  # Normalize to [0, 1]
    
    # Calculate focus statistics
    print("\n📈 Analyzing focus distribution...")
    
    # Total activation
    total_activation = standard_heatmap_resized.sum()
    
    # Activation on leaf
    leaf_activation = (standard_heatmap_resized * leaf_mask).sum()
    
    # Activation on background
    background_mask = 1 - leaf_mask
    background_activation = (standard_heatmap_resized * background_mask).sum()
    
    # Percentages
    leaf_percentage = (leaf_activation / total_activation) * 100 if total_activation > 0 else 0
    background_percentage = (background_activation / total_activation) * 100 if total_activation > 0 else 0
    
    print(f"\n{'='*60}")
    print("FOCUS DISTRIBUTION")
    print(f"{'='*60}")
    print(f"Total activation: {total_activation:.2f}")
    print(f"Leaf activation: {leaf_activation:.2f} ({leaf_percentage:.1f}%)")
    print(f"Background activation: {background_activation:.2f} ({background_percentage:.1f}%)")
    print(f"{'='*60}")
    
    # Diagnosis
    if background_percentage > 40:
        print("\n❌ PROBLEM DETECTED: Model focuses too much on BACKGROUND!")
        print("   This indicates the model learned background patterns instead of disease features.")
        print("\n   Possible causes:")
        print("   1. Training data has consistent backgrounds for each disease class")
        print("   2. Model overfitted to background instead of leaf patterns")
        print("   3. Need better data augmentation (background randomization)")
    elif leaf_percentage > 70:
        print("\n✅ GOOD: Model focuses primarily on LEAF regions!")
    else:
        print("\n⚠️  WARNING: Model focus is split between leaf and background")
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: Original, Leaf Mask, Background Mask
    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(leaf_mask, cmap='gray')
    axes[0, 1].set_title('Leaf Mask (Green Detection)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(background_mask, cmap='gray')
    axes[0, 2].set_title('Background Mask', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: Heatmap, Leaf Focus, Background Focus
    axes[1, 0].imshow(original_array)
    axes[1, 0].imshow(standard_heatmap_resized, cmap='jet', alpha=0.5)
    axes[1, 0].set_title(f'Full Heatmap\n{disease_name} ({confidence:.1f}%)', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Leaf-only heatmap
    leaf_only_heatmap = standard_heatmap_resized * leaf_mask
    axes[1, 1].imshow(original_array)
    axes[1, 1].imshow(leaf_only_heatmap, cmap='jet', alpha=0.5)
    axes[1, 1].set_title(f'Leaf Focus Only\n{leaf_percentage:.1f}% of total', fontsize=14, fontweight='bold', color='green')
    axes[1, 1].axis('off')
    
    # Background-only heatmap
    background_only_heatmap = standard_heatmap_resized * background_mask
    axes[1, 2].imshow(original_array)
    axes[1, 2].imshow(background_only_heatmap, cmap='jet', alpha=0.5)
    axes[1, 2].set_title(f'Background Focus\n{background_percentage:.1f}% of total', fontsize=14, fontweight='bold', color='red')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Analysis saved to: {output_path}")
    
    return {
        'leaf_percentage': leaf_percentage,
        'background_percentage': background_percentage,
        'has_problem': background_percentage > 40
    }


def suggest_solutions(analysis_result):
    """
    Suggest solutions based on analysis
    """
    print("\n" + "=" * 80)
    print("RECOMMENDED SOLUTIONS")
    print("=" * 80)
    
    if analysis_result['has_problem']:
        print("\n🔧 IMMEDIATE FIXES:")
        print("\n1. Use Leaf Segmentation (ALREADY ENABLED)")
        print("   - Crop to leaf region before classification")
        print("   - Remove background completely")
        print("   - Status: ✅ Already enabled in server.py")
        
        print("\n2. Apply Leaf-Masked Grad-CAM")
        print("   - Multiply heatmap by leaf mask")
        print("   - Only show activations on leaf regions")
        print("   - Status: ⏳ Need to implement")
        
        print("\n🔄 LONG-TERM FIXES:")
        print("\n3. Retrain with Better Data Augmentation")
        print("   - Random background replacement")
        print("   - Background blur/noise")
        print("   - Focus on leaf-only crops")
        
        print("\n4. Use Attention Mechanisms")
        print("   - Add attention layers to focus on foreground")
        print("   - Use segmentation-guided training")
        
        print("\n5. Fine-tune with Masked Loss")
        print("   - Only compute loss on leaf regions")
        print("   - Ignore background in training")
    else:
        print("\n✅ Model focus is acceptable!")
        print("   Continue monitoring with different images.")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\n💡 Usage: python diagnose_model_focus.py <image_path> [output_path]")
        print("Example: python diagnose_model_focus.py test_image.jpg focus_analysis.png")
        sys.exit(0)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "focus_analysis.png"
    
    try:
        result = analyze_image_focus(image_path, output_path)
        suggest_solutions(result)
        
        print("\n✅ Analysis completed!")
        print(f"\n📁 Open {output_path} to see detailed visualization")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

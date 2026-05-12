"""
Test Improved Grad-CAM vs Standard Grad-CAM

This script compares the two approaches side-by-side
to show the improvement in disease region focus.
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from classifier import get_classifier
from gradcam_generator import generate_gradcam
from improved_gradcam import generate_improved_gradcam


def compare_gradcams(image_path, output_path="gradcam_comparison.png"):
    """
    Compare standard vs improved Grad-CAM
    
    Args:
        image_path: Path to test image
        output_path: Path to save comparison image
    """
    print("=" * 80)
    print("Grad-CAM Comparison Test")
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
    
    # Generate improved Grad-CAM (multiscale)
    print("🎨 Generating improved Grad-CAM (multiscale)...")
    improved_multiscale_result = generate_improved_gradcam(
        classifier.model,
        image_path,
        target_class=None,
        mode='multiscale',
        save=False
    )
    improved_multiscale_heatmap = improved_multiscale_result['heatmap']
    
    # Generate improved Grad-CAM (disease-focused)
    print("🎨 Generating improved Grad-CAM (disease-focused)...")
    improved_disease_result = generate_improved_gradcam(
        classifier.model,
        image_path,
        target_class=None,
        mode='disease_focused',
        save=False
    )
    improved_disease_heatmap = improved_disease_result['heatmap']
    
    # Get prediction info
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
    
    # Standard Grad-CAM
    axes[0, 1].imshow(original_array)
    axes[0, 1].imshow(standard_heatmap, cmap='jet', alpha=0.5)
    axes[0, 1].set_title('Standard Grad-CAM\n(Single-scale, no filtering)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Improved Grad-CAM (multiscale)
    axes[1, 0].imshow(original_array)
    axes[1, 0].imshow(improved_multiscale_heatmap, cmap='jet', alpha=0.5)
    axes[1, 0].set_title('Improved Grad-CAM (Multiscale)\n(Multiple layers combined)', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Improved Grad-CAM (disease-focused)
    axes[1, 1].imshow(original_array)
    axes[1, 1].imshow(improved_disease_heatmap, cmap='jet', alpha=0.5)
    axes[1, 1].set_title('Improved Grad-CAM (Disease-Focused)\n(Suppresses healthy regions) ✅ BEST', fontsize=14, fontweight='bold', color='green')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Comparison saved to: {output_path}")
    
    # Print statistics
    print("\n" + "=" * 80)
    print("HEATMAP STATISTICS")
    print("=" * 80)
    
    def print_stats(name, heatmap):
        print(f"\n{name}:")
        print(f"  Mean activation: {heatmap.mean():.3f}")
        print(f"  Max activation: {heatmap.max():.3f}")
        print(f"  Std deviation: {heatmap.std():.3f}")
        print(f"  % pixels > 0.5: {(heatmap > 0.5).sum() / heatmap.size * 100:.1f}%")
        print(f"  % pixels > 0.7: {(heatmap > 0.7).sum() / heatmap.size * 100:.1f}%")
    
    print_stats("Standard Grad-CAM", standard_heatmap)
    print_stats("Improved (Multiscale)", improved_multiscale_heatmap)
    print_stats("Improved (Disease-Focused)", improved_disease_heatmap)
    
    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print("\n✅ Disease-Focused Grad-CAM should have:")
    print("   - Higher concentration on disease regions")
    print("   - Lower activation on healthy leaf areas")
    print("   - Sharper boundaries between diseased/healthy")
    print("\n💡 Look for RED/YELLOW regions in the disease-focused heatmap")
    print("   These indicate where the model sees disease symptoms!")
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\n💡 Usage: python test_improved_gradcam.py <image_path> [output_path]")
        print("Example: python test_improved_gradcam.py test_image.jpg comparison.png")
        sys.exit(0)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "gradcam_comparison.png"
    
    try:
        compare_gradcams(image_path, output_path)
        print("\n✅ Test completed successfully!")
        print(f"\n📁 Open {output_path} to see the comparison")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

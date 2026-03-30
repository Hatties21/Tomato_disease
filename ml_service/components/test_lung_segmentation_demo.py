"""
Demo script for lung segmentation

This script demonstrates the lung segmentation functionality
on real chest X-ray images from the ChestX-ray14 dataset.
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from components.lung_preprocessing import PreprocessingPipeline
from logger import logging


def visualize_segmentation(original, segmented, mask, title="Lung Segmentation"):
    """
    Visualize original image, segmented image, and mask side by side
    
    Args:
        original: Original image
        segmented: Segmented image
        mask: Binary mask
        title: Plot title
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Segmented image
    axes[1].imshow(segmented, cmap='gray')
    axes[1].set_title('Segmented Image')
    axes[1].axis('off')
    
    # Mask
    axes[2].imshow(mask, cmap='gray')
    axes[2].set_title('Lung Mask')
    axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def main():
    """Main demo function"""
    try:
        print("=" * 80)
        print("Lung Segmentation Demo")
        print("=" * 80)
        
        # Find sample images
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))[:3]
        
        if not sample_images:
            print("❌ No sample images found in data/images_001/images_001/images/")
            return
        
        print(f"\n✓ Found {len(sample_images)} sample images")
        
        # Initialize preprocessing pipeline with segmentation
        pipeline = PreprocessingPipeline(
            target_size=(512, 512),
            apply_clahe=False,
            normalize=False,
            lung_segmentation=True
        )
        
        print("\n✓ Preprocessing pipeline initialized")
        print(f"  Target size: {pipeline.target_size}")
        print(f"  Lung segmentation: {pipeline.lung_segmentation}")
        
        # Process each image
        for i, img_path in enumerate(sample_images, 1):
            print(f"\n{'='*80}")
            print(f"Processing Image {i}/{len(sample_images)}: {img_path.name}")
            print(f"{'='*80}")
            
            # Load and resize image
            image, metadata = pipeline.load_image(str(img_path))
            print(f"  Original size: {metadata['image_width']}x{metadata['image_height']}")
            
            resized = pipeline.resize_image(image)
            print(f"  Resized to: {resized.shape}")
            
            # Test threshold method
            print("\n  Testing threshold-based segmentation...")
            segmented_threshold, mask_threshold = pipeline.segment_lungs_threshold(resized)
            
            num_foreground = np.sum(mask_threshold == 255)
            total_pixels = mask_threshold.shape[0] * mask_threshold.shape[1]
            coverage = num_foreground / total_pixels * 100
            
            print(f"    ✓ Threshold method completed")
            print(f"    Mask coverage: {coverage:.1f}%")
            print(f"    Foreground pixels: {num_foreground:,}")
            print(f"    Background pixels: {total_pixels - num_foreground:,}")
            
            # Test U-Net method
            print("\n  Testing U-Net-based segmentation...")
            segmented_unet, mask_unet = pipeline.segment_lungs_unet(resized)
            
            num_foreground_unet = np.sum(mask_unet == 255)
            coverage_unet = num_foreground_unet / total_pixels * 100
            
            print(f"    ✓ U-Net method completed")
            print(f"    Mask coverage: {coverage_unet:.1f}%")
            print(f"    Foreground pixels: {num_foreground_unet:,}")
            print(f"    Background pixels: {total_pixels - num_foreground_unet:,}")
            
            # Compare methods
            print("\n  Comparison:")
            print(f"    Coverage difference: {abs(coverage - coverage_unet):.1f}%")
            
            # Visualize (optional - requires matplotlib display)
            try:
                print("\n  Generating visualization...")
                visualize_segmentation(
                    resized, 
                    segmented_threshold, 
                    mask_threshold,
                    f"Threshold Method - {img_path.name}"
                )
                visualize_segmentation(
                    resized, 
                    segmented_unet, 
                    mask_unet,
                    f"U-Net Method - {img_path.name}"
                )
            except Exception as e:
                print(f"    ⚠ Visualization skipped: {str(e)}")
        
        print("\n" + "=" * 80)
        print("✓ Lung segmentation demo completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

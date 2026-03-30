"""
Mask Visualizer Component

This module implements visualization for segmentation masks.
Generates overlay visualizations with distinct colors per disease.

Key Features:
- Single mask overlay with adjustable opacity
- Multiple mask overlay with distinct colors
- Side-by-side comparison views
- Area percentage and severity score display
- Fast visualization generation (<100ms per image)
"""

import os
import sys
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from components.segmentation_models import SegmentationMask


# ============================================================================
# Mask_Visualizer Class
# ============================================================================

class Mask_Visualizer:
    """
    Visualize segmentation masks with color overlays
    
    Generates visualizations with:
    - Distinct colors for each disease type
    - Adjustable opacity for overlays
    - Area percentage and severity labels
    - Side-by-side comparison views
    """

    
    def __init__(
        self,
        color_map: Optional[Dict[str, Tuple[int, int, int]]] = None,
        default_opacity: float = 0.4
    ):
        """
        Initialize mask visualizer
        
        Args:
            color_map: Dict mapping disease names to RGB colors
                      If None, uses default color scheme
            default_opacity: Default overlay opacity (0.0 to 1.0)
        """
        # Default color map
        if color_map is None:
            self.color_map = {
                'Pneumonia': (255, 0, 0),        # Red
                'Pneumothorax': (255, 165, 0),   # Orange
                'Pleural Effusion': (0, 0, 255), # Blue
                'Atelectasis': (255, 255, 0),    # Yellow
                'Infiltration': (255, 0, 255),   # Magenta
                'Mass': (128, 0, 128),           # Purple
                'Nodule': (0, 255, 255),         # Cyan
                'Tuberculosis': (255, 128, 0),   # Dark Orange
                'Consolidation': (0, 255, 0),    # Green
                'Edema': (0, 128, 255),          # Light Blue
                'Emphysema': (128, 128, 0),      # Olive
                'Fibrosis': (128, 0, 0),         # Maroon
                'Cardiomegaly': (0, 128, 128),   # Teal
                'Pleural Thickening': (192, 192, 192),  # Silver
                'default': (0, 255, 0)           # Green (fallback)
            }
        else:
            self.color_map = color_map
        
        self.default_opacity = default_opacity
        
        # Validate opacity
        if not 0.0 <= default_opacity <= 1.0:
            logging.warning(f"Invalid opacity {default_opacity}, using 0.4")
            self.default_opacity = 0.4
        
        logging.info(f"Mask_Visualizer initialized:")
        logging.info(f"  Color map: {len(self.color_map)} diseases")
        logging.info(f"  Default opacity: {default_opacity}")
    
    def _get_color(self, disease_name: str) -> Tuple[int, int, int]:
        """
        Get color for a disease
        
        Args:
            disease_name: Name of disease
            
        Returns:
            RGB color tuple
        """
        return self.color_map.get(disease_name, self.color_map['default'])

    
    def visualize_single_mask(
        self,
        image: np.ndarray,
        mask: SegmentationMask,
        opacity: Optional[float] = None,
        show_metadata: bool = True
    ) -> np.ndarray:
        """
        Visualize single mask overlay on image
        
        Args:
            image: Original image (H, W) or (H, W, 3)
            mask: SegmentationMask object
            opacity: Overlay opacity (uses default if None)
            show_metadata: Show area percentage and severity
            
        Returns:
            Visualization image (H, W, 3) with RGB values
        """
        # Convert grayscale to RGB if needed
        if len(image.shape) == 2:
            vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            vis_image = image.copy()
        
        # Ensure uint8
        if vis_image.dtype != np.uint8:
            vis_image = (vis_image * 255).astype(np.uint8) if vis_image.max() <= 1.0 else vis_image.astype(np.uint8)
        
        # Get opacity
        alpha = opacity if opacity is not None else self.default_opacity
        alpha = max(0.0, min(1.0, alpha))  # Clamp to [0, 1]
        
        # Get color for this disease
        color = self._get_color(mask.disease_name)
        
        # Create colored mask overlay
        colored_mask = np.zeros_like(vis_image)
        colored_mask[mask.mask > 0] = color
        
        # Blend with original image
        vis_image = cv2.addWeighted(vis_image, 1.0, colored_mask, alpha, 0)
        
        # Add metadata text if requested
        if show_metadata:
            # Prepare text
            text_lines = [
                f"{mask.disease_name}",
                f"Area: {mask.area_percentage:.1f}%",
                f"Severity: {mask.severity_level}",
                f"Conf: {mask.confidence:.2f}"
            ]
            
            # Get bbox position for text
            x_min, y_min, x_max, y_max = mask.bbox
            
            # Draw text background and text
            y_offset = y_min - 10
            for i, text in enumerate(text_lines):
                y_pos = y_offset - (len(text_lines) - i - 1) * 20
                
                # Ensure text is within image bounds
                if y_pos < 20:
                    y_pos = y_max + 20 + i * 20
                
                # Draw text with background
                (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(vis_image, (x_min, y_pos - text_height - 2), 
                            (x_min + text_width + 4, y_pos + 2), (0, 0, 0), -1)
                cv2.putText(vis_image, text, (x_min + 2, y_pos), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis_image

    
    def visualize_multiple_masks(
        self,
        image: np.ndarray,
        masks: List[SegmentationMask],
        opacity: Optional[float] = None,
        show_metadata: bool = True
    ) -> np.ndarray:
        """
        Visualize multiple masks with distinct colors
        
        Args:
            image: Original image (H, W) or (H, W, 3)
            masks: List of SegmentationMask objects
            opacity: Overlay opacity (uses default if None)
            show_metadata: Show area percentage and severity
            
        Returns:
            Visualization image (H, W, 3) with RGB values
        """
        # Convert grayscale to RGB if needed
        if len(image.shape) == 2:
            vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            vis_image = image.copy()
        
        # Ensure uint8
        if vis_image.dtype != np.uint8:
            vis_image = (vis_image * 255).astype(np.uint8) if vis_image.max() <= 1.0 else vis_image.astype(np.uint8)
        
        # Get opacity
        alpha = opacity if opacity is not None else self.default_opacity
        alpha = max(0.0, min(1.0, alpha))
        
        # Create combined colored mask
        colored_mask = np.zeros_like(vis_image)
        
        for mask in masks:
            color = self._get_color(mask.disease_name)
            colored_mask[mask.mask > 0] = color
        
        # Blend with original image
        vis_image = cv2.addWeighted(vis_image, 1.0, colored_mask, alpha, 0)
        
        # Add metadata for each mask
        if show_metadata:
            for mask in masks:
                x_min, y_min, x_max, y_max = mask.bbox
                
                # Prepare text
                text = f"{mask.disease_name}: {mask.area_percentage:.1f}% ({mask.severity_level})"
                
                # Draw text with background
                (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                y_pos = y_min - 5
                
                if y_pos < 20:
                    y_pos = y_max + 20
                
                cv2.rectangle(vis_image, (x_min, y_pos - text_height - 2), 
                            (x_min + text_width + 4, y_pos + 2), (0, 0, 0), -1)
                cv2.putText(vis_image, text, (x_min + 2, y_pos), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis_image
    
    def create_side_by_side(
        self,
        image1: np.ndarray,
        image2: np.ndarray,
        labels: Optional[Tuple[str, str]] = None
    ) -> np.ndarray:
        """
        Create side-by-side comparison view
        
        Args:
            image1: First image (H, W, 3)
            image2: Second image (H, W, 3)
            labels: Optional tuple of (label1, label2)
            
        Returns:
            Side-by-side visualization (H, W*2, 3)
        """
        # Ensure both images are RGB
        if len(image1.shape) == 2:
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        if len(image2.shape) == 2:
            image2 = cv2.cvtColor(image2, cv2.COLOR_GRAY2RGB)
        
        # Ensure same height
        h1, w1 = image1.shape[:2]
        h2, w2 = image2.shape[:2]
        
        if h1 != h2:
            # Resize to match heights
            target_h = max(h1, h2)
            if h1 < target_h:
                image1 = cv2.resize(image1, (int(w1 * target_h / h1), target_h))
            if h2 < target_h:
                image2 = cv2.resize(image2, (int(w2 * target_h / h2), target_h))
        
        # Concatenate horizontally
        side_by_side = np.hstack([image1, image2])
        
        # Add labels if provided
        if labels:
            label1, label2 = labels
            
            # Draw labels
            cv2.putText(side_by_side, label1, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(side_by_side, label2, (image1.shape[1] + 10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        return side_by_side
    
    def get_visualizer_info(self) -> Dict:
        """
        Get visualizer configuration
        
        Returns:
            Dictionary with visualizer settings
        """
        return {
            'color_map': self.color_map,
            'default_opacity': self.default_opacity,
            'num_colors': len(self.color_map)
        }



def main():
    """Test Mask_Visualizer"""
    try:
        print("Testing Mask_Visualizer")
        print("=" * 80)
        
        # Initialize visualizer
        visualizer = Mask_Visualizer(default_opacity=0.4)
        
        print("\n✓ Visualizer initialized successfully!")
        
        # Get visualizer info
        info = visualizer.get_visualizer_info()
        print("\nVisualizer Info:")
        print(f"  Number of colors: {info['num_colors']}")
        print(f"  Default opacity: {info['default_opacity']}")
        print(f"  Available colors:")
        for disease, color in list(info['color_map'].items())[:5]:
            print(f"    {disease}: RGB{color}")
        
        # ========================================================================
        # Test 1: Visualize single mask
        # ========================================================================
        print("\n1. Testing visualize_single_mask()...")
        print("-" * 80)
        
        from components.segmentation_models import SegmentationMask
        
        # Create test image
        test_image = np.random.randint(100, 200, (512, 512), dtype=np.uint8)
        
        # Create test mask
        test_mask_array = np.zeros((512, 512), dtype=np.uint8)
        test_mask_array[100:200, 150:250] = 1
        
        mask = SegmentationMask(
            mask=test_mask_array,
            confidence=0.85,
            bbox=(150, 100, 250, 200),
            disease_name="Pneumonia",
            area_pixels=10000,
            area_percentage=15.5,
            severity_level="moderate"
        )
        
        vis_single = visualizer.visualize_single_mask(
            image=test_image,
            mask=mask,
            show_metadata=True
        )
        
        print(f"  Input image shape: {test_image.shape}")
        print(f"  Output image shape: {vis_single.shape}")
        print(f"  Output dtype: {vis_single.dtype}")
        print(f"  ✓ Single mask visualization successful")
        
        # ========================================================================
        # Test 2: Visualize multiple masks
        # ========================================================================
        print("\n2. Testing visualize_multiple_masks()...")
        print("-" * 80)
        
        # Create second mask
        test_mask_array2 = np.zeros((512, 512), dtype=np.uint8)
        test_mask_array2[250:350, 300:400] = 1
        
        mask2 = SegmentationMask(
            mask=test_mask_array2,
            confidence=0.75,
            bbox=(300, 250, 400, 350),
            disease_name="Infiltration",
            area_pixels=10000,
            area_percentage=12.0,
            severity_level="mild"
        )
        
        # Create third mask
        test_mask_array3 = np.zeros((512, 512), dtype=np.uint8)
        test_mask_array3[350:400, 100:150] = 1
        
        mask3 = SegmentationMask(
            mask=test_mask_array3,
            confidence=0.90,
            bbox=(100, 350, 150, 400),
            disease_name="Nodule",
            area_pixels=2500,
            area_percentage=3.5,
            severity_level="minimal"
        )
        
        masks = [mask, mask2, mask3]
        
        vis_multiple = visualizer.visualize_multiple_masks(
            image=test_image,
            masks=masks,
            show_metadata=True
        )
        
        print(f"  Number of masks: {len(masks)}")
        print(f"  Output image shape: {vis_multiple.shape}")
        print(f"  ✓ Multiple masks visualization successful")
        
        # ========================================================================
        # Test 3: Side-by-side comparison
        # ========================================================================
        print("\n3. Testing create_side_by_side()...")
        print("-" * 80)
        
        side_by_side = visualizer.create_side_by_side(
            image1=vis_single,
            image2=vis_multiple,
            labels=("Single Mask", "Multiple Masks")
        )
        
        print(f"  Image 1 shape: {vis_single.shape}")
        print(f"  Image 2 shape: {vis_multiple.shape}")
        print(f"  Side-by-side shape: {side_by_side.shape}")
        print(f"  ✓ Side-by-side visualization successful")
        
        # ========================================================================
        # Test 4: Different opacity values
        # ========================================================================
        print("\n4. Testing different opacity values...")
        print("-" * 80)
        
        opacity_values = [0.0, 0.2, 0.5, 0.8, 1.0]
        
        for opacity in opacity_values:
            vis_opacity = visualizer.visualize_single_mask(
                image=test_image,
                mask=mask,
                opacity=opacity,
                show_metadata=False
            )
            print(f"  Opacity {opacity:.1f}: shape {vis_opacity.shape}, dtype {vis_opacity.dtype}")
        
        print(f"  ✓ Opacity variation test successful")
        
        # ========================================================================
        # Test 5: RGB image input
        # ========================================================================
        print("\n5. Testing with RGB image...")
        print("-" * 80)
        
        test_image_rgb = np.random.randint(100, 200, (512, 512, 3), dtype=np.uint8)
        
        vis_rgb = visualizer.visualize_single_mask(
            image=test_image_rgb,
            mask=mask,
            show_metadata=True
        )
        
        print(f"  Input RGB image shape: {test_image_rgb.shape}")
        print(f"  Output image shape: {vis_rgb.shape}")
        print(f"  ✓ RGB image visualization successful")
        
        # ========================================================================
        # Test 6: Edge cases
        # ========================================================================
        print("\n6. Testing edge cases...")
        print("-" * 80)
        
        # Empty mask
        empty_mask_array = np.zeros((512, 512), dtype=np.uint8)
        empty_mask = SegmentationMask(
            mask=empty_mask_array,
            confidence=0.0,
            bbox=(0, 0, 0, 0),
            disease_name="Unknown",
            area_pixels=0,
            area_percentage=0.0,
            severity_level="unknown"
        )
        
        vis_empty = visualizer.visualize_single_mask(
            image=test_image,
            mask=empty_mask,
            show_metadata=False
        )
        print(f"  Empty mask: shape {vis_empty.shape}")
        
        # Empty mask list
        vis_empty_list = visualizer.visualize_multiple_masks(
            image=test_image,
            masks=[],
            show_metadata=False
        )
        print(f"  Empty mask list: shape {vis_empty_list.shape}")
        
        print("\n" + "=" * 80)
        print("✓ Mask_Visualizer test successful!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

"""
Smooth Heatmap Generator for Medical Imaging
Generates professional heatmaps with smooth color gradients
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SmoothHeatmapGenerator:
    """
    Generate professional medical heatmaps with smooth color gradients
    
    Implements smooth colormaps (Jet, Hot, Viridis, Turbo) with:
    - 256+ color levels for continuous gradients
    - Gaussian blur for smooth transitions
    - Bicubic interpolation for high-resolution output
    """
    
    def __init__(self, colormap: str = 'jet'):
        """
        Initialize heatmap generator
        
        Args:
            colormap: Colormap name ('jet', 'hot', 'viridis', 'turbo')
        """
        self.colormap = colormap
        self.colormap_func = self._get_colormap_function(colormap)
    
    def _get_colormap_function(self, name: str):
        """Get colormap function by name"""
        colormaps = {
            'jet': self._jet_colormap,
            'hot': self._hot_colormap,
            'viridis': self._viridis_colormap,
            'turbo': self._turbo_colormap
        }
        return colormaps.get(name, self._jet_colormap)
    
    def _jet_colormap(self, value: float) -> Tuple[int, int, int]:
        """
        Jet colormap: Blue → Cyan → Green → Yellow → Red
        Medical standard colormap
        
        Args:
            value: Normalized value in [0, 1]
            
        Returns:
            (B, G, R) tuple for OpenCV
        """
        r = max(0, min(1, 1.5 - abs(4 * value - 3)))
        g = max(0, min(1, 1.5 - abs(4 * value - 2)))
        b = max(0, min(1, 1.5 - abs(4 * value - 1)))
        
        # Return BGR for OpenCV
        return (int(b * 255), int(g * 255), int(r * 255))
    
    def _hot_colormap(self, value: float) -> Tuple[int, int, int]:
        """
        Hot colormap: Black → Red → Orange → Yellow → White
        High contrast colormap
        
        Args:
            value: Normalized value in [0, 1]
            
        Returns:
            (B, G, R) tuple for OpenCV
        """
        if value < 0.33:
            r = value / 0.33
            g = 0
            b = 0
        elif value < 0.66:
            r = 1
            g = (value - 0.33) / 0.33
            b = 0
        else:
            r = 1
            g = 1
            b = (value - 0.66) / 0.34
        
        # Return BGR for OpenCV
        return (int(b * 255), int(g * 255), int(r * 255))
    
    def _viridis_colormap(self, value: float) -> Tuple[int, int, int]:
        """
        Viridis colormap: Purple → Blue → Green → Yellow
        Colorblind-friendly colormap
        
        Args:
            value: Normalized value in [0, 1]
            
        Returns:
            (B, G, R) tuple for OpenCV
        """
        # Viridis lookup table (10 key colors)
        viridis_lut = [
            (68, 1, 84),    # Dark purple
            (72, 40, 120),
            (62, 73, 137),
            (49, 104, 142),
            (38, 130, 142),
            (31, 158, 137),
            (53, 183, 121),
            (110, 206, 88),
            (181, 222, 43),
            (253, 231, 37)  # Yellow
        ]
        
        # Linear interpolation between nearest colors
        index = value * (len(viridis_lut) - 1)
        idx1 = int(np.floor(index))
        idx2 = min(idx1 + 1, len(viridis_lut) - 1)
        t = index - idx1
        
        r1, g1, b1 = viridis_lut[idx1]
        r2, g2, b2 = viridis_lut[idx2]
        
        r = int(r1 + (r2 - r1) * t)
        g = int(g1 + (g2 - g1) * t)
        b = int(b1 + (b2 - b1) * t)
        
        # Return BGR for OpenCV
        return (b, g, r)
    
    def _turbo_colormap(self, value: float) -> Tuple[int, int, int]:
        """
        Turbo colormap: Blue → Cyan → Green → Yellow → Orange → Red
        Improved jet colormap
        
        Args:
            value: Normalized value in [0, 1]
            
        Returns:
            (B, G, R) tuple for OpenCV
        """
        # Simplified turbo approximation using sine waves
        r = np.sin(np.pi * (value * 0.75 + 0.25)) * 127.5 + 127.5
        g = np.sin(np.pi * (value * 0.75 + 0.5)) * 127.5 + 127.5
        b = np.sin(np.pi * (value * 0.75)) * 127.5 + 127.5
        
        # Return BGR for OpenCV
        return (int(b), int(g), int(r))
    
    def generate_smooth_heatmap(
        self,
        activation_map: np.ndarray,
        target_size: Tuple[int, int],
        blur_radius: int = 15
    ) -> np.ndarray:
        """
        Generate smooth heatmap with Gaussian blur and bicubic interpolation
        
        Args:
            activation_map: Raw activation map from model (e.g., 20x20)
            target_size: Target size (width, height) for output
            blur_radius: Gaussian blur radius for smoothing
            
        Returns:
            Smooth heatmap image (H, W, 3) in BGR format
        """
        try:
            # Normalize activation map to [0, 1]
            if activation_map.max() > activation_map.min():
                normalized = (activation_map - activation_map.min()) / \
                            (activation_map.max() - activation_map.min())
            else:
                normalized = np.zeros_like(activation_map)
            
            # Resize to target size using bicubic interpolation
            width, height = target_size
            heatmap_resized = cv2.resize(
                normalized,
                (width, height),
                interpolation=cv2.INTER_CUBIC
            )
            
            # Apply Gaussian blur for smooth transitions
            if blur_radius > 0:
                kernel_size = blur_radius * 2 + 1
                heatmap_smooth = cv2.GaussianBlur(
                    heatmap_resized,
                    (kernel_size, kernel_size),
                    0
                )
            else:
                heatmap_smooth = heatmap_resized
            
            # Apply colormap with 256 color levels
            heatmap_colored = np.zeros((height, width, 3), dtype=np.uint8)
            
            for y in range(height):
                for x in range(width):
                    value = heatmap_smooth[y, x]
                    heatmap_colored[y, x] = self.colormap_func(value)
            
            logger.info(f"Generated smooth heatmap: {width}x{height}, colormap={self.colormap}, blur={blur_radius}px")
            
            return heatmap_colored
            
        except Exception as e:
            logger.error(f"Error generating smooth heatmap: {e}")
            raise
    
    def overlay_on_image(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        opacity: float = 0.4
    ) -> np.ndarray:
        """
        Overlay heatmap on original image
        
        Args:
            image: Original image (H, W) or (H, W, C)
            heatmap: Colored heatmap (H, W, 3)
            opacity: Heatmap opacity (0-1)
            
        Returns:
            Blended image (H, W, 3)
        """
        try:
            # Convert grayscale to RGB if needed
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            # Ensure image is in [0, 255] range
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            
            # Resize heatmap if needed
            if heatmap.shape[:2] != image.shape[:2]:
                heatmap = cv2.resize(
                    heatmap,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_CUBIC
                )
            
            # Blend images
            blended = cv2.addWeighted(
                image,
                1 - opacity,
                heatmap,
                opacity,
                0
            )
            
            return blended
            
        except Exception as e:
            logger.error(f"Error overlaying heatmap: {e}")
            raise
    
    def save_heatmap(
        self,
        heatmap: np.ndarray,
        filepath: str,
        quality: int = 95
    ):
        """
        Save heatmap to file
        
        Args:
            heatmap: Heatmap image (H, W, 3)
            filepath: Output file path
            quality: JPEG quality (0-100)
        """
        try:
            cv2.imwrite(filepath, heatmap, [cv2.IMWRITE_JPEG_QUALITY, quality])
            logger.info(f"Saved heatmap to: {filepath}")
        except Exception as e:
            logger.error(f"Error saving heatmap: {e}")
            raise


# Example usage
if __name__ == "__main__":
    # Test smooth heatmap generation
    generator = SmoothHeatmapGenerator(colormap='jet')
    
    # Create sample activation map
    activation_map = np.random.rand(20, 20)
    
    # Generate smooth heatmap
    heatmap = generator.generate_smooth_heatmap(
        activation_map,
        target_size=(512, 512),
        blur_radius=15
    )
    
    print(f"Generated heatmap shape: {heatmap.shape}")
    print(f"Heatmap dtype: {heatmap.dtype}")
    print(f"Heatmap range: [{heatmap.min()}, {heatmap.max()}]")

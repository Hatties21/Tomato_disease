"""
Validate pseudo bounding boxes quality by visualizing samples.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BBoxValidator:
    """Validate and visualize bounding boxes."""
    
    def __init__(self, bbox_csv: str, images_dir: str, output_dir: str):
        """
        Initialize validator.
        
        Args:
            bbox_csv: Path to CSV with bounding boxes
            images_dir: Directory containing images
            output_dir: Directory to save visualizations
        """
        self.bbox_csv = Path(bbox_csv)
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def visualize_sample(self, image_id: str, boxes: pd.DataFrame, 
                        save_path: Path = None) -> np.ndarray:
        """
        Visualize bounding boxes on an image.
        
        Args:
            image_id: Image identifier
            boxes: DataFrame with boxes for this image
            save_path: Optional path to save the visualization
            
        Returns:
            Annotated image
        """
        # Load image
        image_path = self.images_dir / f"{image_id}.png"
        image = cv2.imread(str(image_path))
        
        if image is None:
            logger.error(f"Could not load image: {image_path}")
            return None
        
        height, width = image.shape[:2]
        
        # Convert grayscale to BGR if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Draw each box
        for _, box in boxes.iterrows():
            # Convert normalized coordinates to absolute
            x = int(box['x_norm'] * width)
            y = int(box['y_norm'] * height)
            w = int(box['w_norm'] * width)
            h = int(box['h_norm'] * height)
            
            # Draw rectangle
            color = (0, 255, 0)  # Green
            thickness = 2
            cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
            
            # Add label
            label = f"lung {box['confidence']:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x, y - label_size[1] - 5), 
                         (x + label_size[0], y), color, -1)
            cv2.putText(image, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Save if path provided
        if save_path:
            cv2.imwrite(str(save_path), image)
            logger.info(f"Saved visualization to {save_path}")
        
        return image
    
    def validate_random_samples(self, n_samples: int = 20):
        """
        Validate random samples from the dataset.
        
        Args:
            n_samples: Number of samples to visualize
        """
        logger.info(f"Loading bounding boxes from {self.bbox_csv}")
        df = pd.read_csv(self.bbox_csv)
        
        if df.empty:
            logger.error("No bounding boxes found")
            return
        
        # Get unique image IDs
        image_ids = df['image_id'].unique()
        logger.info(f"Found {len(image_ids)} images with bounding boxes")
        
        # Sample random images
        n_samples = min(n_samples, len(image_ids))
        sampled_ids = random.sample(list(image_ids), n_samples)
        
        logger.info(f"Visualizing {n_samples} random samples...")
        
        for image_id in sampled_ids:
            boxes = df[df['image_id'] == image_id]
            save_path = self.output_dir / f"{image_id}_annotated.png"
            self.visualize_sample(image_id, boxes, save_path)
        
        logger.info(f"Saved {n_samples} visualizations to {self.output_dir}")
    
    def compute_statistics(self):
        """Compute and print statistics about the bounding boxes."""
        logger.info(f"Loading bounding boxes from {self.bbox_csv}")
        df = pd.read_csv(self.bbox_csv)
        
        if df.empty:
            logger.error("No bounding boxes found")
            return
        
        logger.info("=" * 60)
        logger.info("BOUNDING BOX STATISTICS")
        logger.info("=" * 60)
        
        # Basic stats
        n_images = df['image_id'].nunique()
        n_boxes = len(df)
        logger.info(f"Total images: {n_images}")
        logger.info(f"Total boxes: {n_boxes}")
        logger.info(f"Average boxes per image: {n_boxes / n_images:.2f}")
        
        # Box size statistics
        logger.info("\nBox size statistics (normalized):")
        logger.info(f"Width  - Mean: {df['w_norm'].mean():.4f}, Std: {df['w_norm'].std():.4f}")
        logger.info(f"Height - Mean: {df['h_norm'].mean():.4f}, Std: {df['h_norm'].std():.4f}")
        
        # Area statistics
        df['box_area_norm'] = df['w_norm'] * df['h_norm']
        logger.info(f"\nBox area (normalized):")
        logger.info(f"Mean: {df['box_area_norm'].mean():.4f}")
        logger.info(f"Median: {df['box_area_norm'].median():.4f}")
        logger.info(f"Min: {df['box_area_norm'].min():.4f}")
        logger.info(f"Max: {df['box_area_norm'].max():.4f}")
        
        # Aspect ratio
        df['aspect_ratio'] = df['w_norm'] / df['h_norm']
        logger.info(f"\nAspect ratio (width/height):")
        logger.info(f"Mean: {df['aspect_ratio'].mean():.2f}")
        logger.info(f"Median: {df['aspect_ratio'].median():.2f}")
        
        # Distribution of boxes per image
        boxes_per_image = df.groupby('image_id').size()
        logger.info(f"\nBoxes per image distribution:")
        logger.info(f"Min: {boxes_per_image.min()}")
        logger.info(f"Max: {boxes_per_image.max()}")
        logger.info(f"Median: {boxes_per_image.median():.0f}")
        
        logger.info("=" * 60)


def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Validate pseudo bounding boxes')
    parser.add_argument('--bbox-csv', type=str, default='data/dl/pseudo_bboxes.csv',
                       help='Path to CSV with bounding boxes')
    parser.add_argument('--images-dir', type=str, default='data/dl/Training/Images',
                       help='Directory containing images')
    parser.add_argument('--output-dir', type=str, default='data/dl/validation_samples',
                       help='Directory to save visualizations')
    parser.add_argument('--n-samples', type=int, default=20,
                       help='Number of samples to visualize')
    parser.add_argument('--stats-only', action='store_true',
                       help='Only compute statistics, skip visualization')
    
    args = parser.parse_args()
    
    validator = BBoxValidator(
        bbox_csv=args.bbox_csv,
        images_dir=args.images_dir,
        output_dir=args.output_dir
    )
    
    # Compute statistics
    validator.compute_statistics()
    
    # Visualize samples
    if not args.stats_only:
        validator.validate_random_samples(n_samples=args.n_samples)
        logger.info(f"\nCheck visualizations in: {args.output_dir}")


if __name__ == "__main__":
    main()

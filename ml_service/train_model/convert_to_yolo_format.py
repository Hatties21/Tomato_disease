"""
Convert pseudo bounding boxes to YOLO format for training.
Creates the directory structure and label files required by YOLOv8.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import logging
from tqdm import tqdm
import yaml
from typing import Dict, List, Tuple
import cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class YOLOFormatConverter:
    """Convert bounding boxes to YOLO format."""
    
    def __init__(
        self,
        bbox_csv: str,
        images_dir: str,
        output_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        class_name: str = "lung",
        copy_images: bool = True
    ):
        """
        Initialize the converter.
        
        Args:
            bbox_csv: Path to CSV with bounding boxes
            images_dir: Directory containing images
            output_dir: Output directory for YOLO dataset
            train_ratio: Ratio of training data
            val_ratio: Ratio of validation data
            test_ratio: Ratio of test data
            class_name: Name of the class
            copy_images: Whether to copy images or create symlinks
        """
        self.bbox_csv = Path(bbox_csv)
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.class_name = class_name
        self.copy_images = copy_images
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, \
            "Train, val, and test ratios must sum to 1.0"
        
        self.stats = {
            'total_images': 0,
            'train_images': 0,
            'val_images': 0,
            'test_images': 0,
            'total_boxes': 0
        }
    
    def create_directory_structure(self):
        """Create YOLO directory structure."""
        splits = ['train', 'val', 'test']
        
        for split in splits:
            (self.output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Created directory structure in {self.output_dir}")
    
    def split_dataset(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Split dataset into train/val/test.
        
        Args:
            df: DataFrame with bounding boxes
            
        Returns:
            Dictionary with split DataFrames
        """
        # Get unique image IDs
        image_ids = df['image_id'].unique()
        n_images = len(image_ids)
        
        # Shuffle
        np.random.seed(42)
        shuffled_ids = np.random.permutation(image_ids)
        
        # Calculate split indices
        train_end = int(n_images * self.train_ratio)
        val_end = train_end + int(n_images * self.val_ratio)
        
        # Split
        train_ids = shuffled_ids[:train_end]
        val_ids = shuffled_ids[train_end:val_end]
        test_ids = shuffled_ids[val_end:]
        
        splits = {
            'train': df[df['image_id'].isin(train_ids)],
            'val': df[df['image_id'].isin(val_ids)],
            'test': df[df['image_id'].isin(test_ids)]
        }
        
        logger.info(f"Dataset split: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
        
        return splits
    
    def convert_bbox_to_yolo(self, x_norm: float, y_norm: float, 
                            w_norm: float, h_norm: float) -> Tuple[float, float, float, float]:
        """
        Convert bounding box to YOLO format.
        YOLO format: <class_id> <x_center> <y_center> <width> <height> (all normalized)
        
        Args:
            x_norm: Normalized x coordinate (top-left)
            y_norm: Normalized y coordinate (top-left)
            w_norm: Normalized width
            h_norm: Normalized height
            
        Returns:
            Tuple of (x_center, y_center, width, height) in YOLO format
        """
        x_center = x_norm + w_norm / 2
        y_center = y_norm + h_norm / 2
        
        return x_center, y_center, w_norm, h_norm
    
    def process_split(self, split_name: str, df: pd.DataFrame):
        """
        Process a single split (train/val/test).
        
        Args:
            split_name: Name of the split
            df: DataFrame with bounding boxes for this split
        """
        logger.info(f"Processing {split_name} split...")
        
        images_dir = self.output_dir / split_name / 'images'
        labels_dir = self.output_dir / split_name / 'labels'
        
        # Group by image_id
        grouped = df.groupby('image_id')
        
        for image_id, group in tqdm(grouped, desc=f"Converting {split_name}"):
            # Get image path
            image_path = self.images_dir / f"{image_id}.png"
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            # Copy or link image
            dest_image = images_dir / f"{image_id}.png"
            if self.copy_images:
                shutil.copy2(image_path, dest_image)
            else:
                if dest_image.exists():
                    dest_image.unlink()
                dest_image.symlink_to(image_path.absolute())
            
            # Create label file
            label_path = labels_dir / f"{image_id}.txt"
            
            with open(label_path, 'w') as f:
                for _, row in group.iterrows():
                    # Convert to YOLO format
                    x_center, y_center, width, height = self.convert_bbox_to_yolo(
                        row['x_norm'], row['y_norm'], row['w_norm'], row['h_norm']
                    )
                    
                    # YOLO format: class_id x_center y_center width height
                    # Class ID is 0 for single class
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                    
                    self.stats['total_boxes'] += 1
            
            # Update stats
            if split_name == 'train':
                self.stats['train_images'] += 1
            elif split_name == 'val':
                self.stats['val_images'] += 1
            else:
                self.stats['test_images'] += 1
    
    def create_yaml_config(self):
        """Create YOLO dataset configuration YAML file."""
        config = {
            'path': str(self.output_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': 1,  # Number of classes
            'names': [self.class_name]
        }
        
        yaml_path = self.output_dir / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        logger.info(f"Created YOLO config: {yaml_path}")
    
    def convert(self):
        """Main conversion function."""
        logger.info("Starting YOLO format conversion...")
        
        # Load bounding boxes
        logger.info(f"Loading bounding boxes from {self.bbox_csv}")
        df = pd.read_csv(self.bbox_csv)
        
        if df.empty:
            logger.error("No bounding boxes found in CSV")
            return
        
        logger.info(f"Loaded {len(df)} bounding boxes for {df['image_id'].nunique()} images")
        self.stats['total_images'] = df['image_id'].nunique()
        
        # Create directory structure
        self.create_directory_structure()
        
        # Split dataset
        splits = self.split_dataset(df)
        
        # Process each split
        for split_name, split_df in splits.items():
            if not split_df.empty:
                self.process_split(split_name, split_df)
        
        # Create YAML config
        self.create_yaml_config()
        
        # Print statistics
        self._print_stats()
    
    def _print_stats(self):
        """Print conversion statistics."""
        logger.info("=" * 60)
        logger.info("YOLO FORMAT CONVERSION STATISTICS")
        logger.info("=" * 60)
        logger.info(f"Total images: {self.stats['total_images']}")
        logger.info(f"Train images: {self.stats['train_images']}")
        logger.info(f"Val images: {self.stats['val_images']}")
        logger.info(f"Test images: {self.stats['test_images']}")
        logger.info(f"Total bounding boxes: {self.stats['total_boxes']}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info("=" * 60)


def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert bounding boxes to YOLO format')
    parser.add_argument('--bbox-csv', type=str, default='data/dl/pseudo_bboxes.csv',
                       help='Path to CSV with bounding boxes')
    parser.add_argument('--images-dir', type=str, default='data/dl/Training/Images',
                       help='Directory containing images')
    parser.add_argument('--output-dir', type=str, default='data/dl/yolo_dataset',
                       help='Output directory for YOLO dataset')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                       help='Training data ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                       help='Validation data ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                       help='Test data ratio')
    parser.add_argument('--class-name', type=str, default='lung',
                       help='Class name')
    parser.add_argument('--no-copy', action='store_true',
                       help='Create symlinks instead of copying images')
    
    args = parser.parse_args()
    
    converter = YOLOFormatConverter(
        bbox_csv=args.bbox_csv,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        class_name=args.class_name,
        copy_images=not args.no_copy
    )
    
    converter.convert()
    
    logger.info("Conversion completed successfully!")


if __name__ == "__main__":
    main()

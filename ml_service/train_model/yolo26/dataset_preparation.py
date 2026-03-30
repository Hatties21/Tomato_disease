"""
Dataset Preparation Component for YOLO26 Training
"""

import os
import pandas as pd
import yaml
import shutil
from pathlib import Path
from typing import Dict, Any, List, Tuple
import logging

from .config import DatasetConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetPreparation:
    """
    Prepare datasets for YOLO26 training
    
    Supports:
    - RSNA Pneumonia Detection dataset
    - ChestX-ray14 (NIH) dataset
    """
    
    def __init__(self, config: DatasetConfig):
        """
        Initialize dataset preparation
        
        Args:
            config: Dataset configuration
        """
        self.config = config
        self.stats = {}
    
    def validate_dataset(self) -> Dict[str, Any]:
        """
        Validate dataset structure and integrity
        
        Returns:
            Dict with statistics: num_images, num_boxes, class_distribution
        """
        logger.info(f"Validating {self.config.dataset_type} dataset...")
        
        if self.config.dataset_type == 'rsna':
            return self._validate_rsna()
        elif self.config.dataset_type == 'chestx':
            return self._validate_chestx()
        else:
            raise ValueError(f"Unknown dataset type: {self.config.dataset_type}")
    
    def _validate_rsna(self) -> Dict[str, Any]:
        """Validate RSNA dataset"""
        # Check images directory
        images_path = Path(self.config.images_dir)
        if not images_path.exists():
            raise FileNotFoundError(f"Images directory not found: {images_path}")
        
        # Count images
        image_files = list(images_path.glob("*.png")) + list(images_path.glob("*.jpg"))
        num_images = len(image_files)
        
        # Load annotations
        if not os.path.exists(self.config.annotations_file):
            raise FileNotFoundError(f"Annotations file not found: {self.config.annotations_file}")
        
        df = pd.read_csv(self.config.annotations_file)
        num_boxes = len(df)
        
        # Class distribution (RSNA has single class: pneumonia)
        class_dist = {'pneumonia': num_boxes}
        
        stats = {
            'num_images': num_images,
            'num_boxes': num_boxes,
            'class_distribution': class_dist,
            'dataset_type': 'rsna'
        }
        
        logger.info(f"✓ RSNA dataset validated: {num_images} images, {num_boxes} boxes")
        self.stats = stats
        return stats
    
    def _validate_chestx(self) -> Dict[str, Any]:
        """Validate ChestX-ray14 dataset"""
        # Check images directory
        images_path = Path(self.config.images_dir)
        if not images_path.exists():
            raise FileNotFoundError(f"Images directory not found: {images_path}")
        
        # Count images (ChestX has subdirectories)
        image_files = []
        for subdir in images_path.glob("images_*"):
            image_files.extend(list(subdir.glob("*.png")))
        num_images = len(image_files)
        
        # Load bounding box annotations
        if not os.path.exists(self.config.annotations_file):
            raise FileNotFoundError(f"Annotations file not found: {self.config.annotations_file}")
        
        df = pd.read_csv(self.config.annotations_file)
        num_boxes = len(df)
        
        # Class distribution
        if 'Finding Label' in df.columns:
            class_dist = df['Finding Label'].value_counts().to_dict()
        else:
            class_dist = {}
        
        stats = {
            'num_images': num_images,
            'num_boxes': num_boxes,
            'class_distribution': class_dist,
            'dataset_type': 'chestx'
        }
        
        logger.info(f"✓ ChestX-ray14 dataset validated: {num_images} images, {num_boxes} boxes")
        self.stats = stats
        return stats
    
    def prepare_yolo_format(self, output_dir: str) -> str:
        """
        Convert dataset to YOLO format
        
        Args:
            output_dir: Output directory for YOLO format dataset
            
        Returns:
            Path to data.yaml configuration file
        """
        logger.info(f"Converting {self.config.dataset_type} to YOLO format...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if self.config.dataset_type == 'rsna':
            return self._prepare_rsna_yolo(output_path)
        elif self.config.dataset_type == 'chestx':
            return self._prepare_chestx_yolo(output_path)
        else:
            raise ValueError(f"Unknown dataset type: {self.config.dataset_type}")
    
    def _prepare_rsna_yolo(self, output_path: Path) -> str:
        """Prepare RSNA dataset in YOLO format"""
        # Create directory structure
        for split in ['train', 'val', 'test']:
            (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
            (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Load annotations
        df = pd.read_csv(self.config.annotations_file)
        
        # Get unique image IDs
        image_ids = df['patientId'].unique()
        
        # Split dataset
        train_ids, val_ids, test_ids = self._split_dataset(image_ids)
        
        # Process each split
        splits = {
            'train': train_ids,
            'val': val_ids,
            'test': test_ids
        }
        
        for split_name, ids in splits.items():
            self._process_rsna_split(df, ids, output_path / split_name, split_name)
        
        # Create data.yaml
        data_yaml_path = output_path / 'data.yaml'
        self._create_data_yaml(output_path, data_yaml_path)
        
        logger.info(f"✓ RSNA dataset prepared in YOLO format: {data_yaml_path}")
        return str(data_yaml_path)
    
    def _prepare_chestx_yolo(self, output_path: Path) -> str:
        """Prepare ChestX-ray14 dataset in YOLO format"""
        # Similar to RSNA but handles multiple classes
        # Create directory structure
        for split in ['train', 'val', 'test']:
            (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
            (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Load annotations
        df = pd.read_csv(self.config.annotations_file)
        
        # Get unique image IDs
        image_ids = df['Image Index'].unique()
        
        # Split dataset
        train_ids, val_ids, test_ids = self._split_dataset(image_ids)
        
        # Process each split
        splits = {
            'train': train_ids,
            'val': val_ids,
            'test': test_ids
        }
        
        for split_name, ids in splits.items():
            self._process_chestx_split(df, ids, output_path / split_name, split_name)
        
        # Create data.yaml
        data_yaml_path = output_path / 'data.yaml'
        self._create_data_yaml(output_path, data_yaml_path, num_classes=14)
        
        logger.info(f"✓ ChestX-ray14 dataset prepared in YOLO format: {data_yaml_path}")
        return str(data_yaml_path)
    
    def _split_dataset(self, image_ids: List[str]) -> Tuple[List[str], List[str], List[str]]:
        """Split dataset into train/val/test"""
        import random
        random.seed(42)
        
        ids = list(image_ids)
        random.shuffle(ids)
        
        n = len(ids)
        train_end = int(n * self.config.train_ratio)
        val_end = train_end + int(n * self.config.val_ratio)
        
        train_ids = ids[:train_end]
        val_ids = ids[train_end:val_end]
        test_ids = ids[val_end:]
        
        logger.info(f"Split: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
        return train_ids, val_ids, test_ids
    
    def _process_rsna_split(self, df: pd.DataFrame, image_ids: List[str], 
                           output_path: Path, split_name: str):
        """Process RSNA split"""
        for img_id in image_ids:
            # Get annotations for this image
            img_annotations = df[df['patientId'] == img_id]
            
            if len(img_annotations) == 0:
                continue
            
            # Copy image
            src_image = Path(self.config.images_dir) / f"{img_id}.png"
            if not src_image.exists():
                src_image = Path(self.config.images_dir) / f"{img_id}.jpg"
            
            if src_image.exists():
                dst_image = output_path / 'images' / src_image.name
                shutil.copy2(src_image, dst_image)
                
                # Create label file
                label_file = output_path / 'labels' / f"{img_id}.txt"
                with open(label_file, 'w') as f:
                    for _, row in img_annotations.iterrows():
                        # Convert to YOLO format: class_id x_center y_center width height (normalized)
                        # RSNA has single class (0)
                        class_id = 0
                        x_center = row['x'] + row['width'] / 2
                        y_center = row['y'] + row['height'] / 2
                        
                        # Normalize by image size (assuming 1024x1024)
                        img_width = 1024
                        img_height = 1024
                        
                        x_center_norm = x_center / img_width
                        y_center_norm = y_center / img_height
                        width_norm = row['width'] / img_width
                        height_norm = row['height'] / img_height
                        
                        f.write(f"{class_id} {x_center_norm} {y_center_norm} {width_norm} {height_norm}\n")
    
    def _process_chestx_split(self, df: pd.DataFrame, image_ids: List[str],
                             output_path: Path, split_name: str):
        """Process ChestX-ray14 split"""
        # Map class names to IDs
        class_to_id = {name: idx for idx, name in enumerate(self.config.class_names)}
        
        for img_id in image_ids:
            # Get annotations for this image
            img_annotations = df[df['Image Index'] == img_id]
            
            if len(img_annotations) == 0:
                continue
            
            # Find image file
            src_image = None
            for subdir in Path(self.config.images_dir).glob("images_*"):
                candidate = subdir / img_id
                if candidate.exists():
                    src_image = candidate
                    break
            
            if src_image and src_image.exists():
                dst_image = output_path / 'images' / src_image.name
                shutil.copy2(src_image, dst_image)
                
                # Create label file
                label_file = output_path / 'labels' / f"{src_image.stem}.txt"
                with open(label_file, 'w') as f:
                    for _, row in img_annotations.iterrows():
                        # Get class ID
                        class_name = row['Finding Label']
                        class_id = class_to_id.get(class_name, 0)
                        
                        # Convert to YOLO format
                        x_center = row['Bbox [x'] + row['w'] / 2
                        y_center = row['y'] + row['h]'] / 2
                        
                        # Normalize
                        img_width = 1024
                        img_height = 1024
                        
                        x_center_norm = x_center / img_width
                        y_center_norm = y_center / img_height
                        width_norm = row['w'] / img_width
                        height_norm = row['h]'] / img_height
                        
                        f.write(f"{class_id} {x_center_norm} {y_center_norm} {width_norm} {height_norm}\n")
    
    def _create_data_yaml(self, dataset_path: Path, output_file: Path, num_classes: int = 1):
        """Create data.yaml configuration file"""
        data_config = {
            'path': str(dataset_path.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': num_classes,
            'names': self.config.class_names[:num_classes] if num_classes > 1 else ['pneumonia']
        }
        
        with open(output_file, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
    
    def generate_dataset_statistics(self) -> Dict[str, Any]:
        """
        Generate comprehensive dataset statistics
        
        Returns:
            Dict with detailed statistics
        """
        if not self.stats:
            self.validate_dataset()
        
        return {
            **self.stats,
            'train_ratio': self.config.train_ratio,
            'val_ratio': self.config.val_ratio,
            'test_ratio': self.config.test_ratio,
        }

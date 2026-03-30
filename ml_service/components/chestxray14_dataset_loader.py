"""
ChestX-ray14 (NIH) Dataset Loader

This module handles loading and preparing the ChestX-ray14 dataset as an alternative
to VinDr-CXR while waiting for PhysioNet approval.

Dataset Info:
- 112,120 chest X-ray images from 30,805 patients
- 14 disease classes (some images have multiple labels)
- Bounding boxes available for 8 diseases (~1,000 images)
- Already available in: data/Data_Entry_2017.csv, data/BBox_List_2017.csv

Reference: https://www.kaggle.com/datasets/nih-chest-xrays/data
Paper: https://arxiv.org/abs/1705.02315
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException


class ChestXray14DatasetLoader:
    """
    Loader for NIH ChestX-ray14 dataset
    """
    
    # ChestX-ray14 disease classes (14 classes)
    DISEASE_CLASSES = [
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",  # Pleural Effusion
        "Infiltration",
        "Mass",
        "Nodule",
        "Pneumonia",
        "Pneumothorax",
        "Consolidation",
        "Edema",
        "Emphysema",
        "Fibrosis",
        "Pleural_Thickening",
        "Hernia"
    ]
    
    # Diseases with bounding box annotations
    BBOX_DISEASES = [
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",
        "Infiltration",
        "Mass",
        "Nodule",
        "Pneumonia",
        "Pneumothorax"
    ]
    
    def __init__(
        self, 
        data_dir: str = "data/images_001",
        images_dirs: List[str] = None
    ):
        """
        Initialize ChestX-ray14 dataset loader
        
        Args:
            data_dir: Directory containing CSV files and image folders
            images_dirs: List of image directories (images_001 to images_012)
                        If None, will auto-detect all images_* folders
        """
        self.data_dir = Path(data_dir)
        
        # Auto-detect image directories if not provided
        if images_dirs is None:
            self.images_dirs = []
            for i in range(1, 13):  # images_001 to images_012
                img_dir = self.data_dir / f"images_{i:03d}" / "images"
                if img_dir.exists():
                    self.images_dirs.append(img_dir)
            logging.info(f"Auto-detected {len(self.images_dirs)} image directories")
        else:
            self.images_dirs = [Path(d) for d in images_dirs]
        
        # CSV file paths
        self.labels_file = self.data_dir / "Data_Entry_2017.csv"
        self.bbox_file = self.data_dir / "BBox_List_2017.csv"
        
        logging.info(f"ChestX-ray14 dataset directory: {self.data_dir}")
        logging.info(f"Image directories: {len(self.images_dirs)} folders")
    
    def check_dataset_availability(self) -> bool:
        """
        Check if dataset files are available
        
        Returns:
            True if dataset is available, False otherwise
        """
        if not self.labels_file.exists():
            logging.error(f"Labels file not found: {self.labels_file}")
            return False
        
        if not self.bbox_file.exists():
            logging.warning(f"Bounding box file not found: {self.bbox_file}")
            logging.warning("Will proceed without bounding boxes")
        
        if len(self.images_dirs) == 0:
            logging.error(f"No image directories found in {self.data_dir}")
            return False
        
        # Check if at least one image directory has images
        has_images = False
        for img_dir in self.images_dirs:
            if img_dir.exists() and any(img_dir.iterdir()):
                has_images = True
                break
        
        if not has_images:
            logging.error("No images found in any directory")
            return False
        
        logging.info(f"✓ Dataset files found ({len(self.images_dirs)} image folders)")
        return True
    
    def load_labels(self) -> pd.DataFrame:
        """
        Load image labels from Data_Entry_2017.csv
        
        Returns:
            DataFrame with columns: Image Index, Finding Labels, Follow-up #, 
                                   Patient ID, Patient Age, Patient Gender, 
                                   View Position, OriginalImage[Width/Height], 
                                   OriginalImagePixelSpacing[X/Y]
        """
        try:
            logging.info(f"Loading labels from: {self.labels_file}")
            df = pd.read_csv(self.labels_file)
            
            logging.info(f"✓ Loaded {len(df)} image labels")
            logging.info(f"  Unique patients: {df['Patient ID'].nunique()}")
            logging.info(f"  Columns: {df.columns.tolist()}")
            
            return df
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def load_bounding_boxes(self) -> pd.DataFrame:
        """
        Load bounding box annotations from BBox_List_2017.csv
        
        Returns:
            DataFrame with columns: Image Index, Finding Label, x, y, w, h
        """
        try:
            if not self.bbox_file.exists():
                logging.warning("Bounding box file not found, returning empty DataFrame")
                return pd.DataFrame(columns=['Image Index', 'Finding Label', 'x', 'y', 'w', 'h'])
            
            logging.info(f"Loading bounding boxes from: {self.bbox_file}")
            df = pd.read_csv(self.bbox_file)
            
            logging.info(f"✓ Loaded {len(df)} bounding box annotations")
            logging.info(f"  Unique images with boxes: {df['Image Index'].nunique()}")
            logging.info(f"  Diseases with boxes: {df['Finding Label'].unique().tolist()}")
            
            return df
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def parse_finding_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse multi-label finding strings into binary columns
        
        Args:
            df: DataFrame with 'Finding Labels' column
            
        Returns:
            DataFrame with additional binary columns for each disease
        """
        try:
            logging.info("Parsing finding labels...")
            
            # Create binary columns for each disease
            for disease in self.DISEASE_CLASSES:
                df[disease] = df['Finding Labels'].apply(
                    lambda x: 1 if disease in str(x) else 0
                )
            
            # Add 'No Finding' column
            df['No Finding'] = df['Finding Labels'].apply(
                lambda x: 1 if x == 'No Finding' else 0
            )
            
            # Count diseases per image
            df['Disease Count'] = df[self.DISEASE_CLASSES].sum(axis=1)
            
            logging.info("✓ Finding labels parsed")
            logging.info(f"  Images with no findings: {df['No Finding'].sum()}")
            logging.info(f"  Images with 1+ diseases: {(df['Disease Count'] > 0).sum()}")
            logging.info(f"  Images with 2+ diseases: {(df['Disease Count'] >= 2).sum()}")
            
            return df
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def merge_labels_and_boxes(
        self, 
        labels_df: pd.DataFrame, 
        bbox_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Merge labels with bounding box annotations
        
        Args:
            labels_df: DataFrame with image labels
            bbox_df: DataFrame with bounding boxes
            
        Returns:
            DataFrame with merged data
        """
        try:
            logging.info("Merging labels with bounding boxes...")
            
            # Convert bounding boxes to pascal_voc format (x_min, y_min, x_max, y_max)
            if len(bbox_df) > 0:
                # Column names in BBox_List_2017.csv are: 'Bbox [x', 'y', 'w', 'h]'
                bbox_df['x_min'] = bbox_df['Bbox [x']
                bbox_df['y_min'] = bbox_df['y']
                bbox_df['x_max'] = bbox_df['Bbox [x'] + bbox_df['w']
                bbox_df['y_max'] = bbox_df['y'] + bbox_df['h]']
                
                # Rename columns for consistency
                bbox_df = bbox_df.rename(columns={
                    'Image Index': 'image_id',
                    'Finding Label': 'class_name'
                })
                
                # Select relevant columns
                bbox_df = bbox_df[['image_id', 'class_name', 'x_min', 'y_min', 'x_max', 'y_max']]
            
            logging.info(f"✓ Merged {len(bbox_df)} bounding boxes")
            
            return bbox_df
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def validate_bounding_boxes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate bounding box coordinates
        
        Args:
            df: DataFrame with bounding box annotations
            
        Returns:
            DataFrame with only valid bounding boxes
        """
        try:
            if len(df) == 0:
                return df
            
            logging.info("Validating bounding box coordinates...")
            
            initial_count = len(df)
            
            # Filter valid bounding boxes
            valid_mask = (
                (df['x_min'] >= 0) &
                (df['y_min'] >= 0) &
                (df['x_max'] > df['x_min']) &
                (df['y_max'] > df['y_min']) &
                (df['x_max'] <= 3000) &  # Reasonable max
                (df['y_max'] <= 3000)
            )
            
            df_valid = df[valid_mask].copy()
            
            removed_count = initial_count - len(df_valid)
            if removed_count > 0:
                logging.warning(f"⚠ Removed {removed_count} invalid bounding boxes")
            
            logging.info(f"✓ {len(df_valid)} valid bounding boxes")
            
            return df_valid
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def create_train_test_split(
        self,
        labels_df: pd.DataFrame,
        bbox_df: pd.DataFrame,
        train_ratio: float = 0.8,
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create train/test split at patient level (to avoid data leakage)
        
        Args:
            labels_df: DataFrame with image labels
            bbox_df: DataFrame with bounding boxes
            train_ratio: Ratio of training data
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_labels, test_labels, train_boxes, test_boxes)
        """
        try:
            logging.info(f"Creating train/test split (ratio: {train_ratio:.3f})...")
            
            # Split by patient ID to avoid data leakage
            unique_patients = labels_df['Patient ID'].unique()
            n_patients = len(unique_patients)
            n_train = int(n_patients * train_ratio)
            
            # Shuffle and split
            np.random.seed(random_seed)
            shuffled_patients = np.random.permutation(unique_patients)
            
            train_patients = set(shuffled_patients[:n_train])
            test_patients = set(shuffled_patients[n_train:])
            
            # Split labels
            train_labels = labels_df[labels_df['Patient ID'].isin(train_patients)].copy()
            test_labels = labels_df[labels_df['Patient ID'].isin(test_patients)].copy()
            
            # Split bounding boxes
            if len(bbox_df) > 0:
                train_boxes = bbox_df[bbox_df['image_id'].isin(train_labels['Image Index'])].copy()
                test_boxes = bbox_df[bbox_df['image_id'].isin(test_labels['Image Index'])].copy()
            else:
                train_boxes = pd.DataFrame()
                test_boxes = pd.DataFrame()
            
            logging.info(f"✓ Train set: {len(train_patients)} patients, {len(train_labels)} images, {len(train_boxes)} boxes")
            logging.info(f"✓ Test set: {len(test_patients)} patients, {len(test_labels)} images, {len(test_boxes)} boxes")
            
            return train_labels, test_labels, train_boxes, test_boxes
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def save_split_metadata(
        self,
        train_labels: pd.DataFrame,
        test_labels: pd.DataFrame,
        train_boxes: pd.DataFrame,
        test_boxes: pd.DataFrame,
        output_dir: str = "Artifacts"
    ):
        """
        Save train/test split metadata
        
        Args:
            train_labels: Training labels DataFrame
            test_labels: Test labels DataFrame
            train_boxes: Training bounding boxes DataFrame
            test_boxes: Test bounding boxes DataFrame
            output_dir: Output directory
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save labels
            train_labels.to_csv(output_path / "lung_train_labels.csv", index=False)
            test_labels.to_csv(output_path / "lung_test_labels.csv", index=False)
            logging.info(f"✓ Saved label splits to {output_path}")
            
            # Save bounding boxes
            if len(train_boxes) > 0:
                train_boxes.to_csv(output_path / "lung_train_boxes.csv", index=False)
                test_boxes.to_csv(output_path / "lung_test_boxes.csv", index=False)
                logging.info(f"✓ Saved bounding box splits to {output_path}")
            
            # Save summary
            summary = {
                "dataset": "ChestX-ray14 (NIH)",
                "total_images": int(len(train_labels) + len(test_labels)),
                "train_images": int(len(train_labels)),
                "test_images": int(len(test_labels)),
                "train_patients": int(train_labels['Patient ID'].nunique()),
                "test_patients": int(test_labels['Patient ID'].nunique()),
                "train_boxes": int(len(train_boxes)),
                "test_boxes": int(len(test_boxes)),
                "disease_classes": self.DISEASE_CLASSES,
                "bbox_diseases": self.BBOX_DISEASES
            }
            
            summary_file = output_path / "lung_data_split_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
            logging.info(f"✓ Saved summary to {summary_file}")
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def get_class_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """
        Get distribution of diseases in the dataset
        
        Args:
            df: DataFrame with parsed disease columns
            
        Returns:
            Dictionary mapping disease names to counts
        """
        try:
            class_counts = {}
            
            for disease in self.DISEASE_CLASSES:
                if disease in df.columns:
                    count = df[disease].sum()
                    class_counts[disease] = int(count)
            
            # Add No Finding
            if 'No Finding' in df.columns:
                class_counts['No Finding'] = int(df['No Finding'].sum())
            
            logging.info("Disease distribution:")
            for disease, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                logging.info(f"  {disease}: {count}")
            
            return class_counts
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def prepare_dataset(self) -> bool:
        """
        Complete dataset preparation workflow
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logging.info("=" * 80)
            logging.info("ChestX-ray14 Dataset Preparation")
            logging.info("=" * 80)
            
            # Step 1: Check dataset availability
            if not self.check_dataset_availability():
                logging.error("Dataset not available")
                return False
            
            # Step 2: Load labels
            labels_df = self.load_labels()
            
            # Step 3: Parse finding labels
            labels_df = self.parse_finding_labels(labels_df)
            
            # Step 4: Load bounding boxes
            bbox_df = self.load_bounding_boxes()
            
            # Step 5: Merge and validate
            bbox_df = self.merge_labels_and_boxes(labels_df, bbox_df)
            bbox_df = self.validate_bounding_boxes(bbox_df)
            
            # Step 6: Get class distribution
            self.get_class_distribution(labels_df)
            
            # Step 7: Create train/test split
            train_labels, test_labels, train_boxes, test_boxes = \
                self.create_train_test_split(labels_df, bbox_df)
            
            # Step 8: Save metadata
            self.save_split_metadata(train_labels, test_labels, train_boxes, test_boxes)
            
            logging.info("=" * 80)
            logging.info("✓ Dataset preparation complete!")
            logging.info("=" * 80)
            
            return True
            
        except Exception as e:
            raise MLServiceException(e, sys)


def main():
    """Main function for testing"""
    try:
        # Initialize loader
        loader = ChestXray14DatasetLoader(
            data_dir="data/images_001"
        )
        
        # Prepare dataset
        success = loader.prepare_dataset()
        
        if success:
            print("\n✓ ChestX-ray14 dataset preparation successful!")
            print("\nFiles created:")
            print("  - Artifacts/lung_train_labels.csv")
            print("  - Artifacts/lung_test_labels.csv")
            print("  - Artifacts/lung_train_boxes.csv")
            print("  - Artifacts/lung_test_boxes.csv")
            print("  - Artifacts/lung_data_split_summary.json")
            print("\nNext steps:")
            print("  1. Implement PyTorch Dataset class")
            print("  2. Train YOLOv8 detection model")
            print("  3. Evaluate on test set")
        else:
            print("\n⚠ Dataset preparation failed")
            
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()

"""
VinDr-CXR Dataset Loader and Preparation

This module handles downloading, extracting, and preparing the VinDr-CXR dataset
for training the lung disease detection model.

Dataset Info:
- 18,000 chest X-ray images
- 22 critical findings with bounding boxes
- 6 diagnoses (global labels)
- Training set: 15,000 images (3 radiologists per image)
- Test set: 3,000 images (5 radiologists consensus)

Reference: https://vindr.ai/datasets/cxr
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import shutil
from tqdm import tqdm
import requests
from zipfile import ZipFile
import logging

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException


class VinDrCXRDatasetLoader:
    """
    Loader for VinDr-CXR dataset with annotation parsing and validation
    """
    
    # VinDr-CXR finding classes (22 findings)
    FINDING_CLASSES = [
        "Aortic enlargement",
        "Atelectasis",
        "Calcification",
        "Cardiomegaly",
        "Consolidation",
        "ILD",  # Interstitial Lung Disease
        "Infiltration",
        "Lung Opacity",
        "Nodule/Mass",
        "Other lesion",
        "Pleural effusion",
        "Pleural thickening",
        "Pneumothorax",
        "Pulmonary fibrosis",
        "No finding"
    ]
    
    # Additional classes for our system (to match 14 classes)
    EXTENDED_CLASSES = [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",  # Will map from Pleural effusion
        "Pleural Effusion",
        "Emphysema",  # Will map from ILD
        "Fibrosis",  # Will map from Pulmonary fibrosis
        "Infiltration",
        "Mass",  # Will map from Nodule/Mass
        "Nodule",  # Will map from Nodule/Mass
        "Pneumonia",  # Will map from Consolidation
        "Pneumothorax",
        "Pleural Thickening",
        "Tuberculosis"  # Will need to identify from patterns
    ]
    
    def __init__(self, data_dir: str = "data/vindrcxr"):
        """
        Initialize VinDr-CXR dataset loader
        
        Args:
            data_dir: Directory to store the dataset
        """
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.annotations_dir = self.data_dir / "annotations"
        
        # Create directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        
        logging.info(f"VinDr-CXR dataset directory: {self.data_dir}")
    
    def download_dataset(self, force_download: bool = False):
        """
        Download VinDr-CXR dataset from PhysioNet
        
        Note: VinDr-CXR requires PhysioNet credentialed access.
        Users need to:
        1. Create account at https://physionet.org/
        2. Complete required training
        3. Request access to VinDr-CXR dataset
        4. Download manually or use wget with credentials
        
        Args:
            force_download: Force re-download even if files exist
        """
        logging.info("=" * 80)
        logging.info("VinDr-CXR Dataset Download Instructions")
        logging.info("=" * 80)
        logging.info("")
        logging.info("VinDr-CXR requires PhysioNet credentialed access.")
        logging.info("")
        logging.info("Steps to download:")
        logging.info("1. Go to: https://physionet.org/content/vindr-cxr/1.0.0/")
        logging.info("2. Create PhysioNet account and complete required training")
        logging.info("3. Request access to the dataset")
        logging.info("4. Once approved, download using one of these methods:")
        logging.info("")
        logging.info("   Method A - Manual Download:")
        logging.info("   - Download 'images.zip' and 'annotations.csv'")
        logging.info(f"   - Extract to: {self.data_dir}")
        logging.info("")
        logging.info("   Method B - wget (after getting credentials):")
        logging.info("   wget -r -N -c -np --user YOUR_USERNAME --ask-password \\")
        logging.info("        https://physionet.org/files/vindr-cxr/1.0.0/")
        logging.info("")
        logging.info("=" * 80)
        
        # Check if dataset already exists
        annotation_file = self.annotations_dir / "annotations.csv"
        if annotation_file.exists() and not force_download:
            logging.info(f"✓ Annotations file found: {annotation_file}")
            return True
        
        logging.warning("⚠ Dataset not found. Please download manually following instructions above.")
        return False
    
    def load_annotations(self) -> pd.DataFrame:
        """
        Load and parse VinDr-CXR annotations
        
        Returns:
            DataFrame with columns: image_id, class_name, x_min, y_min, x_max, y_max, rad_id
        
        Raises:
            MLServiceException: If annotations file not found or invalid
        """
        try:
            annotation_file = self.annotations_dir / "annotations.csv"
            
            if not annotation_file.exists():
                # Try alternative location
                annotation_file = self.data_dir / "annotations.csv"
            
            if not annotation_file.exists():
                raise FileNotFoundError(
                    f"Annotations file not found. Please download VinDr-CXR dataset first.\n"
                    f"Expected location: {annotation_file}"
                )
            
            logging.info(f"Loading annotations from: {annotation_file}")
            df = pd.read_csv(annotation_file)
            
            logging.info(f"✓ Loaded {len(df)} annotations")
            logging.info(f"  Columns: {df.columns.tolist()}")
            logging.info(f"  Unique images: {df['image_id'].nunique()}")
            logging.info(f"  Unique classes: {df['class_name'].nunique()}")
            
            return df
            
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
            logging.info("Validating bounding box coordinates...")
            
            initial_count = len(df)
            
            # Check for required columns
            required_cols = ['x_min', 'y_min', 'x_max', 'y_max']
            for col in required_cols:
                if col not in df.columns:
                    logging.warning(f"Column '{col}' not found in annotations")
                    return df
            
            # Filter valid bounding boxes
            valid_mask = (
                (df['x_min'] >= 0) &
                (df['y_min'] >= 0) &
                (df['x_max'] > df['x_min']) &
                (df['y_max'] > df['y_min']) &
                (df['x_max'] <= 3000) &  # Reasonable max image size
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
        df: pd.DataFrame,
        train_ratio: float = 0.833,  # 15,000 / 18,000
        random_seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create train/test split matching VinDr-CXR official split
        
        Args:
            df: DataFrame with annotations
            train_ratio: Ratio of training data (default 0.833 = 15,000/18,000)
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_df, test_df)
        """
        try:
            logging.info(f"Creating train/test split (ratio: {train_ratio:.3f})...")
            
            # Get unique image IDs
            unique_images = df['image_id'].unique()
            n_images = len(unique_images)
            n_train = int(n_images * train_ratio)
            
            # Shuffle and split
            np.random.seed(random_seed)
            shuffled_images = np.random.permutation(unique_images)
            
            train_images = set(shuffled_images[:n_train])
            test_images = set(shuffled_images[n_train:])
            
            # Split dataframe
            train_df = df[df['image_id'].isin(train_images)].copy()
            test_df = df[df['image_id'].isin(test_images)].copy()
            
            logging.info(f"✓ Train set: {len(train_images)} images, {len(train_df)} annotations")
            logging.info(f"✓ Test set: {len(test_images)} images, {len(test_df)} annotations")
            
            return train_df, test_df
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def save_split_metadata(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_dir: str = "Artifacts"
    ):
        """
        Save train/test split metadata to CSV files
        
        Args:
            train_df: Training set DataFrame
            test_df: Test set DataFrame
            output_dir: Directory to save metadata files
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save train split
            train_file = output_path / "lung_train_data.csv"
            train_df.to_csv(train_file, index=False)
            logging.info(f"✓ Saved train split: {train_file}")
            
            # Save test split
            test_file = output_path / "lung_test_data.csv"
            test_df.to_csv(test_file, index=False)
            logging.info(f"✓ Saved test split: {test_file}")
            
            # Save summary statistics
            summary = {
                "train_images": int(train_df['image_id'].nunique()),
                "test_images": int(test_df['image_id'].nunique()),
                "train_annotations": int(len(train_df)),
                "test_annotations": int(len(test_df)),
                "classes": train_df['class_name'].unique().tolist()
            }
            
            summary_file = output_path / "lung_data_split_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
            logging.info(f"✓ Saved split summary: {summary_file}")
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def get_class_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """
        Get distribution of classes in the dataset
        
        Args:
            df: DataFrame with annotations
            
        Returns:
            Dictionary mapping class names to counts
        """
        try:
            class_counts = df['class_name'].value_counts().to_dict()
            
            logging.info("Class distribution:")
            for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                logging.info(f"  {class_name}: {count}")
            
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
            logging.info("VinDr-CXR Dataset Preparation")
            logging.info("=" * 80)
            
            # Step 1: Check/download dataset
            if not self.download_dataset():
                logging.error("Dataset not available. Please download manually.")
                return False
            
            # Step 2: Load annotations
            df = self.load_annotations()
            
            # Step 3: Validate bounding boxes
            df_valid = self.validate_bounding_boxes(df)
            
            # Step 4: Get class distribution
            self.get_class_distribution(df_valid)
            
            # Step 5: Create train/test split
            train_df, test_df = self.create_train_test_split(df_valid)
            
            # Step 6: Save split metadata
            self.save_split_metadata(train_df, test_df)
            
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
        loader = VinDrCXRDatasetLoader(data_dir="data/vindrcxr")
        
        # Prepare dataset
        success = loader.prepare_dataset()
        
        if success:
            print("\n✓ Dataset preparation successful!")
            print("  Next steps:")
            print("  1. Implement data augmentation")
            print("  2. Create PyTorch Dataset class")
            print("  3. Train detection model")
        else:
            print("\n⚠ Dataset preparation incomplete.")
            print("  Please download VinDr-CXR dataset manually.")
            
    except Exception as e:
        logging.error(f"Error in dataset preparation: {str(e)}")
        raise


if __name__ == "__main__":
    main()

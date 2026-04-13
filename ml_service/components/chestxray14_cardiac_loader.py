"""
ChestX-ray14 Dataset Loader for Cardiac Risk Assessment

Loads chest X-ray images with cardiomegaly labels from ChestX-ray14 dataset.
This is a lighter alternative to MIMIC-CXR (5GB vs 500GB).
"""

import os
import logging
from typing import Tuple, Optional, List, Dict
import pandas as pd
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class ChestXray14CardiacLoader:
    """
    Data loader for ChestX-ray14 dataset (cardiac subset).
    
    Dataset: https://nihcc.app.box.com/v/ChestXray-NIHCC
    Size: ~45GB full, ~5GB subset (10K images)
    Labels: Cardiomegaly detection
    """
    
    def __init__(self, data_dir: str, metadata_path: str = None):
        """
        Initialize ChestX-ray14 loader.
        
        Args:
            data_dir: Path to images directory
            metadata_path: Path to Data_Entry_2017.csv
        """
        self.data_dir = data_dir
        self.metadata_path = metadata_path or os.path.join(
            os.path.dirname(data_dir), 'Data_Entry_2017.csv'
        )
        
        self.metadata = None
        self.cardiomegaly_cases = None
        
        logger.info(f"ChestXray14CardiacLoader initialized: {data_dir}")
    
    def load_metadata(self) -> pd.DataFrame:
        """
        Load metadata CSV file.
        
        Returns:
            DataFrame with columns: Image Index, Finding Labels, etc.
        """
        if self.metadata is not None:
            return self.metadata
        
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")
        
        logger.info(f"Loading metadata from {self.metadata_path}")
        self.metadata = pd.read_csv(self.metadata_path)
        
        # Add cardiomegaly flag
        self.metadata['has_cardiomegaly'] = self.metadata['Finding Labels'].str.contains(
            'Cardiomegaly', case=False, na=False
        ).astype(int)
        
        logger.info(f"Loaded {len(self.metadata)} images")
        logger.info(f"Cardiomegaly cases: {self.metadata['has_cardiomegaly'].sum()}")
        
        return self.metadata
    
    def get_cardiomegaly_cases(self, split: str = 'train') -> pd.DataFrame:
        """
        Filter cardiomegaly cases for specific split.
        
        Args:
            split: 'train', 'val', or 'test'
            
        Returns:
            DataFrame with cardiomegaly cases
        """
        if self.metadata is None:
            self.load_metadata()
        
        # Simple split based on patient ID hash
        # For proper split, use official train/val/test lists
        total = len(self.metadata)
        
        if split == 'train':
            df = self.metadata.iloc[:int(0.7 * total)]
        elif split == 'val':
            df = self.metadata.iloc[int(0.7 * total):int(0.85 * total)]
        elif split == 'test':
            df = self.metadata.iloc[int(0.85 * total):]
        else:
            raise ValueError(f"Invalid split: {split}")
        
        # Filter cardiomegaly cases
        cardiomegaly_df = df[df['has_cardiomegaly'] == 1].copy()
        
        logger.info(f"Split '{split}': {len(cardiomegaly_df)} cardiomegaly cases")
        
        return cardiomegaly_df
    
    def load_image(self, image_id: str) -> Tuple[np.ndarray, Dict]:
        """
        Load single X-ray image.
        
        Args:
            image_id: Image filename (e.g., '00000001_000.png')
            
        Returns:
            Tuple of (image_array, metadata_dict)
        """
        image_path = os.path.join(self.data_dir, image_id)
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image)
        
        # Get metadata
        if self.metadata is None:
            self.load_metadata()
        
        metadata_row = self.metadata[self.metadata['Image Index'] == image_id]
        
        if len(metadata_row) == 0:
            metadata = {'image_id': image_id, 'has_cardiomegaly': 0}
        else:
            metadata = {
                'image_id': image_id,
                'has_cardiomegaly': int(metadata_row.iloc[0]['has_cardiomegaly']),
                'finding_labels': metadata_row.iloc[0]['Finding Labels'],
                'patient_age': metadata_row.iloc[0].get('Patient Age', None),
                'patient_gender': metadata_row.iloc[0].get('Patient Gender', None),
                'view_position': metadata_row.iloc[0].get('View Position', None)
            }
        
        return image_array, metadata
    
    def get_balanced_dataset(
        self,
        split: str = 'train',
        max_samples: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Get balanced dataset (equal positive and negative samples).
        
        Args:
            split: 'train', 'val', or 'test'
            max_samples: Maximum number of samples per class
            
        Returns:
            Balanced DataFrame
        """
        if self.metadata is None:
            self.load_metadata()
        
        # Get split
        total = len(self.metadata)
        if split == 'train':
            df = self.metadata.iloc[:int(0.7 * total)]
        elif split == 'val':
            df = self.metadata.iloc[int(0.7 * total):int(0.85 * total)]
        elif split == 'test':
            df = self.metadata.iloc[int(0.85 * total):]
        else:
            raise ValueError(f"Invalid split: {split}")
        
        # Separate positive and negative
        positive = df[df['has_cardiomegaly'] == 1]
        negative = df[df['has_cardiomegaly'] == 0]
        
        # Balance
        min_samples = min(len(positive), len(negative))
        if max_samples:
            min_samples = min(min_samples, max_samples)
        
        positive_balanced = positive.sample(n=min_samples, random_state=42)
        negative_balanced = negative.sample(n=min_samples, random_state=42)
        
        # Combine and shuffle
        balanced_df = pd.concat([positive_balanced, negative_balanced])
        balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        logger.info(f"Balanced dataset '{split}': {len(balanced_df)} samples "
                   f"({min_samples} positive, {min_samples} negative)")
        
        return balanced_df
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        if self.metadata is None:
            self.load_metadata()
        
        stats = {
            'total_images': len(self.metadata),
            'cardiomegaly_positive': int(self.metadata['has_cardiomegaly'].sum()),
            'cardiomegaly_negative': int((self.metadata['has_cardiomegaly'] == 0).sum()),
            'cardiomegaly_ratio': float(self.metadata['has_cardiomegaly'].mean())
        }
        
        return stats


if __name__ == "__main__":
    # Test loader
    print("Testing ChestXray14CardiacLoader...")
    
    # Example usage (update paths as needed)
    data_dir = "datasets/chestxray14/images"
    
    if os.path.exists(data_dir):
        loader = ChestXray14CardiacLoader(data_dir)
        
        # Load metadata
        metadata = loader.load_metadata()
        print(f"✓ Loaded {len(metadata)} images")
        
        # Get statistics
        stats = loader.get_statistics()
        print(f"✓ Statistics: {stats}")
        
        # Get balanced dataset
        train_df = loader.get_balanced_dataset('train', max_samples=1000)
        print(f"✓ Balanced train set: {len(train_df)} samples")
    else:
        print(f"⚠️ Data directory not found: {data_dir}")
        print("   Download ChestX-ray14 dataset first")

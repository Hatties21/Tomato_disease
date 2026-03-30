"""
Lung Data Transformation Component
Implements image preprocessing and multi-label encoding for ChestX-ray14
"""
import os
import sys
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from dataclasses import dataclass
from sklearn.preprocessing import MultiLabelBinarizer

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger
from exceptions import MLServiceException
from config import DATA_DIR, ARTIFACTS_DIR, LUNG_IMG_SIZE


@dataclass
class LungDataTransformationConfig:
    """Configuration for lung data transformation"""
    preprocessor_path: str = str(ARTIFACTS_DIR / "lung_preprocessor.pkl")
    img_size: tuple = LUNG_IMG_SIZE  # (160, 160) from config


class LungDataTransformation:
    """
    Lung data transformation component
    Handles image preprocessing and multi-label encoding
    """
    
    # 14 disease labels from ChestX-ray14 dataset
    DISEASE_LABELS = [
        'Atelectasis',
        'Cardiomegaly', 
        'Consolidation',
        'Edema',
        'Effusion',
        'Emphysema',
        'Fibrosis',
        'Hernia',
        'Infiltration',
        'Mass',
        'Nodule',
        'Pleural_Thickening',
        'Pneumonia',
        'Pneumothorax'
    ]
    
    def __init__(self):
        self.config = LungDataTransformationConfig()
        self.mlb = MultiLabelBinarizer(classes=self.DISEASE_LABELS)
    
    def parse_finding_labels(self, finding_labels_str):
        """
        Parse finding labels string into list of diseases
        
        Args:
            finding_labels_str: String like "Cardiomegaly|Emphysema" or "No Finding"
            
        Returns:
            list: List of disease labels
        """
        if pd.isna(finding_labels_str) or finding_labels_str == "No Finding":
            return []
        
        # Split by pipe and clean
        labels = [label.strip() for label in finding_labels_str.split('|')]
        
        # Filter to only known diseases
        valid_labels = [label for label in labels if label in self.DISEASE_LABELS]
        
        return valid_labels
    
    def create_multi_label_encoder(self, train_data_path):
        """
        Create and fit multi-label encoder on training data
        
        Args:
            train_data_path: Path to training data CSV
            
        Returns:
            MultiLabelBinarizer: Fitted encoder
        """
        logger.info("Creating multi-label encoder...")
        
        # Load training data
        train_df = pd.read_csv(train_data_path)
        
        # Parse all finding labels
        all_labels = train_df['Finding Labels'].apply(self.parse_finding_labels)
        
        # Fit encoder
        self.mlb.fit(all_labels)
        
        logger.info(f"Encoder fitted with {len(self.mlb.classes_)} classes:")
        logger.info(f"Classes: {list(self.mlb.classes_)}")
        
        return self.mlb
    
    def get_image_preprocessing_params(self):
        """
        Get image preprocessing parameters
        
        Returns:
            dict: Preprocessing parameters
        """
        params = {
            'target_size': self.config.img_size,
            'color_mode': 'grayscale',
            'rescale': 1./255,  # Normalize to [0, 1]
            'augmentation': {
                'rotation_range': 10,
                'width_shift_range': 0.1,
                'height_shift_range': 0.1,
                'zoom_range': 0.1,
                'horizontal_flip': True,
                'fill_mode': 'nearest'
            }
        }
        return params
    
    def initiate_data_transformation(self, train_data_path, val_data_path, test_data_path):
        """
        Create and save data transformation artifacts
        
        Args:
            train_data_path: Path to training data
            val_data_path: Path to validation data
            test_data_path: Path to test data
            
        Returns:
            str: Path to saved preprocessor
        """
        logger.info("=" * 80)
        logger.info("Lung data transformation started")
        logger.info("=" * 80)
        
        try:
            # Create multi-label encoder
            self.create_multi_label_encoder(train_data_path)
            
            # Get preprocessing parameters
            preprocessing_params = self.get_image_preprocessing_params()
            logger.info("\nImage preprocessing parameters:")
            logger.info(f"Target size: {preprocessing_params['target_size']}")
            logger.info(f"Color mode: {preprocessing_params['color_mode']}")
            logger.info(f"Rescale: {preprocessing_params['rescale']}")
            logger.info(f"Augmentation: {preprocessing_params['augmentation']}")
            
            # Create preprocessor object
            preprocessor = {
                'mlb': self.mlb,
                'preprocessing_params': preprocessing_params,
                'disease_labels': self.DISEASE_LABELS
            }
            
            # Save preprocessor
            os.makedirs(os.path.dirname(self.config.preprocessor_path), exist_ok=True)
            with open(self.config.preprocessor_path, 'wb') as f:
                pickle.dump(preprocessor, f)
            
            logger.info(f"\nSaved preprocessor to: {self.config.preprocessor_path}")
            
            # Display statistics
            logger.info("\nData transformation statistics:")
            
            for split_name, split_path in [
                ('Train', train_data_path),
                ('Val', val_data_path),
                ('Test', test_data_path)
            ]:
                df = pd.read_csv(split_path)
                labels_list = df['Finding Labels'].apply(self.parse_finding_labels)
                
                # Count samples per disease
                disease_counts = {}
                for labels in labels_list:
                    for label in labels:
                        disease_counts[label] = disease_counts.get(label, 0) + 1
                
                # Count no finding
                no_finding_count = sum(1 for labels in labels_list if len(labels) == 0)
                
                logger.info(f"\n{split_name} set ({len(df)} images):")
                logger.info(f"  No Finding: {no_finding_count}")
                for disease in sorted(disease_counts.keys()):
                    logger.info(f"  {disease}: {disease_counts[disease]}")
            
            logger.info("\n" + "=" * 80)
            logger.info("Lung data transformation completed successfully")
            logger.info("=" * 80)
            
            return self.config.preprocessor_path
        
        except Exception as e:
            logger.error("Exception occurred in lung data transformation")
            raise MLServiceException(e, sys)


if __name__ == "__main__":
    """Test the data transformation component"""
    try:
        # Paths to data splits
        train_path = ARTIFACTS_DIR / "lung_train_data.csv"
        val_path = ARTIFACTS_DIR / "lung_val_data.csv"
        test_path = ARTIFACTS_DIR / "lung_test_data.csv"
        
        # Check if data exists
        if not train_path.exists():
            print("❌ Error: Training data not found. Run lung_data_ingestion.py first.")
            sys.exit(1)
        
        # Create transformation component
        transformation = LungDataTransformation()
        preprocessor_path = transformation.initiate_data_transformation(
            str(train_path),
            str(val_path),
            str(test_path)
        )
        
        print("\n" + "=" * 80)
        print("DATA TRANSFORMATION TEST RESULTS")
        print("=" * 80)
        print(f"✅ Preprocessor saved to: {preprocessor_path}")
        
        # Load and verify preprocessor
        with open(preprocessor_path, 'rb') as f:
            loaded_preprocessor = pickle.load(f)
        
        print(f"✅ Preprocessor loaded successfully")
        print(f"✅ Number of disease classes: {len(loaded_preprocessor['disease_labels'])}")
        print(f"✅ Disease labels: {loaded_preprocessor['disease_labels']}")
        print("=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

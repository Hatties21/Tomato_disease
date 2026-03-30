"""
Lung Data Ingestion Component
Loads ChestX-ray14 dataset and splits into train/val/test sets
"""
import os
import sys
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger
from exceptions import MLServiceException
from config import DATA_DIR, ARTIFACTS_DIR


@dataclass
class LungDataIngestionConfig:
    """Configuration for lung data ingestion"""
    raw_data_path: str = str(ARTIFACTS_DIR / "lung_raw_data.csv")
    train_data_path: str = str(ARTIFACTS_DIR / "lung_train_data.csv")
    val_data_path: str = str(ARTIFACTS_DIR / "lung_val_data.csv")
    test_data_path: str = str(ARTIFACTS_DIR / "lung_test_data.csv")


class LungDataIngestion:
    """
    Lung data ingestion component
    Loads ChestX-ray14 dataset and creates train/val/test splits
    """
    
    def __init__(self):
        self.config = LungDataIngestionConfig()
    
    def initiate_data_ingestion(self):
        """
        Load ChestX-ray14 dataset and split into train/val/test
        
        Returns:
            tuple: (train_path, val_path, test_path)
        """
        logger.info("=" * 80)
        logger.info("Lung data ingestion started")
        logger.info("=" * 80)
        
        try:
            # Load dataset metadata
            data_path = DATA_DIR / "Data_Entry_2017.csv"
            logger.info(f"Loading data from: {data_path}")
            
            if not data_path.exists():
                raise FileNotFoundError(f"Dataset not found at {data_path}")
            
            df = pd.read_csv(data_path)
            logger.info(f"Loaded {len(df)} images from ChestX-ray14")
            logger.info(f"Columns: {df.columns.tolist()}")
            
            # Display dataset statistics
            logger.info("\nDataset Statistics:")
            logger.info(f"Total images: {len(df)}")
            logger.info(f"Unique patients: {df['Patient ID'].nunique()}")
            logger.info(f"Age range: {df['Patient Age'].min()}-{df['Patient Age'].max()}")
            logger.info(f"Gender distribution:\n{df['Patient Gender'].value_counts()}")
            
            # Display finding labels distribution
            logger.info("\nTop 10 Finding Labels:")
            logger.info(df['Finding Labels'].value_counts().head(10))
            
            # Create artifacts directory if not exists
            os.makedirs(os.path.dirname(self.config.raw_data_path), exist_ok=True)
            
            # Save raw data
            df.to_csv(self.config.raw_data_path, index=False)
            logger.info(f"Saved raw data to: {self.config.raw_data_path}")
            
            # Split data: 70% train, 15% val, 15% test
            # Note: Cannot use stratify due to rare labels with only 1 sample
            # Instead, we'll use random split with fixed seed for reproducibility
            logger.info("\nSplitting data (70% train, 15% val, 15% test)...")
            logger.info("Note: Using random split (not stratified) due to rare labels")
            
            # First split: 70% train, 30% temp
            train_df, temp_df = train_test_split(
                df, 
                test_size=0.3, 
                random_state=42
            )
            
            # Second split: 15% val, 15% test (50% of temp)
            val_df, test_df = train_test_split(
                temp_df, 
                test_size=0.5, 
                random_state=42
            )
            
            logger.info(f"Train set: {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%)")
            logger.info(f"Val set: {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%)")
            logger.info(f"Test set: {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%)")
            
            # Save splits
            train_df.to_csv(self.config.train_data_path, index=False)
            val_df.to_csv(self.config.val_data_path, index=False)
            test_df.to_csv(self.config.test_data_path, index=False)
            
            logger.info(f"\nSaved train data to: {self.config.train_data_path}")
            logger.info(f"Saved val data to: {self.config.val_data_path}")
            logger.info(f"Saved test data to: {self.config.test_data_path}")
            
            logger.info("=" * 80)
            logger.info("Lung data ingestion completed successfully")
            logger.info("=" * 80)
            
            return (
                self.config.train_data_path,
                self.config.val_data_path,
                self.config.test_data_path
            )
        
        except Exception as e:
            logger.error("Exception occurred in lung data ingestion")
            raise MLServiceException(e, sys)


if __name__ == "__main__":
    """Test the data ingestion component"""
    try:
        ingestion = LungDataIngestion()
        train_path, val_path, test_path = ingestion.initiate_data_ingestion()
        
        print("\n" + "=" * 80)
        print("DATA INGESTION TEST RESULTS")
        print("=" * 80)
        print(f"✅ Train data: {train_path}")
        print(f"✅ Val data: {val_path}")
        print(f"✅ Test data: {test_path}")
        print("=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

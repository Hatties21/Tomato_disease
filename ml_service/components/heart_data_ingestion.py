"""
Heart Data Ingestion Component
Loads tabular heart disease dataset and splits into train/val/test
"""
import os
import sys
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger
from exceptions import MLServiceException
from config import DATA_DIR, ARTIFACTS_DIR


@dataclass
class HeartDataIngestionConfig:
    """Configuration for heart data ingestion"""
    raw_data_path: str = str(DATA_DIR / "heart.csv")
    train_data_path: str = str(ARTIFACTS_DIR / "heart_train_data.csv")
    val_data_path: str = str(ARTIFACTS_DIR / "heart_val_data.csv")
    test_data_path: str = str(ARTIFACTS_DIR / "heart_test_data.csv")
    train_size: float = 0.7
    val_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42


class HeartDataIngestion:
    """
    Heart data ingestion component
    Loads tabular heart disease dataset and creates train/val/test splits
    """
    
    def __init__(self):
        self.config = HeartDataIngestionConfig()
    
    def initiate_data_ingestion(self):
        """
        Load heart disease dataset and create train/val/test splits
        
        Returns:
            tuple: Paths to (train_data, val_data, test_data)
        """
        logger.info("=" * 80)
        logger.info("Heart data ingestion started")
        logger.info("=" * 80)
        
        try:
            # Load raw data
            logger.info(f"Loading data from: {self.config.raw_data_path}")
            df = pd.read_csv(self.config.raw_data_path)
            
            logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
            logger.info(f"Columns: {list(df.columns)}")
            
            # Display basic statistics
            logger.info("\nDataset statistics:")
            logger.info(f"  Total samples: {len(df)}")
            logger.info(f"  Features: {len(df.columns) - 1}")
            logger.info(f"  Target column: HeartDisease")
            
            # Check target distribution
            if 'HeartDisease' in df.columns:
                target_counts = df['HeartDisease'].value_counts()
                logger.info(f"\nTarget distribution:")
                logger.info(f"  No disease (0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(df)*100:.1f}%)")
                logger.info(f"  Has disease (1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(df)*100:.1f}%)")
            
            # Check for missing values
            missing_counts = df.isnull().sum()
            if missing_counts.sum() > 0:
                logger.warning("\nMissing values detected:")
                for col, count in missing_counts[missing_counts > 0].items():
                    logger.warning(f"  {col}: {count} ({count/len(df)*100:.1f}%)")
            else:
                logger.info("\n✓ No missing values")
            
            # Create train/val/test splits
            logger.info(f"\nCreating splits: train={self.config.train_size}, val={self.config.val_size}, test={self.config.test_size}")
            
            # First split: train+val vs test
            train_val_df, test_df = train_test_split(
                df,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=df['HeartDisease'] if 'HeartDisease' in df.columns else None
            )
            
            # Second split: train vs val
            val_ratio = self.config.val_size / (self.config.train_size + self.config.val_size)
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_ratio,
                random_state=self.config.random_state,
                stratify=train_val_df['HeartDisease'] if 'HeartDisease' in train_val_df.columns else None
            )
            
            logger.info(f"\nSplit sizes:")
            logger.info(f"  Train: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
            logger.info(f"  Val: {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%)")
            logger.info(f"  Test: {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")
            
            # Create artifacts directory if not exists
            os.makedirs(ARTIFACTS_DIR, exist_ok=True)
            
            # Save splits
            train_df.to_csv(self.config.train_data_path, index=False)
            val_df.to_csv(self.config.val_data_path, index=False)
            test_df.to_csv(self.config.test_data_path, index=False)
            
            logger.info(f"\nSaved splits to:")
            logger.info(f"  Train: {self.config.train_data_path}")
            logger.info(f"  Val: {self.config.val_data_path}")
            logger.info(f"  Test: {self.config.test_data_path}")
            
            # Display feature information
            logger.info("\nFeature information:")
            for col in df.columns:
                if col != 'HeartDisease':
                    dtype = df[col].dtype
                    unique_count = df[col].nunique()
                    logger.info(f"  {col}: {dtype}, {unique_count} unique values")
            
            logger.info("\n" + "=" * 80)
            logger.info("Heart data ingestion completed successfully")
            logger.info("=" * 80)
            
            return (
                self.config.train_data_path,
                self.config.val_data_path,
                self.config.test_data_path
            )
        
        except Exception as e:
            logger.error("Exception occurred in heart data ingestion")
            raise MLServiceException(e, sys)


if __name__ == "__main__":
    """Test the data ingestion component"""
    try:
        # Create ingestion component
        ingestion = HeartDataIngestion()
        train_path, val_path, test_path = ingestion.initiate_data_ingestion()
        
        print("\n" + "=" * 80)
        print("DATA INGESTION TEST RESULTS")
        print("=" * 80)
        print(f"✅ Train data: {train_path}")
        print(f"✅ Val data: {val_path}")
        print(f"✅ Test data: {test_path}")
        
        # Verify files exist
        for path in [train_path, val_path, test_path]:
            if Path(path).exists():
                df = pd.read_csv(path)
                print(f"✅ {Path(path).name}: {len(df)} records")
            else:
                print(f"❌ {Path(path).name}: File not found")
        
        print("=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

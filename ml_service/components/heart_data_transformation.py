"""
Heart Data Transformation Component
Preprocesses tabular heart disease data: encoding, scaling, feature engineering
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger
from exceptions import MLServiceException
from config import ARTIFACTS_DIR


@dataclass
class HeartDataTransformationConfig:
    """Configuration for heart data transformation"""
    preprocessor_path: str = str(ARTIFACTS_DIR / "heart_preprocessor.pkl")
    label_encoders_path: str = str(ARTIFACTS_DIR / "heart_label_encoders.pkl")
    feature_names_path: str = str(ARTIFACTS_DIR / "heart_feature_names.pkl")


class HeartDataTransformation:
    """
    Heart data transformation component
    Handles encoding of categorical features and scaling of numerical features
    """
    
    def __init__(self):
        self.config = HeartDataTransformationConfig()
        self.label_encoders = {}
        self.scaler = None
        self.feature_names = None
        
        # Define feature types based on heart.csv dataset
        self.categorical_features = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
        self.numerical_features = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']
        self.target_column = 'HeartDisease'
    
    def initiate_data_transformation(self, train_path: str, val_path: str, test_path: str):
        """
        Transform train, validation, and test datasets
        
        Args:
            train_path: Path to training data CSV
            val_path: Path to validation data CSV
            test_path: Path to test data CSV
            
        Returns:
            tuple: (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        logger.info("=" * 80)
        logger.info("Heart data transformation started")
        logger.info("=" * 80)
        
        try:
            # Load datasets
            logger.info(f"Loading training data from: {train_path}")
            train_df = pd.read_csv(train_path)
            
            logger.info(f"Loading validation data from: {val_path}")
            val_df = pd.read_csv(val_path)
            
            logger.info(f"Loading test data from: {test_path}")
            test_df = pd.read_csv(test_path)
            
            logger.info(f"Loaded datasets: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
            
            # Display data info
            logger.info("\nDataset columns:")
            logger.info(f"  Categorical: {self.categorical_features}")
            logger.info(f"  Numerical: {self.numerical_features}")
            logger.info(f"  Target: {self.target_column}")
            
            # Check for missing values
            self._check_missing_values(train_df, "Training")
            self._check_missing_values(val_df, "Validation")
            self._check_missing_values(test_df, "Test")
            
            # Handle Cholesterol = 0 (missing values encoded as 0)
            train_df = self._handle_cholesterol_zeros(train_df)
            val_df = self._handle_cholesterol_zeros(val_df)
            test_df = self._handle_cholesterol_zeros(test_df)
            
            # Encode categorical features
            logger.info("\nEncoding categorical features...")
            train_df = self._encode_categorical_features(train_df, fit=True)
            val_df = self._encode_categorical_features(val_df, fit=False)
            test_df = self._encode_categorical_features(test_df, fit=False)
            
            # Separate features and target
            X_train = train_df.drop(columns=[self.target_column])
            y_train = train_df[self.target_column].values
            
            X_val = val_df.drop(columns=[self.target_column])
            y_val = val_df[self.target_column].values
            
            X_test = test_df.drop(columns=[self.target_column])
            y_test = test_df[self.target_column].values
            
            # Store feature names
            self.feature_names = list(X_train.columns)
            logger.info(f"\nFinal features ({len(self.feature_names)}): {self.feature_names}")
            
            # Scale numerical features
            logger.info("\nScaling numerical features...")
            X_train_scaled = self._scale_features(X_train, fit=True)
            X_val_scaled = self._scale_features(X_val, fit=False)
            X_test_scaled = self._scale_features(X_test, fit=False)
            
            # Display statistics
            logger.info("\nTransformed data statistics:")
            logger.info(f"  Train: X={X_train_scaled.shape}, y={y_train.shape}")
            logger.info(f"  Val: X={X_val_scaled.shape}, y={y_val.shape}")
            logger.info(f"  Test: X={X_test_scaled.shape}, y={y_test.shape}")
            
            logger.info(f"\nTarget distribution:")
            logger.info(f"  Train: {np.bincount(y_train)} (0={np.sum(y_train==0)}, 1={np.sum(y_train==1)})")
            logger.info(f"  Val: {np.bincount(y_val)} (0={np.sum(y_val==0)}, 1={np.sum(y_val==1)})")
            logger.info(f"  Test: {np.bincount(y_test)} (0={np.sum(y_test==0)}, 1={np.sum(y_test==1)})")
            
            # Save preprocessor
            self._save_preprocessor()
            
            logger.info("\n" + "=" * 80)
            logger.info("Heart data transformation completed successfully")
            logger.info("=" * 80)
            
            return (
                X_train_scaled, y_train,
                X_val_scaled, y_val,
                X_test_scaled, y_test
            )
        
        except Exception as e:
            logger.error("Exception occurred in heart data transformation")
            raise MLServiceException(e, sys)
    
    def _check_missing_values(self, df: pd.DataFrame, dataset_name: str):
        """Check and report missing values"""
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.warning(f"\n{dataset_name} dataset - Missing values detected:")
            for col, count in missing_counts[missing_counts > 0].items():
                logger.warning(f"  {col}: {count} ({count/len(df)*100:.1f}%)")
        else:
            logger.info(f"✓ {dataset_name} dataset - No missing values")
    
    def _handle_cholesterol_zeros(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle Cholesterol = 0 (missing values encoded as 0)
        Replace with median of non-zero values
        """
        if 'Cholesterol' in df.columns:
            zero_count = (df['Cholesterol'] == 0).sum()
            if zero_count > 0:
                logger.info(f"  Found {zero_count} zero Cholesterol values, replacing with median...")
                non_zero_median = df[df['Cholesterol'] > 0]['Cholesterol'].median()
                df['Cholesterol'] = df['Cholesterol'].replace(0, non_zero_median)
                logger.info(f"  Replaced with median: {non_zero_median:.1f}")
        
        return df
    
    def _encode_categorical_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Encode categorical features using LabelEncoder
        
        Args:
            df: DataFrame to encode
            fit: If True, fit encoders on this data. If False, use existing encoders.
            
        Returns:
            DataFrame with encoded categorical features
        """
        df = df.copy()
        
        for col in self.categorical_features:
            if col not in df.columns:
                logger.warning(f"  Column {col} not found in dataframe, skipping...")
                continue
            
            if fit:
                # Fit new encoder
                encoder = LabelEncoder()
                df[col] = encoder.fit_transform(df[col].astype(str))
                self.label_encoders[col] = encoder
                logger.info(f"  Encoded {col}: {len(encoder.classes_)} classes - {list(encoder.classes_)}")
            else:
                # Use existing encoder
                if col in self.label_encoders:
                    encoder = self.label_encoders[col]
                    # Handle unseen categories
                    df[col] = df[col].astype(str).apply(
                        lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
                    )
                else:
                    logger.warning(f"  No encoder found for {col}, skipping...")
        
        return df
    
    def _scale_features(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """
        Scale features using StandardScaler
        
        Args:
            X: Features DataFrame
            fit: If True, fit scaler on this data. If False, use existing scaler.
            
        Returns:
            Scaled features as numpy array
        """
        if fit:
            # Fit new scaler
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            logger.info(f"  Fitted StandardScaler on {X.shape[1]} features")
            logger.info(f"  Mean: {self.scaler.mean_[:3]}... (first 3)")
            logger.info(f"  Std: {self.scaler.scale_[:3]}... (first 3)")
        else:
            # Use existing scaler
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def _save_preprocessor(self):
        """Save preprocessor components to disk"""
        try:
            # Create artifacts directory
            os.makedirs(ARTIFACTS_DIR, exist_ok=True)
            
            # Save label encoders
            with open(self.config.label_encoders_path, 'wb') as f:
                pickle.dump(self.label_encoders, f)
            logger.info(f"\nSaved label encoders to: {self.config.label_encoders_path}")
            
            # Save scaler
            with open(self.config.preprocessor_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            logger.info(f"Saved scaler to: {self.config.preprocessor_path}")
            
            # Save feature names
            with open(self.config.feature_names_path, 'wb') as f:
                pickle.dump(self.feature_names, f)
            logger.info(f"Saved feature names to: {self.config.feature_names_path}")
        
        except Exception as e:
            logger.error(f"Failed to save preprocessor: {str(e)}")
            raise MLServiceException(e, sys)
    
    def load_preprocessor(self):
        """Load preprocessor components from disk"""
        try:
            # Load label encoders
            with open(self.config.label_encoders_path, 'rb') as f:
                self.label_encoders = pickle.load(f)
            logger.info(f"Loaded label encoders from: {self.config.label_encoders_path}")
            
            # Load scaler
            with open(self.config.preprocessor_path, 'rb') as f:
                self.scaler = pickle.load(f)
            logger.info(f"Loaded scaler from: {self.config.preprocessor_path}")
            
            # Load feature names
            with open(self.config.feature_names_path, 'rb') as f:
                self.feature_names = pickle.load(f)
            logger.info(f"Loaded feature names from: {self.config.feature_names_path}")
            
            return self
        
        except Exception as e:
            logger.error(f"Failed to load preprocessor: {str(e)}")
            raise MLServiceException(e, sys)
    
    def transform_single_input(self, input_dict: dict) -> np.ndarray:
        """
        Transform a single input dictionary for prediction
        
        Args:
            input_dict: Dictionary with feature names as keys
            
        Returns:
            Scaled feature array ready for prediction
        """
        try:
            # Create DataFrame from input
            df = pd.DataFrame([input_dict])
            
            # Handle cholesterol zeros
            df = self._handle_cholesterol_zeros(df)
            
            # Encode categorical features
            df = self._encode_categorical_features(df, fit=False)
            
            # Ensure correct feature order
            df = df[self.feature_names]
            
            # Scale features
            X_scaled = self.scaler.transform(df)
            
            return X_scaled
        
        except Exception as e:
            logger.error(f"Failed to transform input: {str(e)}")
            raise MLServiceException(e, sys)


if __name__ == "__main__":
    """Test the data transformation component"""
    try:
        from heart_data_ingestion import HeartDataIngestion
        
        print("\n" + "=" * 80)
        print("HEART DATA TRANSFORMATION - TEST")
        print("=" * 80)
        
        # Step 1: Run data ingestion
        print("\nStep 1: Running data ingestion...")
        ingestion = HeartDataIngestion()
        train_path, val_path, test_path = ingestion.initiate_data_ingestion()
        print("✅ Data ingestion completed")
        
        # Step 2: Run data transformation
        print("\nStep 2: Running data transformation...")
        transformation = HeartDataTransformation()
        X_train, y_train, X_val, y_val, X_test, y_test = transformation.initiate_data_transformation(
            train_path, val_path, test_path
        )
        print("✅ Data transformation completed")
        
        # Step 3: Verify results
        print("\n" + "=" * 80)
        print("TRANSFORMATION TEST RESULTS")
        print("=" * 80)
        print(f"✅ Train: X={X_train.shape}, y={y_train.shape}")
        print(f"✅ Val: X={X_val.shape}, y={y_val.shape}")
        print(f"✅ Test: X={X_test.shape}, y={y_test.shape}")
        
        print(f"\nFeature statistics (train):")
        print(f"  Mean: {X_train.mean(axis=0)[:3]}... (first 3)")
        print(f"  Std: {X_train.std(axis=0)[:3]}... (first 3)")
        
        print(f"\nTarget distribution (train):")
        print(f"  Class 0: {np.sum(y_train==0)} ({np.sum(y_train==0)/len(y_train)*100:.1f}%)")
        print(f"  Class 1: {np.sum(y_train==1)} ({np.sum(y_train==1)/len(y_train)*100:.1f}%)")
        
        # Step 4: Test single input transformation
        print("\n" + "=" * 80)
        print("SINGLE INPUT TRANSFORMATION TEST")
        print("=" * 80)
        
        test_input = {
            'Age': 65,
            'Sex': 'M',
            'ChestPainType': 'ATA',
            'RestingBP': 140,
            'Cholesterol': 240,
            'FastingBS': 1,
            'RestingECG': 'Normal',
            'MaxHR': 150,
            'ExerciseAngina': 'Y',
            'Oldpeak': 2.0,
            'ST_Slope': 'Flat'
        }
        
        print(f"Input: {test_input}")
        X_single = transformation.transform_single_input(test_input)
        print(f"✅ Transformed shape: {X_single.shape}")
        print(f"✅ Transformed values: {X_single[0][:5]}... (first 5)")
        
        print("\n" + "=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

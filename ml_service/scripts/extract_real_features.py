#!/usr/bin/env python3
"""
Real Feature Extraction Script for Late Fusion Phase 2

Extracts features from trained Phase 1 branch models using real datasets:
- X-ray: NIH ChestX-ray14 (Cardiomegaly cases)
- Tabular: UCI Heart Disease
- ECG: PTB-XL

Saves to HDF5 format for Late Fusion MLP training.
"""

import sys
import os
import numpy as np
import h5py
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
import pickle

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class RealFeatureExtractor:
    """Extract features from real datasets using trained Phase 1 models"""
    
    def __init__(self):
        """Initialize with trained models"""
        print("🔧 Initializing Real Feature Extractor...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {self.device}")
        
        # Load models
        self._load_models()
        
        # Image transforms for X-ray
        self.xray_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _load_models(self):
        """Load trained Phase 1 branch models"""
        print("📦 Loading Phase 1 models...")
        
        # Load X-ray model (ResNet50)
        try:
            from torchvision.models import resnet50
            self.xray_model = resnet50(pretrained=False)
            self.xray_model.fc = nn.Linear(2048, 1)  # Binary classification
            
            xray_path = Path("models/xray_branch/xray_branch/xray_branch_model.pth")
            if xray_path.exists():
                self.xray_model.load_state_dict(torch.load(xray_path, map_location=self.device))
                self.xray_model = self.xray_model.to(self.device)
                self.xray_model.eval()
                print("   ✅ X-ray model loaded")
            else:
                print(f"   ⚠️  X-ray model not found at {xray_path}")
                self.xray_model = None
        except Exception as e:
            print(f"   ❌ Failed to load X-ray model: {e}")
            self.xray_model = None
        
        # Load Tabular model (XGBoost)
        try:
            import xgboost as xgb
            tabular_path = Path("models/tabular_branch/tabular_branch/tabular_branch_model.pkl")
            if tabular_path.exists():
                with open(tabular_path, 'rb') as f:
                    self.tabular_model = pickle.load(f)
                print("   ✅ Tabular model loaded")
            else:
                print(f"   ⚠️  Tabular model not found at {tabular_path}")
                self.tabular_model = None
        except Exception as e:
            print(f"   ❌ Failed to load Tabular model: {e}")
            self.tabular_model = None
        
        # Load ECG model (1D CNN + LSTM)
        try:
            # TODO: Load actual ECG model architecture
            # For now, we'll use placeholder
            print("   ⚠️  ECG model loading not implemented yet")
            self.ecg_model = None
        except Exception as e:
            print(f"   ❌ Failed to load ECG model: {e}")
            self.ecg_model = None
    
    def extract_xray_features(self, image_path: str) -> np.ndarray:
        """
        Extract 256-dim features from X-ray ResNet50 (avgpool layer)
        
        Args:
            image_path: Path to X-ray image
            
        Returns:
            features: (256,) numpy array
        """
        if self.xray_model is None:
            return np.zeros(256, dtype=np.float32)
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.xray_transform(image).unsqueeze(0).to(self.device)
            
            # Extract features from avgpool layer (before fc)
            with torch.no_grad():
                # Forward pass up to avgpool
                x = self.xray_model.conv1(image_tensor)
                x = self.xray_model.bn1(x)
                x = self.xray_model.relu(x)
                x = self.xray_model.maxpool(x)
                
                x = self.xray_model.layer1(x)
                x = self.xray_model.layer2(x)
                x = self.xray_model.layer3(x)
                x = self.xray_model.layer4(x)
                
                x = self.xray_model.avgpool(x)
                features_2048 = torch.flatten(x, 1)  # (1, 2048)
                
                # Reduce to 256 dims using linear projection
                # For now, take first 256 dims
                features = features_2048[0, :256].cpu().numpy()
            
            return features.astype(np.float32)
        
        except Exception as e:
            print(f"   ⚠️  Failed to extract X-ray features: {e}")
            return np.zeros(256, dtype=np.float32)
    
    def extract_tabular_features(self, clinical_data: pd.Series) -> np.ndarray:
        """
        Extract 256-dim features from Tabular XGBoost (leaf indices)
        
        Args:
            clinical_data: Pandas Series with clinical features
            
        Returns:
            features: (256,) numpy array
        """
        if self.tabular_model is None:
            return np.zeros(256, dtype=np.float32)
        
        try:
            # Prepare input
            X = clinical_data.values.reshape(1, -1)
            
            # Get leaf indices from all trees
            leaf_indices = self.tabular_model.apply(X)[0]  # (num_trees,)
            
            # Pad or truncate to 256 dims
            if len(leaf_indices) >= 256:
                features = leaf_indices[:256].astype(np.float32)
            else:
                features = np.zeros(256, dtype=np.float32)
                features[:len(leaf_indices)] = leaf_indices
            
            return features
        
        except Exception as e:
            print(f"   ⚠️  Failed to extract Tabular features: {e}")
            return np.zeros(256, dtype=np.float32)
    
    def extract_ecg_features(self, ecg_signal: np.ndarray) -> np.ndarray:
        """
        Extract 256-dim features from ECG model
        
        Args:
            ecg_signal: (12, 5000) numpy array
            
        Returns:
            features: (256,) numpy array
        """
        # TODO: Implement ECG feature extraction
        return np.zeros(256, dtype=np.float32)
    
    def load_xray_dataset(self, data_dir: Path, metadata_csv: Path, max_samples: int = 5000):
        """
        Load NIH ChestX-ray14 dataset (Cardiomegaly cases)
        
        Args:
            data_dir: Directory with X-ray images
            metadata_csv: Path to Data_Entry_2017.csv
            max_samples: Maximum number of samples to load
            
        Returns:
            List of (image_path, label) tuples
        """
        print(f"📂 Loading X-ray dataset from {metadata_csv}...")
        
        df = pd.read_csv(metadata_csv)
        
        # Filter for Cardiomegaly cases (positive) and No Finding (negative)
        cardio_df = df[df['Finding Labels'].str.contains('Cardiomegaly', na=False)]
        normal_df = df[df['Finding Labels'] == 'No Finding']
        
        # Balance dataset
        n_samples = min(len(cardio_df), len(normal_df), max_samples // 2)
        cardio_df = cardio_df.sample(n=n_samples, random_state=42)
        normal_df = normal_df.sample(n=n_samples, random_state=42)
        
        # Combine
        combined_df = pd.concat([cardio_df, normal_df])
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Create dataset
        dataset = []
        for idx, row in combined_df.iterrows():
            image_name = row['Image Index']
            image_path = data_dir / image_name
            
            if image_path.exists():
                # Label: 1 if Cardiomegaly, 0 otherwise
                label = 1 if 'Cardiomegaly' in row['Finding Labels'] else 0
                dataset.append((str(image_path), label))
        
        print(f"   ✅ Loaded {len(dataset)} X-ray images")
        return dataset
    
    def load_tabular_dataset(self, csv_path: Path):
        """
        Load UCI Heart Disease dataset
        
        Args:
            csv_path: Path to heart.csv
            
        Returns:
            DataFrame with clinical data and labels
        """
        print(f"📂 Loading Tabular dataset from {csv_path}...")
        
        df = pd.read_csv(csv_path)
        
        # Assuming last column is target
        print(f"   ✅ Loaded {len(df)} clinical records")
        return df
    
    def create_multimodal_dataset(
        self,
        xray_dataset: list,
        tabular_df: pd.DataFrame,
        output_dir: Path,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ):
        """
        Create multimodal dataset by combining X-ray and Tabular data
        
        Args:
            xray_dataset: List of (image_path, label) tuples
            tabular_df: DataFrame with clinical data
            output_dir: Directory to save HDF5 files
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
        """
        print("\n🔄 Creating multimodal dataset...")
        
        # Determine number of samples (limited by smaller dataset)
        n_xray = len(xray_dataset)
        n_tabular = len(tabular_df)
        n_samples = min(n_xray, n_tabular)
        
        print(f"   Using {n_samples} samples (min of X-ray: {n_xray}, Tabular: {n_tabular})")
        
        # Sample datasets
        xray_sample = xray_dataset[:n_samples]
        tabular_sample = tabular_df.sample(n=n_samples, random_state=42).reset_index(drop=True)
        
        # Split into train/val/test
        indices = np.arange(n_samples)
        train_idx, temp_idx = train_test_split(indices, test_size=(val_ratio + test_ratio), random_state=42)
        val_idx, test_idx = train_test_split(temp_idx, test_size=test_ratio/(val_ratio + test_ratio), random_state=42)
        
        splits = {
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        }
        
        print(f"   Split sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
        
        # Extract features for each split
        for split_name, split_idx in splits.items():
            self._extract_split_features(
                split_name=split_name,
                split_idx=split_idx,
                xray_sample=xray_sample,
                tabular_sample=tabular_sample,
                output_dir=output_dir
            )
    
    def _extract_split_features(
        self,
        split_name: str,
        split_idx: np.ndarray,
        xray_sample: list,
        tabular_sample: pd.DataFrame,
        output_dir: Path
    ):
        """Extract features for a specific split"""
        print(f"\n📊 Extracting features for {split_name} split ({len(split_idx)} samples)...")
        
        xray_features = []
        tabular_features = []
        ecg_features = []
        modality_masks = []
        labels = []
        patient_ids = []
        
        for i in tqdm(split_idx, desc=f"Processing {split_name}"):
            # X-ray features
            xray_path, xray_label = xray_sample[i]
            xray_feat = self.extract_xray_features(xray_path)
            
            # Tabular features
            tabular_row = tabular_sample.iloc[i]
            # Exclude target column (assuming last column)
            tabular_data = tabular_row.iloc[:-1]
            tabular_feat = self.extract_tabular_features(tabular_data)
            tabular_label = tabular_row.iloc[-1]
            
            # ECG features (placeholder for now)
            ecg_feat = self.extract_ecg_features(None)
            
            # Modality mask (all available for now)
            mask = np.array([1.0, 1.0, 0.0], dtype=np.float32)  # X-ray, Tabular, no ECG
            
            # Combined label (use tabular label as primary)
            # Map to 4 classes: 0=Low, 1=Medium, 2=High, 3=Critical
            # For binary heart disease: 0->Low, 1->High
            if tabular_label == 0:
                label = 0  # Low risk
            else:
                label = 2  # High risk
            
            xray_features.append(xray_feat)
            tabular_features.append(tabular_feat)
            ecg_features.append(ecg_feat)
            modality_masks.append(mask)
            labels.append(label)
            patient_ids.append(f"patient_{i:05d}")
        
        # Convert to numpy arrays
        xray_features = np.array(xray_features)
        tabular_features = np.array(tabular_features)
        ecg_features = np.array(ecg_features)
        modality_masks = np.array(modality_masks)
        labels = np.array(labels, dtype=np.int64)
        
        # Save to HDF5
        output_path = output_dir / f"{split_name}_features.h5"
        print(f"💾 Saving to {output_path}...")
        
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('xray_features', data=xray_features, compression='gzip')
            f.create_dataset('tabular_features', data=tabular_features, compression='gzip')
            f.create_dataset('ecg_features', data=ecg_features, compression='gzip')
            f.create_dataset('modality_masks', data=modality_masks, compression='gzip')
            f.create_dataset('labels', data=labels, compression='gzip')
            
            # Save patient IDs
            dt = h5py.string_dtype(encoding='utf-8')
            f.create_dataset('patient_ids', data=patient_ids, dtype=dt)
            
            # Metadata
            f.attrs['split'] = split_name
            f.attrs['num_samples'] = len(split_idx)
            f.attrs['feature_dim'] = 256
            f.attrs['num_modalities'] = 3
        
        print(f"✅ Saved {len(split_idx)} samples")
        print(f"   - X-ray features: {xray_features.shape}")
        print(f"   - Tabular features: {tabular_features.shape}")
        print(f"   - Labels distribution: {np.bincount(labels)}")


def main():
    """Main extraction pipeline"""
    print("=" * 70)
    print("Real Feature Extraction for Late Fusion Phase 2")
    print("=" * 70)
    
    # Initialize extractor
    extractor = RealFeatureExtractor()
    
    # Paths to real datasets
    xray_dir = Path("data/images_001/images")
    xray_metadata = Path("data/datasets/Data_Entry_2017.csv")
    tabular_csv = Path("data/datasets/heart.csv")
    
    # Output directory
    output_dir = Path("data/fusion_features")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if datasets exist
    if not xray_metadata.exists():
        print(f"❌ X-ray metadata not found: {xray_metadata}")
        return
    
    if not tabular_csv.exists():
        print(f"❌ Tabular data not found: {tabular_csv}")
        return
    
    # Load datasets
    xray_dataset = extractor.load_xray_dataset(xray_dir, xray_metadata, max_samples=5000)
    tabular_df = extractor.load_tabular_dataset(tabular_csv)
    
    # Create multimodal dataset
    extractor.create_multimodal_dataset(
        xray_dataset=xray_dataset,
        tabular_df=tabular_df,
        output_dir=output_dir
    )
    
    print("\n" + "=" * 70)
    print("✅ Real feature extraction complete!")
    print("=" * 70)
    print(f"\nFeatures saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Verify features: python ml_service/scripts/verify_features.py")
    print("2. Prepare fusion dataset: python ml_service/scripts/prepare_fusion_dataset.py")
    print("3. Upload to Google Drive for Colab training")


if __name__ == '__main__':
    main()

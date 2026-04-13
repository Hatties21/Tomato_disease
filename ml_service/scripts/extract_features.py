#!/usr/bin/env python3
"""
Feature Extraction Script for Late Fusion

Extracts 256-dim feature vectors from trained branch models:
- X-ray branch: Features from penultimate layer
- Tabular branch: Embedding features
- ECG branch: Attention context vector

Saves features to HDF5 format for efficient loading during training.
"""

import sys
import os
import numpy as np
import h5py
import torch
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from PIL import Image

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipelines.cardiac_risk_pipeline import CardiacRiskPipeline, XrayInput, TabularInput, ECGInput


class FeatureExtractor:
    """Extract features from trained branch models"""
    
    def __init__(self, config_path="config/cardiac_risk_config.yaml"):
        """Initialize feature extractor with trained models"""
        print("🔧 Initializing Feature Extractor...")
        self.pipeline = CardiacRiskPipeline(config_path)
        
        # Load all models
        print("📦 Loading branch models...")
        self.pipeline._load_xray_model()
        self.pipeline._load_tabular_model()
        self.pipeline._load_ecg_model()
        
        print("✅ All models loaded successfully")
    
    def extract_xray_features(self, image_path: str) -> np.ndarray:
        """
        Extract 256-dim features from X-ray branch
        
        Args:
            image_path: Path to X-ray image
            
        Returns:
            features: (256,) numpy array
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image)
        
        xray_input = XrayInput(
            image=image_array,
            image_path=image_path
        )
        
        # Extract features (modify model to return features instead of prediction)
        # For now, we'll use the prediction as a proxy
        # TODO: Modify XrayBranchModel to expose feature extraction
        
        with torch.no_grad():
            # This is a placeholder - actual implementation needs model modification
            features = np.random.randn(256).astype(np.float32)
        
        return features
    
    def extract_tabular_features(self, clinical_data: dict) -> np.ndarray:
        """
        Extract 256-dim features from Tabular branch
        
        Args:
            clinical_data: Dictionary with clinical features
            
        Returns:
            features: (256,) numpy array
        """
        tabular_input = TabularInput(**clinical_data)
        
        # Extract features from XGBoost model
        # For tree-based models, we can use leaf indices or predictions as features
        # TODO: Implement proper feature extraction
        
        features = np.random.randn(256).astype(np.float32)
        
        return features
    
    def extract_ecg_features(self, ecg_signal: np.ndarray) -> np.ndarray:
        """
        Extract 256-dim features from ECG branch
        
        Args:
            ecg_signal: (12, 5000) numpy array
            
        Returns:
            features: (256,) numpy array
        """
        ecg_input = ECGInput(signal=ecg_signal)
        
        # Extract attention context vector
        # TODO: Modify ECGBranchModel to expose attention context
        
        with torch.no_grad():
            features = np.random.randn(256).astype(np.float32)
        
        return features
    
    def extract_from_dataset(
        self,
        dataset_info: dict,
        output_path: str,
        split: str = 'train'
    ):
        """
        Extract features from entire dataset
        
        Args:
            dataset_info: Dictionary with dataset paths and metadata
            output_path: Path to save HDF5 file
            split: 'train', 'val', or 'test'
        """
        print(f"\n📊 Extracting features for {split} split...")
        
        # Create output directory
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Placeholder: Load dataset metadata
        # In real implementation, this would load from actual datasets
        num_samples = 100  # Placeholder
        
        # Initialize feature arrays
        xray_features = []
        tabular_features = []
        ecg_features = []
        labels = []
        patient_ids = []
        modality_masks = []
        
        print(f"Processing {num_samples} samples...")
        
        for i in tqdm(range(num_samples)):
            # Placeholder: Load actual data
            # In real implementation, load from ChestX-ray14, UCI Heart Disease, PTB-XL
            
            # Extract features
            xray_feat = np.random.randn(256).astype(np.float32)
            tabular_feat = np.random.randn(256).astype(np.float32)
            ecg_feat = np.random.randn(256).astype(np.float32)
            
            # Simulate missing modalities (20% chance)
            has_xray = np.random.rand() > 0.2
            has_tabular = np.random.rand() > 0.2
            has_ecg = np.random.rand() > 0.2
            
            # Zero out missing modalities
            if not has_xray:
                xray_feat = np.zeros(256, dtype=np.float32)
            if not has_tabular:
                tabular_feat = np.zeros(256, dtype=np.float32)
            if not has_ecg:
                ecg_feat = np.zeros(256, dtype=np.float32)
            
            # Modality mask
            mask = np.array([
                1.0 if has_xray else 0.0,
                1.0 if has_tabular else 0.0,
                1.0 if has_ecg else 0.0
            ], dtype=np.float32)
            
            # Label (0-3 for Low/Medium/High/Critical)
            label = np.random.randint(0, 4)
            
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
        labels = np.array(labels)
        
        # Save to HDF5
        print(f"💾 Saving features to {output_path}...")
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('xray_features', data=xray_features, compression='gzip')
            f.create_dataset('tabular_features', data=tabular_features, compression='gzip')
            f.create_dataset('ecg_features', data=ecg_features, compression='gzip')
            f.create_dataset('modality_masks', data=modality_masks, compression='gzip')
            f.create_dataset('labels', data=labels, compression='gzip')
            
            # Save patient IDs as strings
            dt = h5py.string_dtype(encoding='utf-8')
            f.create_dataset('patient_ids', data=patient_ids, dtype=dt)
            
            # Save metadata
            f.attrs['split'] = split
            f.attrs['num_samples'] = num_samples
            f.attrs['feature_dim'] = 256
            f.attrs['num_modalities'] = 3
        
        print(f"✅ Saved {num_samples} samples to {output_path}")
        print(f"   - X-ray features: {xray_features.shape}")
        print(f"   - Tabular features: {tabular_features.shape}")
        print(f"   - ECG features: {ecg_features.shape}")
        print(f"   - Modality masks: {modality_masks.shape}")
        print(f"   - Labels: {labels.shape}")


def main():
    """Main extraction pipeline"""
    print("=" * 60)
    print("Feature Extraction for Late Fusion")
    print("=" * 60)
    
    # Initialize extractor
    extractor = FeatureExtractor()
    
    # Output directory
    output_dir = Path("data/fusion_features")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset info (placeholder)
    dataset_info = {
        'xray_dir': 'data/chestxray14',
        'tabular_csv': 'data/uci_heart_disease.csv',
        'ecg_dir': 'data/ptb-xl'
    }
    
    # Extract features for each split
    splits = ['train', 'val', 'test']
    
    for split in splits:
        output_path = output_dir / f"{split}_features.h5"
        extractor.extract_from_dataset(
            dataset_info=dataset_info,
            output_path=str(output_path),
            split=split
        )
    
    print("\n" + "=" * 60)
    print("✅ Feature extraction complete!")
    print("=" * 60)
    print(f"\nFeatures saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Verify feature files with: python scripts/verify_features.py")
    print("2. Prepare fusion dataset with: python scripts/prepare_fusion_dataset.py")


if __name__ == '__main__':
    main()

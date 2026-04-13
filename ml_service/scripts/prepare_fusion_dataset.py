#!/usr/bin/env python3
"""
Prepare Fusion Dataset for Late Fusion MLP Training

Reads extracted features from HDF5 files and prepares final training dataset:
- Concatenates features from all 3 modalities (768-dim)
- Adds modality masks (3-dim)
- Final input: 771-dim
- Handles missing modalities with zero-padding
- Creates train/val/test splits with stratification
"""

import numpy as np
import h5py
from pathlib import Path
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns


class FusionDatasetPreparer:
    """Prepare fusion dataset from extracted features"""
    
    def __init__(self, features_dir: str):
        """
        Initialize dataset preparer
        
        Args:
            features_dir: Directory containing extracted feature HDF5 files
        """
        self.features_dir = Path(features_dir)
        
        if not self.features_dir.exists():
            raise ValueError(f"Features directory not found: {features_dir}")
    
    def load_features(self, split: str):
        """
        Load features from HDF5 file
        
        Args:
            split: 'train', 'val', or 'test'
            
        Returns:
            Dictionary with features, masks, labels, patient_ids
        """
        feature_file = self.features_dir / f"{split}_features.h5"
        
        if not feature_file.exists():
            raise ValueError(f"Feature file not found: {feature_file}")
        
        print(f"📂 Loading {split} features from {feature_file}...")
        
        with h5py.File(feature_file, 'r') as f:
            data = {
                'xray_features': f['xray_features'][:],
                'tabular_features': f['tabular_features'][:],
                'ecg_features': f['ecg_features'][:],
                'modality_masks': f['modality_masks'][:],
                'labels': f['labels'][:],
                'patient_ids': [pid.decode('utf-8') for pid in f['patient_ids'][:]]
            }
            
            # Load metadata
            metadata = {
                'split': f.attrs['split'],
                'num_samples': f.attrs['num_samples'],
                'feature_dim': f.attrs['feature_dim'],
                'num_modalities': f.attrs['num_modalities']
            }
        
        print(f"✅ Loaded {data['labels'].shape[0]} samples")
        
        return data, metadata
    
    def concatenate_features(self, data: dict):
        """
        Concatenate features from all modalities
        
        Args:
            data: Dictionary with features and masks
            
        Returns:
            fusion_features: (N, 771) array
            labels: (N,) array
        """
        # Concatenate modality features (768-dim)
        modality_features = np.concatenate([
            data['xray_features'],      # (N, 256)
            data['tabular_features'],   # (N, 256)
            data['ecg_features']        # (N, 256)
        ], axis=1)  # (N, 768)
        
        # Concatenate with modality masks (3-dim)
        fusion_features = np.concatenate([
            modality_features,          # (N, 768)
            data['modality_masks']      # (N, 3)
        ], axis=1)  # (N, 771)
        
        return fusion_features, data['labels']
    
    def analyze_dataset(self, data: dict, split: str):
        """
        Analyze dataset statistics
        
        Args:
            data: Dictionary with features and masks
            split: Split name for logging
        """
        print(f"\n📊 Dataset Statistics for {split}:")
        print(f"   Total samples: {len(data['labels'])}")
        
        # Label distribution
        unique, counts = np.unique(data['labels'], return_counts=True)
        label_names = ['Low', 'Medium', 'High', 'Critical']
        print(f"\n   Label distribution:")
        for label, count in zip(unique, counts):
            print(f"      {label_names[label]}: {count} ({count/len(data['labels'])*100:.1f}%)")
        
        # Modality availability
        masks = data['modality_masks']
        modality_names = ['X-ray', 'Tabular', 'ECG']
        print(f"\n   Modality availability:")
        for i, name in enumerate(modality_names):
            available = np.sum(masks[:, i] > 0)
            print(f"      {name}: {available} ({available/len(masks)*100:.1f}%)")
        
        # Modality combinations
        print(f"\n   Modality combinations:")
        combinations = {}
        for mask in masks:
            key = tuple(mask.astype(int))
            combinations[key] = combinations.get(key, 0) + 1
        
        for combo, count in sorted(combinations.items(), key=lambda x: x[1], reverse=True):
            combo_str = ' + '.join([modality_names[i] for i, v in enumerate(combo) if v > 0])
            if not combo_str:
                combo_str = 'None'
            print(f"      {combo_str}: {count} ({count/len(masks)*100:.1f}%)")
    
    def save_fusion_dataset(
        self,
        fusion_features: np.ndarray,
        labels: np.ndarray,
        patient_ids: list,
        output_path: str,
        split: str
    ):
        """
        Save fusion dataset to HDF5
        
        Args:
            fusion_features: (N, 771) array
            labels: (N,) array
            patient_ids: List of patient IDs
            output_path: Path to save HDF5 file
            split: Split name
        """
        print(f"\n💾 Saving fusion dataset to {output_path}...")
        
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('features', data=fusion_features, compression='gzip')
            f.create_dataset('labels', data=labels, compression='gzip')
            
            # Save patient IDs
            dt = h5py.string_dtype(encoding='utf-8')
            f.create_dataset('patient_ids', data=patient_ids, dtype=dt)
            
            # Save metadata
            f.attrs['split'] = split
            f.attrs['num_samples'] = len(labels)
            f.attrs['feature_dim'] = fusion_features.shape[1]
            f.attrs['num_classes'] = len(np.unique(labels))
        
        print(f"✅ Saved {len(labels)} samples")
        print(f"   Features shape: {fusion_features.shape}")
        print(f"   Labels shape: {labels.shape}")
    
    def visualize_features(self, data: dict, split: str, output_dir: Path):
        """
        Create visualizations of feature distributions
        
        Args:
            data: Dictionary with features and masks
            split: Split name
            output_dir: Directory to save plots
        """
        print(f"\n📈 Creating visualizations for {split}...")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Label distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        unique, counts = np.unique(data['labels'], return_counts=True)
        label_names = ['Low', 'Medium', 'High', 'Critical']
        colors = ['#28a745', '#ffc107', '#fd7e14', '#dc3545']
        
        ax.bar([label_names[i] for i in unique], counts, color=[colors[i] for i in unique])
        ax.set_xlabel('Risk Category')
        ax.set_ylabel('Count')
        ax.set_title(f'Label Distribution - {split.capitalize()} Set')
        plt.tight_layout()
        plt.savefig(output_dir / f'{split}_label_distribution.png', dpi=150)
        plt.close()
        
        # 2. Modality availability
        fig, ax = plt.subplots(figsize=(8, 6))
        masks = data['modality_masks']
        modality_names = ['X-ray', 'Tabular', 'ECG']
        availability = [np.sum(masks[:, i] > 0) for i in range(3)]
        
        ax.bar(modality_names, availability, color=['#42a5f5', '#ab47bc', '#66bb6a'])
        ax.set_ylabel('Number of Samples')
        ax.set_title(f'Modality Availability - {split.capitalize()} Set')
        ax.axhline(y=len(masks), color='r', linestyle='--', alpha=0.5, label='Total samples')
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f'{split}_modality_availability.png', dpi=150)
        plt.close()
        
        # 3. Feature statistics (mean and std per modality)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        feature_names = ['X-ray', 'Tabular', 'ECG']
        features_list = [
            data['xray_features'],
            data['tabular_features'],
            data['ecg_features']
        ]
        
        for ax, name, features in zip(axes, feature_names, features_list):
            # Only consider non-zero features (available modalities)
            non_zero_mask = np.any(features != 0, axis=1)
            if np.sum(non_zero_mask) > 0:
                valid_features = features[non_zero_mask]
                feature_means = np.mean(valid_features, axis=0)
                
                ax.hist(feature_means, bins=50, alpha=0.7, color='steelblue')
                ax.set_xlabel('Feature Mean Value')
                ax.set_ylabel('Count')
                ax.set_title(f'{name} Feature Distribution')
                ax.axvline(x=0, color='r', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{split}_feature_distributions.png', dpi=150)
        plt.close()
        
        print(f"✅ Visualizations saved to {output_dir}")
    
    def prepare_all_splits(self, output_dir: str = None):
        """
        Prepare fusion datasets for all splits
        
        Args:
            output_dir: Directory to save prepared datasets
        """
        if output_dir is None:
            output_dir = self.features_dir / 'prepared'
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 60)
        print("Preparing Fusion Datasets")
        print("=" * 60)
        
        splits = ['train', 'val', 'test']
        
        for split in splits:
            print(f"\n{'='*60}")
            print(f"Processing {split.upper()} split")
            print(f"{'='*60}")
            
            # Load features
            data, metadata = self.load_features(split)
            
            # Analyze dataset
            self.analyze_dataset(data, split)
            
            # Concatenate features
            fusion_features, labels = self.concatenate_features(data)
            
            # Save fusion dataset
            output_path = output_dir / f'{split}_fusion.h5'
            self.save_fusion_dataset(
                fusion_features=fusion_features,
                labels=labels,
                patient_ids=data['patient_ids'],
                output_path=str(output_path),
                split=split
            )
            
            # Create visualizations
            viz_dir = output_dir / 'visualizations'
            self.visualize_features(data, split, viz_dir)
        
        print("\n" + "=" * 60)
        print("✅ All splits prepared successfully!")
        print("=" * 60)
        print(f"\nPrepared datasets saved to: {output_dir}")
        print(f"Visualizations saved to: {output_dir / 'visualizations'}")
        print("\nNext steps:")
        print("1. Verify prepared datasets with: python scripts/verify_fusion_dataset.py")
        print("2. Train fusion MLP with: python scripts/train_fusion_mlp.py")


def main():
    """Main preparation pipeline"""
    features_dir = "data/fusion_features"
    output_dir = "data/fusion_features/prepared"
    
    preparer = FusionDatasetPreparer(features_dir)
    preparer.prepare_all_splits(output_dir)


if __name__ == '__main__':
    main()

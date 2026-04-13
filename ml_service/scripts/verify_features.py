#!/usr/bin/env python3
"""
Verify Extracted Features

Checks integrity and quality of extracted features:
- File existence and format
- Feature dimensions
- Data types
- Missing values
- Feature statistics
"""

import numpy as np
import h5py
from pathlib import Path
import sys


def verify_feature_file(file_path: Path):
    """
    Verify a single feature file
    
    Args:
        file_path: Path to HDF5 feature file
        
    Returns:
        bool: True if valid, False otherwise
    """
    print(f"\n{'='*60}")
    print(f"Verifying: {file_path.name}")
    print(f"{'='*60}")
    
    if not file_path.exists():
        print(f"❌ File not found: {file_path}")
        return False
    
    try:
        with h5py.File(file_path, 'r') as f:
            # Check required datasets
            required_datasets = [
                'xray_features',
                'tabular_features',
                'ecg_features',
                'modality_masks',
                'labels',
                'patient_ids'
            ]
            
            missing = [ds for ds in required_datasets if ds not in f.keys()]
            if missing:
                print(f"❌ Missing datasets: {missing}")
                return False
            
            print("✅ All required datasets present")
            
            # Load data
            xray_features = f['xray_features'][:]
            tabular_features = f['tabular_features'][:]
            ecg_features = f['ecg_features'][:]
            modality_masks = f['modality_masks'][:]
            labels = f['labels'][:]
            patient_ids = f['patient_ids'][:]
            
            # Check shapes
            num_samples = xray_features.shape[0]
            print(f"\n📊 Dataset Info:")
            print(f"   Number of samples: {num_samples}")
            print(f"   X-ray features: {xray_features.shape}")
            print(f"   Tabular features: {tabular_features.shape}")
            print(f"   ECG features: {ecg_features.shape}")
            print(f"   Modality masks: {modality_masks.shape}")
            print(f"   Labels: {labels.shape}")
            print(f"   Patient IDs: {len(patient_ids)}")
            
            # Verify consistent number of samples
            shapes_match = (
                tabular_features.shape[0] == num_samples and
                ecg_features.shape[0] == num_samples and
                modality_masks.shape[0] == num_samples and
                labels.shape[0] == num_samples and
                len(patient_ids) == num_samples
            )
            
            if not shapes_match:
                print("❌ Inconsistent number of samples across datasets")
                return False
            
            print("✅ Consistent number of samples")
            
            # Verify feature dimensions
            if xray_features.shape[1] != 256:
                print(f"❌ X-ray features should be 256-dim, got {xray_features.shape[1]}")
                return False
            
            if tabular_features.shape[1] != 256:
                print(f"❌ Tabular features should be 256-dim, got {tabular_features.shape[1]}")
                return False
            
            if ecg_features.shape[1] != 256:
                print(f"❌ ECG features should be 256-dim, got {ecg_features.shape[1]}")
                return False
            
            if modality_masks.shape[1] != 3:
                print(f"❌ Modality masks should be 3-dim, got {modality_masks.shape[1]}")
                return False
            
            print("✅ Correct feature dimensions")
            
            # Check data types
            print(f"\n🔍 Data Types:")
            print(f"   X-ray features: {xray_features.dtype}")
            print(f"   Tabular features: {tabular_features.dtype}")
            print(f"   ECG features: {ecg_features.dtype}")
            print(f"   Modality masks: {modality_masks.dtype}")
            print(f"   Labels: {labels.dtype}")
            
            # Check for NaN or Inf
            has_nan = (
                np.any(np.isnan(xray_features)) or
                np.any(np.isnan(tabular_features)) or
                np.any(np.isnan(ecg_features)) or
                np.any(np.isnan(modality_masks))
            )
            
            has_inf = (
                np.any(np.isinf(xray_features)) or
                np.any(np.isinf(tabular_features)) or
                np.any(np.isinf(ecg_features)) or
                np.any(np.isinf(modality_masks))
            )
            
            if has_nan:
                print("❌ Found NaN values in features")
                return False
            
            if has_inf:
                print("❌ Found Inf values in features")
                return False
            
            print("✅ No NaN or Inf values")
            
            # Check label range
            unique_labels = np.unique(labels)
            print(f"\n🏷️  Labels:")
            print(f"   Unique labels: {unique_labels}")
            print(f"   Label range: [{labels.min()}, {labels.max()}]")
            
            if not all(label in [0, 1, 2, 3] for label in unique_labels):
                print("❌ Labels should be in range [0, 3]")
                return False
            
            print("✅ Valid label range")
            
            # Check modality masks
            print(f"\n🎭 Modality Masks:")
            mask_values = np.unique(modality_masks)
            print(f"   Unique mask values: {mask_values}")
            
            if not all(val in [0.0, 1.0] for val in mask_values):
                print("❌ Modality masks should be binary (0 or 1)")
                return False
            
            print("✅ Valid modality masks")
            
            # Feature statistics
            print(f"\n📈 Feature Statistics:")
            
            for name, features in [
                ('X-ray', xray_features),
                ('Tabular', tabular_features),
                ('ECG', ecg_features)
            ]:
                # Only consider non-zero features
                non_zero_mask = np.any(features != 0, axis=1)
                if np.sum(non_zero_mask) > 0:
                    valid_features = features[non_zero_mask]
                    print(f"\n   {name}:")
                    print(f"      Available samples: {np.sum(non_zero_mask)}")
                    print(f"      Mean: {valid_features.mean():.4f}")
                    print(f"      Std: {valid_features.std():.4f}")
                    print(f"      Min: {valid_features.min():.4f}")
                    print(f"      Max: {valid_features.max():.4f}")
                else:
                    print(f"\n   {name}: No available samples")
            
            # Check metadata
            if 'split' in f.attrs:
                print(f"\n📝 Metadata:")
                print(f"   Split: {f.attrs['split']}")
                print(f"   Num samples: {f.attrs.get('num_samples', 'N/A')}")
                print(f"   Feature dim: {f.attrs.get('feature_dim', 'N/A')}")
                print(f"   Num modalities: {f.attrs.get('num_modalities', 'N/A')}")
            
            print(f"\n{'='*60}")
            print(f"✅ {file_path.name} is VALID")
            print(f"{'='*60}")
            
            return True
            
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main verification pipeline"""
    print("=" * 60)
    print("Feature File Verification")
    print("=" * 60)
    
    features_dir = Path("data/fusion_features")
    
    if not features_dir.exists():
        print(f"❌ Features directory not found: {features_dir}")
        print("   Run extract_features.py first")
        sys.exit(1)
    
    # Check all splits
    splits = ['train', 'val', 'test']
    results = {}
    
    for split in splits:
        feature_file = features_dir / f"{split}_features.h5"
        results[split] = verify_feature_file(feature_file)
    
    # Summary
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    
    for split, valid in results.items():
        status = "✅ VALID" if valid else "❌ INVALID"
        print(f"   {split.capitalize()}: {status}")
    
    all_valid = all(results.values())
    
    if all_valid:
        print("\n✅ All feature files are valid!")
        print("\nNext step: python scripts/prepare_fusion_dataset.py")
        sys.exit(0)
    else:
        print("\n❌ Some feature files are invalid!")
        print("   Please re-run extract_features.py")
        sys.exit(1)


if __name__ == '__main__':
    main()

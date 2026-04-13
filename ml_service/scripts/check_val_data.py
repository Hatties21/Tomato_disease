#!/usr/bin/env python3
"""Check validation dataset"""
import h5py
import numpy as np
from pathlib import Path

val_path = Path('ml_service/data/fusion_features/prepared/val_fusion.h5')

if not val_path.exists():
    print(f"❌ File not found: {val_path}")
    exit(1)

print(f"📂 Reading: {val_path}")
print()

with h5py.File(val_path, 'r') as f:
    features = f['features'][:]
    labels = f['labels'][:]
    
    print(f"Dataset Info:")
    print(f"  Total samples: {len(labels)}")
    print(f"  Features shape: {features.shape}")
    print(f"  Labels shape: {labels.shape}")
    print()
    
    print(f"Label Distribution:")
    label_counts = np.bincount(labels)
    for i, count in enumerate(label_counts):
        pct = 100 * count / len(labels)
        print(f"  Class {i}: {count} samples ({pct:.2f}%)")
    print()
    
    print(f"Feature Statistics:")
    print(f"  Mean: {features.mean():.4f}")
    print(f"  Std: {features.std():.4f}")
    print(f"  Min: {features.min():.4f}")
    print(f"  Max: {features.max():.4f}")

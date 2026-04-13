#!/usr/bin/env python3
"""
Analyze Model Degeneracy

Investigates why the Late Fusion MLP predicts only one class.
Checks:
- Model weights distribution
- Feature statistics
- Class imbalance in training data
- Activation patterns
"""

import sys
import os
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion.late_fusion import LateFusionMLP


def analyze_checkpoint(checkpoint_path: str):
    """Analyze checkpoint structure and weights"""
    print(f"\n{'='*60}")
    print(f"Analyzing Checkpoint: {checkpoint_path}")
    print(f"{'='*60}\n")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    print(f"📦 Checkpoint Keys:")
    for key in checkpoint.keys():
        print(f"   - {key}")
    
    print(f"\n📊 Model State Dict:")
    state_dict = checkpoint['model_state_dict']
    for name, param in state_dict.items():
        print(f"   {name}: {param.shape}")
    
    # Check classifier weights
    if 'classifier.weight' in state_dict:
        classifier_weights = state_dict['classifier.weight']
        print(f"\n🔍 Classifier Layer Analysis:")
        print(f"   Shape: {classifier_weights.shape}")
        print(f"   Mean: {classifier_weights.mean().item():.6f}")
        print(f"   Std: {classifier_weights.std().item():.6f}")
        print(f"   Min: {classifier_weights.min().item():.6f}")
        print(f"   Max: {classifier_weights.max().item():.6f}")
        
        # Check if weights are too similar (indicating poor training)
        weight_variance = classifier_weights.var(dim=1)
        print(f"\n   Per-class weight variance:")
        for i, var in enumerate(weight_variance):
            print(f"      Class {i}: {var.item():.6f}")
    
    # Check classifier bias
    if 'classifier.bias' in state_dict:
        classifier_bias = state_dict['classifier.bias']
        print(f"\n   Classifier Bias:")
        for i, bias in enumerate(classifier_bias):
            print(f"      Class {i}: {bias.item():.6f}")
    
    # Check training metadata
    if 'epoch' in checkpoint:
        print(f"\n📈 Training Metadata:")
        print(f"   Epoch: {checkpoint['epoch']}")
        if 'train_loss' in checkpoint:
            print(f"   Train Loss: {checkpoint['train_loss']:.6f}")
        if 'val_loss' in checkpoint:
            print(f"   Val Loss: {checkpoint['val_loss']:.6f}")
        if 'train_acc' in checkpoint:
            print(f"   Train Acc: {checkpoint['train_acc']:.4f}")
        if 'val_acc' in checkpoint:
            print(f"   Val Acc: {checkpoint['val_acc']:.4f}")


def analyze_validation_data(data_path: str):
    """Analyze validation dataset"""
    print(f"\n{'='*60}")
    print(f"Analyzing Validation Data: {data_path}")
    print(f"{'='*60}\n")
    
    with h5py.File(data_path, 'r') as f:
        features = f['features'][:]
        labels = f['labels'][:]
    
    print(f"📊 Dataset Statistics:")
    print(f"   Samples: {len(labels)}")
    print(f"   Features shape: {features.shape}")
    print(f"   Labels shape: {labels.shape}")
    
    # Class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n📊 Class Distribution:")
    for cls, count in zip(unique, counts):
        pct = count / len(labels) * 100
        print(f"   Class {cls}: {count} samples ({pct:.1f}%)")
    
    # Feature statistics
    print(f"\n📊 Feature Statistics:")
    print(f"   Mean: {features.mean():.6f}")
    print(f"   Std: {features.std():.6f}")
    print(f"   Min: {features.min():.6f}")
    print(f"   Max: {features.max():.6f}")
    
    # Check for zero features
    zero_features = (features == 0).sum(axis=0)
    print(f"\n   Zero features per dimension:")
    print(f"      X-ray (0-255): {zero_features[:256].sum()} zeros")
    print(f"      Tabular (256-511): {zero_features[256:512].sum()} zeros")
    print(f"      ECG (512-767): {zero_features[512:768].sum()} zeros")
    print(f"      Masks (768-770): {zero_features[768:].sum()} zeros")
    
    # Check modality availability
    masks = features[:, 768:]
    print(f"\n📊 Modality Availability:")
    print(f"   X-ray available: {(masks[:, 0] > 0.5).sum()} samples")
    print(f"   Tabular available: {(masks[:, 1] > 0.5).sum()} samples")
    print(f"   ECG available: {(masks[:, 2] > 0.5).sum()} samples")
    
    return features, labels


def analyze_model_predictions(checkpoint_path: str, features: np.ndarray, labels: np.ndarray):
    """Analyze model prediction patterns"""
    print(f"\n{'='*60}")
    print(f"Analyzing Model Predictions")
    print(f"{'='*60}\n")
    
    # Load model
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    num_classes = checkpoint['model_state_dict']['classifier.weight'].shape[0]
    
    model = LateFusionMLP(
        input_dim=771,
        hidden_dims=[512, 256, 128],
        num_classes=num_classes,
        dropout_rate=0.3
    )
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    
    # Get predictions
    features_tensor = torch.from_numpy(features)
    
    with torch.no_grad():
        class_logits, _ = model(features_tensor)
        class_probs = F.softmax(class_logits, dim=1).numpy()
        pred_classes = np.argmax(class_probs, axis=1)
    
    print(f"📊 Prediction Statistics:")
    unique, counts = np.unique(pred_classes, return_counts=True)
    for cls, count in zip(unique, counts):
        pct = count / len(pred_classes) * 100
        print(f"   Predicted Class {cls}: {count} samples ({pct:.1f}%)")
    
    # Check prediction confidence
    max_probs = class_probs.max(axis=1)
    print(f"\n📊 Prediction Confidence:")
    print(f"   Mean max probability: {max_probs.mean():.4f}")
    print(f"   Std max probability: {max_probs.std():.4f}")
    print(f"   Min max probability: {max_probs.min():.4f}")
    print(f"   Max max probability: {max_probs.max():.4f}")
    
    # Check logits distribution
    print(f"\n📊 Logits Distribution:")
    for i in range(num_classes):
        logits_i = class_logits[:, i].numpy()
        print(f"   Class {i} logits: mean={logits_i.mean():.4f}, std={logits_i.std():.4f}")
    
    # Plot prediction distribution
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # True vs Predicted
    ax = axes[0, 0]
    ax.hist([labels, pred_classes], bins=num_classes, label=['True', 'Predicted'], alpha=0.7)
    ax.set_xlabel('Class')
    ax.set_ylabel('Count')
    ax.set_title('True vs Predicted Class Distribution')
    ax.legend()
    
    # Prediction confidence
    ax = axes[0, 1]
    ax.hist(max_probs, bins=50, alpha=0.7)
    ax.set_xlabel('Max Probability')
    ax.set_ylabel('Count')
    ax.set_title('Prediction Confidence Distribution')
    ax.axvline(max_probs.mean(), color='r', linestyle='--', label=f'Mean: {max_probs.mean():.3f}')
    ax.legend()
    
    # Logits heatmap
    ax = axes[1, 0]
    logits_sample = class_logits[:50].numpy()  # First 50 samples
    im = ax.imshow(logits_sample.T, aspect='auto', cmap='RdBu_r', vmin=-5, vmax=5)
    ax.set_xlabel('Sample')
    ax.set_ylabel('Class')
    ax.set_title('Logits Heatmap (First 50 Samples)')
    plt.colorbar(im, ax=ax)
    
    # Class probabilities heatmap
    ax = axes[1, 1]
    probs_sample = class_probs[:50]  # First 50 samples
    im = ax.imshow(probs_sample.T, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    ax.set_xlabel('Sample')
    ax.set_ylabel('Class')
    ax.set_title('Class Probabilities (First 50 Samples)')
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    
    output_dir = Path('validation_results')
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / 'model_degeneracy_analysis.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Saved analysis plot to {plot_path}")
    plt.close()


def main():
    """Main analysis pipeline"""
    checkpoint_path = 'checkpoint_best.pth'
    data_path = 'ml_service/data/fusion_features/prepared/val_fusion.h5'
    
    print(f"\n{'='*80}")
    print(f"MODEL DEGENERACY ANALYSIS")
    print(f"{'='*80}")
    
    # Analyze checkpoint
    analyze_checkpoint(checkpoint_path)
    
    # Analyze validation data
    features, labels = analyze_validation_data(data_path)
    
    # Analyze predictions
    analyze_model_predictions(checkpoint_path, features, labels)
    
    print(f"\n{'='*80}")
    print(f"✅ ANALYSIS COMPLETE")
    print(f"{'='*80}\n")
    
    print(f"🔍 Key Findings:")
    print(f"   1. Check if classifier weights show high variance (good) or low variance (bad)")
    print(f"   2. Check if class distribution is balanced")
    print(f"   3. Check if features are properly normalized")
    print(f"   4. Check if model predicts diverse classes or just one class")
    print(f"\n💡 Recommendations:")
    print(f"   - If weights have low variance: Model didn't learn properly")
    print(f"   - If predicting one class: Check class imbalance and loss function")
    print(f"   - If features are not normalized: Retrain with proper normalization")
    print(f"   - If small dataset: Use more training data or data augmentation")


if __name__ == '__main__':
    main()

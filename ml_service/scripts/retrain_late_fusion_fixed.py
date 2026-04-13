#!/usr/bin/env python3
"""
Retrain Late Fusion MLP with Fixes

Addresses issues found in validation:
- Class imbalance handling with weighted loss
- Lower learning rate for stability
- Increased regularization
- Per-class accuracy monitoring
- Better early stopping

Usage:
    python ml_service/scripts/retrain_late_fusion_fixed.py --data_dir ml_service/data/fusion_features/prepared
"""

import sys
import os
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion.late_fusion import LateFusionMLP


class FusionDataset(Dataset):
    """Dataset for fusion features"""
    
    def __init__(self, h5_path: str):
        with h5py.File(h5_path, 'r') as f:
            self.features = f['features'][:]
            self.labels = f['labels'][:]
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.features[idx]).float(),
            torch.tensor(self.labels[idx]).long()
        )


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=15, min_delta=0.001, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'   EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def compute_per_class_accuracy(preds, labels, num_classes):
    """Compute accuracy for each class"""
    per_class_acc = {}
    for cls in range(num_classes):
        mask = labels == cls
        if mask.sum() > 0:
            cls_preds = preds[mask]
            cls_labels = labels[mask]
            acc = (cls_preds == cls_labels).sum() / len(cls_labels)
            per_class_acc[cls] = acc
        else:
            per_class_acc[cls] = 0.0
    return per_class_acc


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for features, labels in tqdm(dataloader, desc='Training', leave=False):
        features = features.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        class_logits, _ = model(features)
        loss = criterion(class_logits, labels)
        
        loss.backward()
        
        # Gradient clipping to prevent explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        
        preds = torch.argmax(class_logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in tqdm(dataloader, desc='Validation', leave=False):
            features = features.to(device)
            labels = labels.to(device)
            
            class_logits, _ = model(features)
            loss = criterion(class_logits, labels)
            
            total_loss += loss.item()
            
            preds = torch.argmax(class_logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def main():
    parser = argparse.ArgumentParser(description='Retrain Late Fusion MLP with fixes')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing train_fusion.h5 and val_fusion.h5')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Maximum number of epochs')
    parser.add_argument('--lr', type=float, default=1e-5,
                       help='Learning rate (lowered from 1e-4)')
    parser.add_argument('--dropout', type=float, default=0.5,
                       help='Dropout rate (increased from 0.3)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to train on')
    parser.add_argument('--output_dir', type=str, default='ml_service/models/checkpoints',
                       help='Output directory for checkpoints')
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"RETRAINING LATE FUSION MLP WITH FIXES")
    print(f"{'='*80}\n")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load datasets
    print(f"📂 Loading datasets from {args.data_dir}")
    train_path = Path(args.data_dir) / 'train_fusion.h5'
    val_path = Path(args.data_dir) / 'val_fusion.h5'
    
    if not train_path.exists():
        print(f"❌ Training data not found: {train_path}")
        print(f"   Please run feature extraction first")
        return
    
    if not val_path.exists():
        print(f"❌ Validation data not found: {val_path}")
        return
    
    train_dataset = FusionDataset(str(train_path))
    val_dataset = FusionDataset(str(val_path))
    
    print(f"✅ Loaded {len(train_dataset)} training samples")
    print(f"✅ Loaded {len(val_dataset)} validation samples")
    
    # Analyze class distribution
    print(f"\n📊 Analyzing class distribution...")
    train_labels = train_dataset.labels
    val_labels = val_dataset.labels
    
    train_unique, train_counts = np.unique(train_labels, return_counts=True)
    val_unique, val_counts = np.unique(val_labels, return_counts=True)
    
    print(f"\n   Training set:")
    for cls, count in zip(train_unique, train_counts):
        pct = count / len(train_labels) * 100
        print(f"      Class {cls}: {count:5d} samples ({pct:5.1f}%)")
    
    print(f"\n   Validation set:")
    for cls, count in zip(val_unique, val_counts):
        pct = count / len(val_labels) * 100
        print(f"      Class {cls}: {count:5d} samples ({pct:5.1f}%)")
    
    num_classes = len(train_unique)
    
    # Compute class weights for balanced loss
    print(f"\n⚖️  Computing class weights for balanced loss...")
    class_weights = compute_class_weight('balanced', classes=train_unique, y=train_labels)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    
    print(f"   Class weights:")
    for cls, weight in zip(train_unique, class_weights):
        print(f"      Class {cls}: {weight:.4f}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print(f"\n🏗️  Creating model...")
    device = torch.device(args.device)
    print(f"   Device: {device}")
    
    model = LateFusionMLP(
        input_dim=771,
        hidden_dims=[512, 256, 128],
        num_classes=num_classes,
        dropout_rate=args.dropout
    ).to(device)
    
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Dropout rate: {args.dropout} (increased from 0.3)")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    print(f"   Learning rate: {args.lr} (lowered from 1e-4)")
    print(f"   Loss: Weighted CrossEntropyLoss")
    print(f"   Optimizer: Adam")
    print(f"   Scheduler: ReduceLROnPlateau")
    
    # Early stopping
    early_stopping = EarlyStopping(patience=15, min_delta=0.001)
    
    # Training loop
    print(f"\n🚀 Starting training for {args.epochs} epochs...")
    print(f"{'='*80}\n")
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss, train_acc, train_preds, train_labels_np = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_acc, val_preds, val_labels_np = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Record metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # Compute per-class accuracy
        train_per_class = compute_per_class_accuracy(train_preds, train_labels_np, num_classes)
        val_per_class = compute_per_class_accuracy(val_preds, val_labels_np, num_classes)
        
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        print(f"   Train Per-Class Acc: {' | '.join([f'C{i}:{acc:.3f}' for i, acc in train_per_class.items()])}")
        print(f"   Val Per-Class Acc:   {' | '.join([f'C{i}:{acc:.3f}' for i, acc in val_per_class.items()])}")
        
        # Check for degeneracy (all predictions same class)
        unique_preds = np.unique(val_preds)
        if len(unique_preds) == 1:
            print(f"   ⚠️  WARNING: Model predicting only class {unique_preds[0]}!")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs,
                'best_val_loss': best_val_loss,
                'best_val_acc': best_val_acc,
                'class_weights': class_weights.tolist(),
                'num_classes': num_classes
            }
            
            checkpoint_path = output_dir / 'checkpoint_best_fixed.pth'
            torch.save(checkpoint, checkpoint_path)
            print(f"   💾 Saved best model (val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f})")
        
        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\n⏹️  Early stopping triggered at epoch {epoch+1}")
            break
        
        print()
    
    print(f"\n{'='*80}")
    print(f"✅ TRAINING COMPLETE")
    print(f"{'='*80}\n")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {output_dir / 'checkpoint_best_fixed.pth'}")
    
    # Plot training curves
    print(f"\n📊 Generating training curves...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    ax = axes[0]
    ax.plot(train_losses, label='Train Loss', linewidth=2)
    ax.plot(val_losses, label='Val Loss', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training and Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Accuracy
    ax = axes[1]
    ax.plot(train_accs, label='Train Acc', linewidth=2)
    ax.plot(val_accs, label='Val Acc', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Training and Validation Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = output_dir / 'training_curves_fixed.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved training curves to {plot_path}")
    plt.close()
    
    # Final validation report
    print(f"\n📋 Final Validation Report:")
    print(f"\n{classification_report(val_labels_np, val_preds, target_names=[f'Class {i}' for i in range(num_classes)])}")
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(val_labels_np, val_preds)
    print(cm)
    
    print(f"\n💡 Next Steps:")
    print(f"   1. Run validation script to check AUC > 0.85")
    print(f"   2. Compare with ensemble fusion baseline")
    print(f"   3. If requirements met, proceed to Task 10 (Integration)")


if __name__ == '__main__':
    main()

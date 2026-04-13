#!/usr/bin/env python3
"""
Training Script for Late Fusion MLP

Implements two-phase training strategy:
- Phase 1: Train MLP with frozen branch models (10 epochs)
- Phase 2: Fine-tune end-to-end with unfrozen branches (20 epochs)

Multi-task loss: categorical_crossentropy + MSE
Optimizer: Adam with learning rate scheduling
Early stopping and model checkpointing
"""

import sys
import os
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
from datetime import datetime

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion.late_fusion import LateFusionMLP


class FusionDataset(Dataset):
    """Dataset for fusion MLP training"""
    
    def __init__(self, h5_path: str):
        """
        Load fusion dataset from HDF5
        
        Args:
            h5_path: Path to HDF5 file with features and labels
        """
        self.h5_path = h5_path
        
        with h5py.File(h5_path, 'r') as f:
            self.features = f['features'][:]
            self.labels = f['labels'][:]
            self.num_samples = len(self.labels)
        
        print(f"✅ Loaded {self.num_samples} samples from {h5_path}")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        features = torch.from_numpy(self.features[idx]).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # Convert label to risk score (0-1)
        # Low=0 → 0.125, Medium=1 → 0.375, High=2 → 0.625, Critical=3 → 0.875
        risk_score = (label.float() + 0.5) / 4.0
        
        return features, label, risk_score


class FusionMLPTrainer:
    """Trainer for Late Fusion MLP"""
    
    def __init__(
        self,
        model: LateFusionMLP,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = 'cuda',
        output_dir: str = 'models/fusion_mlp'
    ):
        """
        Initialize trainer
        
        Args:
            model: LateFusionMLP model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            output_dir: Directory to save models and logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss functions
        self.classification_loss = nn.CrossEntropyLoss()
        self.regression_loss = nn.MSELoss()
        
        # Loss weights
        self.alpha = 0.7  # Classification weight
        self.beta = 0.3   # Regression weight
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_class_loss': [],
            'train_reg_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_class_loss': [],
            'val_reg_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
    
    def compute_loss(self, class_logits, risk_scores, labels, target_scores):
        """
        Compute multi-task loss
        
        Args:
            class_logits: (batch_size, 4) class logits
            risk_scores: (batch_size, 1) predicted risk scores
            labels: (batch_size,) true class labels
            target_scores: (batch_size,) true risk scores
            
        Returns:
            total_loss, class_loss, reg_loss
        """
        # Classification loss
        class_loss = self.classification_loss(class_logits, labels)
        
        # Regression loss
        reg_loss = self.regression_loss(risk_scores.squeeze(), target_scores)
        
        # Total loss
        total_loss = self.alpha * class_loss + self.beta * reg_loss
        
        return total_loss, class_loss, reg_loss
    
    def train_epoch(self, optimizer):
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        total_class_loss = 0
        total_reg_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        
        for features, labels, target_scores in pbar:
            features = features.to(self.device)
            labels = labels.to(self.device)
            target_scores = target_scores.to(self.device)
            
            # Forward pass
            class_logits, risk_scores = self.model(features)
            
            # Compute loss
            loss, class_loss, reg_loss = self.compute_loss(
                class_logits, risk_scores, labels, target_scores
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            total_class_loss += class_loss.item()
            total_reg_loss += reg_loss.item()
            
            _, predicted = torch.max(class_logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_class_loss = total_class_loss / len(self.train_loader)
        avg_reg_loss = total_reg_loss / len(self.train_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, avg_class_loss, avg_reg_loss, accuracy
    
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        
        total_loss = 0
        total_class_loss = 0
        total_reg_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for features, labels, target_scores in tqdm(self.val_loader, desc='Validation'):
                features = features.to(self.device)
                labels = labels.to(self.device)
                target_scores = target_scores.to(self.device)
                
                # Forward pass
                class_logits, risk_scores = self.model(features)
                
                # Compute loss
                loss, class_loss, reg_loss = self.compute_loss(
                    class_logits, risk_scores, labels, target_scores
                )
                
                # Metrics
                total_loss += loss.item()
                total_class_loss += class_loss.item()
                total_reg_loss += reg_loss.item()
                
                _, predicted = torch.max(class_logits, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / len(self.val_loader)
        avg_class_loss = total_class_loss / len(self.val_loader)
        avg_reg_loss = total_reg_loss / len(self.val_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, avg_class_loss, avg_reg_loss, accuracy
    
    def save_checkpoint(self, epoch, optimizer, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }
        
        # Save latest checkpoint
        checkpoint_path = self.output_dir / 'checkpoint_latest.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.output_dir / 'fusion_mlp_model.pth'
            torch.save(checkpoint, best_path)
            print(f"💾 Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        print(f"✅ Loaded checkpoint from {checkpoint_path}")
        return checkpoint['epoch']
    
    def train(
        self,
        num_epochs: int,
        learning_rate: float,
        patience: int = 10,
        resume_from: str = None
    ):
        """
        Train model
        
        Args:
            num_epochs: Number of epochs to train
            learning_rate: Initial learning rate
            patience: Early stopping patience
            resume_from: Path to checkpoint to resume from
        """
        # Optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Resume from checkpoint if provided
        start_epoch = 0
        if resume_from and os.path.exists(resume_from):
            start_epoch = self.load_checkpoint(resume_from)
            # Restore optimizer state
            checkpoint = torch.load(resume_from, map_location=self.device)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"\n{'='*60}")
        print(f"Training Late Fusion MLP")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Epochs: {num_epochs}")
        print(f"Learning Rate: {learning_rate}")
        print(f"Patience: {patience}")
        print(f"Output Dir: {self.output_dir}")
        print(f"{'='*60}\n")
        
        for epoch in range(start_epoch, num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_class_loss, train_reg_loss, train_acc = self.train_epoch(optimizer)
            
            # Validate
            val_loss, val_class_loss, val_reg_loss, val_acc = self.validate()
            
            # Learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_class_loss'].append(train_class_loss)
            self.history['train_reg_loss'].append(train_reg_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_class_loss'].append(val_class_loss)
            self.history['val_reg_loss'].append(val_reg_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Print metrics
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  - Class Loss: {train_class_loss:.4f}")
            print(f"  - Reg Loss: {train_reg_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"  - Class Loss: {val_class_loss:.4f}")
            print(f"  - Reg Loss: {val_reg_loss:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Check for improvement
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.patience_counter = 0
                print(f"✅ New best validation loss: {val_loss:.4f}")
            else:
                self.patience_counter += 1
                print(f"⏳ No improvement for {self.patience_counter} epochs")
            
            # Save checkpoint
            self.save_checkpoint(epoch, optimizer, is_best)
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
                print(f"Best validation loss: {self.best_val_loss:.4f} at epoch {self.best_epoch+1}")
                break
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"{'='*60}")
        print(f"Best Epoch: {self.best_epoch+1}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"Best Val Acc: {self.history['val_acc'][self.best_epoch]:.2f}%")
        
        # Save training history
        self.save_training_history()
        
        # Plot training curves
        self.plot_training_curves()
    
    def save_training_history(self):
        """Save training history to JSON"""
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"💾 Saved training history to {history_path}")
    
    def plot_training_curves(self):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Loss
        axes[0, 0].plot(epochs, self.history['train_loss'], label='Train', marker='o')
        axes[0, 0].plot(epochs, self.history['val_loss'], label='Val', marker='s')
        axes[0, 0].axvline(x=self.best_epoch+1, color='r', linestyle='--', alpha=0.5, label='Best')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Total Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(epochs, self.history['train_acc'], label='Train', marker='o')
        axes[0, 1].plot(epochs, self.history['val_acc'], label='Val', marker='s')
        axes[0, 1].axvline(x=self.best_epoch+1, color='r', linestyle='--', alpha=0.5, label='Best')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Component losses
        axes[1, 0].plot(epochs, self.history['train_class_loss'], label='Train Class', marker='o')
        axes[1, 0].plot(epochs, self.history['val_class_loss'], label='Val Class', marker='s')
        axes[1, 0].plot(epochs, self.history['train_reg_loss'], label='Train Reg', marker='^', alpha=0.7)
        axes[1, 0].plot(epochs, self.history['val_reg_loss'], label='Val Reg', marker='v', alpha=0.7)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('Classification and Regression Losses')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate
        axes[1, 1].plot(epochs, self.history['lr'], marker='o', color='purple')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = self.output_dir / 'training_curves.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"📊 Saved training curves to {plot_path}")
        plt.close()


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("Late Fusion MLP Training")
    print("=" * 60)
    
    # Configuration
    config = {
        'data_dir': 'data/fusion_features/prepared',
        'output_dir': 'models/fusion_mlp',
        'batch_size': 32,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        
        # Phase 1: Train MLP with frozen branches
        'phase1': {
            'num_epochs': 10,
            'learning_rate': 1e-4,
            'patience': 10
        },
        
        # Phase 2: Fine-tune end-to-end
        'phase2': {
            'num_epochs': 20,
            'learning_rate': 1e-5,
            'patience': 10
        }
    }
    
    print(f"\n📋 Configuration:")
    print(f"   Data Dir: {config['data_dir']}")
    print(f"   Output Dir: {config['output_dir']}")
    print(f"   Batch Size: {config['batch_size']}")
    print(f"   Device: {config['device']}")
    
    # Load datasets
    print(f"\n📂 Loading datasets...")
    train_dataset = FusionDataset(f"{config['data_dir']}/train_fusion.h5")
    val_dataset = FusionDataset(f"{config['data_dir']}/val_fusion.h5")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True if config['device'] == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True if config['device'] == 'cuda' else False
    )
    
    print(f"✅ Data loaders created")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    
    # Create model
    print(f"\n🏗️ Creating model...")
    model = LateFusionMLP(
        input_dim=771,
        hidden_dims=[512, 256, 128],
        num_classes=4,
        dropout_rate=0.3
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model created")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = FusionMLPTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=config['device'],
        output_dir=config['output_dir']
    )
    
    # Phase 1: Train MLP with frozen branches
    print(f"\n{'='*60}")
    print(f"PHASE 1: Train MLP with Frozen Branches")
    print(f"{'='*60}")
    
    trainer.train(
        num_epochs=config['phase1']['num_epochs'],
        learning_rate=config['phase1']['learning_rate'],
        patience=config['phase1']['patience']
    )
    
    # Save Phase 1 model
    phase1_path = Path(config['output_dir']) / 'phase1_complete.pth'
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'history': trainer.history,
        'config': config
    }
    torch.save(checkpoint, phase1_path)
    print(f"\n💾 Saved Phase 1 model to {phase1_path}")
    
    # Phase 2: Fine-tune end-to-end
    # Note: In real implementation, this would unfreeze branch models
    # For now, we continue training the MLP
    print(f"\n{'='*60}")
    print(f"PHASE 2: Fine-tune End-to-End")
    print(f"{'='*60}")
    print(f"⚠ Note: Branch models not included in this training")
    print(f"   In production, branch models would be unfrozen here")
    
    # Reset trainer for Phase 2
    trainer.best_val_loss = float('inf')
    trainer.patience_counter = 0
    
    trainer.train(
        num_epochs=config['phase2']['num_epochs'],
        learning_rate=config['phase2']['learning_rate'],
        patience=config['phase2']['patience'],
        resume_from=str(phase1_path)
    )
    
    # Save final configuration
    config_path = Path(config['output_dir']) / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"\n💾 Saved configuration to {config_path}")
    
    print(f"\n{'='*60}")
    print(f"✅ Training Complete!")
    print(f"{'='*60}")
    print(f"\nModel saved to: {config['output_dir']}/fusion_mlp_model.pth")
    print(f"Training curves: {config['output_dir']}/training_curves.png")
    print(f"Training history: {config['output_dir']}/training_history.json")
    print(f"\nNext steps:")
    print(f"1. Evaluate model with: python scripts/evaluate_fusion_mlp.py")
    print(f"2. Compare with Ensemble Fusion baseline")
    print(f"3. Integrate into CardiacRiskPipeline")


if __name__ == '__main__':
    main()

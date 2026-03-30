"""
Train multi-label classification model for 14 chest diseases.
Uses NIH ChestX-ray14 dataset.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import logging
from tqdm import tqdm
import json
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# 14 disease classes
DISEASE_CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]


class ChestXrayDataset(Dataset):
    """NIH ChestX-ray14 Dataset."""
    
    def __init__(self, csv_file, images_dir, transform=None, split='train'):
        """
        Args:
            csv_file: Path to Data_Entry_2017.csv
            images_dir: Directory with all images
            transform: Optional transform
            split: 'train', 'val', or 'test'
        """
        self.df = pd.read_csv(csv_file)
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.split = split
        
        # Split dataset (70/15/15)
        np.random.seed(42)
        indices = np.random.permutation(len(self.df))
        train_end = int(len(self.df) * 0.7)
        val_end = int(len(self.df) * 0.85)
        
        if split == 'train':
            self.indices = indices[:train_end]
        elif split == 'val':
            self.indices = indices[train_end:val_end]
        else:  # test
            self.indices = indices[val_end:]
        
        self.df = self.df.iloc[self.indices].reset_index(drop=True)
        
        logger.info(f"{split.upper()} dataset: {len(self.df)} images")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_name = row['Image Index']
        img_path = self.images_dir / img_name
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"Error loading {img_path}: {e}")
            # Return black image if error
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Parse labels
        finding_labels = row['Finding Labels']
        labels = np.zeros(len(DISEASE_CLASSES), dtype=np.float32)
        
        if finding_labels != 'No Finding':
            diseases = finding_labels.split('|')
            for disease in diseases:
                if disease in DISEASE_CLASSES:
                    idx = DISEASE_CLASSES.index(disease)
                    labels[idx] = 1.0
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.from_numpy(labels)


class ChestXrayClassifier(nn.Module):
    """Multi-label classification model."""
    
    def __init__(self, num_classes=14, backbone='resnet50', pretrained=True):
        """
        Args:
            num_classes: Number of disease classes
            backbone: 'resnet50', 'efficientnet_b3', or 'densenet121'
            pretrained: Use ImageNet pretrained weights
        """
        super().__init__()
        
        self.backbone_name = backbone
        
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        
        elif backbone == 'efficientnet_b3':
            self.backbone = models.efficientnet_b3(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        
        elif backbone == 'densenet121':
            self.backbone = models.densenet121(pretrained=pretrained)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


class ClassificationTrainer:
    """Trainer for classification model."""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        learning_rate=1e-4,
        weight_decay=1e-5
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss and optimizer
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Metrics
        self.best_auc = 0.0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'val_ap': []
        }
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        all_labels = []
        all_preds = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Validation'):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                # Collect predictions
                probs = torch.sigmoid(outputs)
                all_labels.append(labels.cpu().numpy())
                all_preds.append(probs.cpu().numpy())
        
        # Compute metrics
        all_labels = np.vstack(all_labels)
        all_preds = np.vstack(all_preds)
        
        # AUC-ROC per class
        aucs = []
        for i in range(len(DISEASE_CLASSES)):
            if all_labels[:, i].sum() > 0:  # Only if class exists
                auc = roc_auc_score(all_labels[:, i], all_preds[:, i])
                aucs.append(auc)
        
        mean_auc = np.mean(aucs) if aucs else 0.0
        
        # Average Precision
        aps = []
        for i in range(len(DISEASE_CLASSES)):
            if all_labels[:, i].sum() > 0:
                ap = average_precision_score(all_labels[:, i], all_preds[:, i])
                aps.append(ap)
        
        mean_ap = np.mean(aps) if aps else 0.0
        
        return total_loss / len(self.val_loader), mean_auc, mean_ap
    
    def train(self, num_epochs, save_dir='models'):
        """Train model for multiple epochs."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model: {self.model.backbone_name}")
        
        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_auc, val_ap = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_auc)
            
            # Log metrics
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}")
            logger.info(f"Val AUC: {val_auc:.4f}")
            logger.info(f"Val AP: {val_ap:.4f}")
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_auc'].append(val_auc)
            self.history['val_ap'].append(val_ap)
            
            # Save best model
            if val_auc > self.best_auc:
                self.best_auc = val_auc
                model_path = save_dir / 'classification_best.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_auc': self.best_auc,
                    'history': self.history,
                    'backbone': self.model.backbone_name,
                    'classes': DISEASE_CLASSES
                }, model_path)
                logger.info(f"✓ Saved best model (AUC: {val_auc:.4f})")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                checkpoint_path = save_dir / f'classification_epoch_{epoch+1}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'history': self.history
                }, checkpoint_path)
        
        # Save final model
        final_path = save_dir / 'classification_final.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'best_auc': self.best_auc,
            'history': self.history,
            'backbone': self.model.backbone_name,
            'classes': DISEASE_CLASSES
        }, final_path)
        
        logger.info(f"\n✓ Training completed!")
        logger.info(f"Best AUC: {self.best_auc:.4f}")
        logger.info(f"Models saved to: {save_dir}")


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train chest X-ray classification model')
    parser.add_argument('--csv-file', type=str, default='data/Data_Entry_2017.csv',
                       help='Path to Data_Entry_2017.csv')
    parser.add_argument('--images-dir', type=str, default='data/images',
                       help='Directory with images')
    parser.add_argument('--backbone', type=str, default='resnet50',
                       choices=['resnet50', 'efficientnet_b3', 'densenet121'],
                       help='Backbone architecture')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--img-size', type=int, default=224,
                       help='Image size')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--save-dir', type=str, default='models',
                       help='Directory to save models')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    logger.info("Loading datasets...")
    train_dataset = ChestXrayDataset(
        args.csv_file,
        args.images_dir,
        transform=train_transform,
        split='train'
    )
    
    val_dataset = ChestXrayDataset(
        args.csv_file,
        args.images_dir,
        transform=val_transform,
        split='val'
    )
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Model
    logger.info(f"Creating model with backbone: {args.backbone}")
    model = ChestXrayClassifier(
        num_classes=len(DISEASE_CLASSES),
        backbone=args.backbone,
        pretrained=True
    )
    
    # Trainer
    trainer = ClassificationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr
    )
    
    # Train
    trainer.train(num_epochs=args.epochs, save_dir=args.save_dir)


if __name__ == "__main__":
    main()

"""
Tomato Disease Training Script for Google Colab

Copy từng cell vào Colab notebook và chạy tuần tự.
Mỗi section được đánh dấu bằng # CELL X
"""

# ============================================================================
# CELL 1: Check GPU
# ============================================================================
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")


# ============================================================================
# CELL 2: Mount Google Drive
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

import os
print("Drive mounted successfully!")
print("Files in Drive:", os.listdir('/content/drive/MyDrive'))


# ============================================================================
# CELL 3: Install dependencies
# ============================================================================
!pip install -q torch torchvision torchaudio
!pip install -q pillow opencv-python
!pip install -q tqdm matplotlib seaborn
!pip install -q scikit-learn pandas numpy
!pip install -q grad-cam kaggle

print("✅ Dependencies installed!")


# ============================================================================
# CELL 4: Setup Kaggle API (chỉ chạy 1 lần)
# ============================================================================
from google.colab import files

print("Upload your kaggle.json file:")
uploaded = files.upload()

!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

print("✅ Kaggle API configured!")


# ============================================================================
# CELL 5: Create project structure
# ============================================================================
import os

# Create directories
os.makedirs('/content/tomato_disease/data/plantvillage', exist_ok=True)
os.makedirs('/content/tomato_disease/models', exist_ok=True)
os.makedirs('/content/tomato_disease/outputs', exist_ok=True)

os.chdir('/content/tomato_disease')
print("Current directory:", os.getcwd())


# ============================================================================
# CELL 6: Download PlantVillage dataset
# ============================================================================
!kaggle datasets download -d arjuntejaswi/plant-village
!unzip -q plant-village.zip -d data/plantvillage_raw

print("✅ Dataset downloaded!")


# ============================================================================
# CELL 7: Organize dataset into train/val/test
# ============================================================================
import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# Set random seed
random.seed(42)

# Find tomato images
images_by_class = defaultdict(list)

for root, dirs, files in os.walk('data/plantvillage_raw'):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            if 'tomato' in root.lower():
                # Extract disease name
                dir_name = Path(root).name.lower()
                
                # Map to class name
                if 'bacterial_spot' in dir_name or 'bacterial spot' in dir_name:
                    disease_class = 'Bacterial_Spot'
                elif 'early_blight' in dir_name or 'early blight' in dir_name:
                    disease_class = 'Early_Blight'
                elif 'late_blight' in dir_name or 'late blight' in dir_name:
                    disease_class = 'Late_Blight'
                elif 'leaf_mold' in dir_name or 'leaf mold' in dir_name:
                    disease_class = 'Leaf_Mold'
                elif 'septoria' in dir_name:
                    disease_class = 'Septoria_Leaf_Spot'
                elif 'spider' in dir_name or 'mite' in dir_name:
                    disease_class = 'Spider_Mites'
                elif 'target_spot' in dir_name or 'target spot' in dir_name:
                    disease_class = 'Target_Spot'
                elif 'yellow' in dir_name and 'curl' in dir_name:
                    disease_class = 'Yellow_Leaf_Curl_Virus'
                elif 'mosaic' in dir_name:
                    disease_class = 'Mosaic_Virus'
                elif 'healthy' in dir_name:
                    disease_class = 'Healthy'
                else:
                    continue
                
                image_path = Path(root) / file
                images_by_class[disease_class].append(image_path)

# Print statistics
print("Found images:")
for disease_class in sorted(images_by_class.keys()):
    print(f"  {disease_class}: {len(images_by_class[disease_class])} images")

# Split dataset (70/15/15)
for disease_class, images in images_by_class.items():
    random.shuffle(images)
    
    n_total = len(images)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)
    
    train_images = images[:n_train]
    val_images = images[n_train:n_train + n_val]
    test_images = images[n_train + n_val:]
    
    # Copy to organized structure
    for split_name, split_images in [('train', train_images), ('val', val_images), ('test', test_images)]:
        split_dir = Path(f'data/plantvillage/{split_name}/{disease_class}')
        split_dir.mkdir(parents=True, exist_ok=True)
        
        for i, src_path in enumerate(split_images):
            dst_path = split_dir / f"{disease_class}_{i:04d}{src_path.suffix}"
            shutil.copy2(src_path, dst_path)

print("\n✅ Dataset organized!")
print(f"Train: data/plantvillage/train/")
print(f"Val:   data/plantvillage/val/")
print(f"Test:  data/plantvillage/test/")


# ============================================================================
# CELL 8: Define model architecture
# ============================================================================
import torch
import torch.nn as nn
import torchvision.models as models

class TomatoDiseaseClassifier(nn.Module):
    def __init__(self, num_classes=10, architecture='densenet121', pretrained=True):
        super().__init__()
        
        if architecture == 'densenet121':
            self.backbone = models.densenet121(pretrained=pretrained)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Linear(num_features, num_classes)
        elif architecture == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier[1] = nn.Linear(num_features, num_classes)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
    
    def forward(self, x):
        return self.backbone(x)

print("✅ Model class defined!")


# ============================================================================
# CELL 9: Create dataloaders
# ============================================================================
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import DataLoader

# Transforms
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Datasets
train_dataset = datasets.ImageFolder('data/plantvillage/train', transform=train_transform)
val_dataset = datasets.ImageFolder('data/plantvillage/val', transform=val_transform)
test_dataset = datasets.ImageFolder('data/plantvillage/test', transform=val_transform)

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

class_names = train_dataset.classes

print(f"✅ Dataloaders created!")
print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")
print(f"Classes: {class_names}")


# ============================================================================
# CELL 10: Initialize model
# ============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = TomatoDiseaseClassifier(num_classes=10, architecture='densenet121', pretrained=True)
model = model.to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


# ============================================================================
# CELL 11: Training loop
# ============================================================================
import torch.optim as optim
from tqdm import tqdm

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

num_epochs = 50
best_val_acc = 0.0
patience = 10
patience_counter = 0

history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

for epoch in range(num_epochs):
    print(f"\n{'='*60}")
    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"{'='*60}")
    
    # Training
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for images, labels in tqdm(train_loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
    
    train_loss = train_loss / len(train_loader)
    train_acc = 100. * train_correct / train_total
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    
    val_loss = val_loss / len(val_loader)
    val_acc = 100. * val_correct / val_total
    
    # Update history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    scheduler.step()
    print(f"Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'models/best_model.pth')
        print(f"✅ Best model saved! Val Acc: {val_acc:.2f}%")
        patience_counter = 0
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= patience:
        print(f"\n⚠️ Early stopping triggered after {epoch+1} epochs")
        break
    
    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
        }, f'models/checkpoint_epoch_{epoch+1}.pth')

print(f"\n{'='*60}")
print(f"Training completed!")
print(f"Best validation accuracy: {best_val_acc:.2f}%")
print(f"{'='*60}")


# ============================================================================
# CELL 12: Plot training history
# ============================================================================
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(history['train_loss'], label='Train Loss')
ax1.plot(history['val_loss'], label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Validation Loss')
ax1.legend()
ax1.grid(True)

ax2.plot(history['train_acc'], label='Train Acc')
ax2.plot(history['val_acc'], label='Val Acc')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training and Validation Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('outputs/training_history.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================================================
# CELL 13: Evaluate on test set
# ============================================================================
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

model.load_state_dict(torch.load('models/best_model.pth'))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='weighted')
recall = recall_score(all_labels, all_preds, average='weighted')
f1 = f1_score(all_labels, all_preds, average='weighted')

print(f"\n{'='*60}")
print(f"Test Set Evaluation")
print(f"{'='*60}")
print(f"Accuracy:  {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall:    {recall*100:.2f}%")
print(f"F1-Score:  {f1*100:.2f}%")
print(f"{'='*60}")

print("\nPer-Class Performance:")
print(classification_report(all_labels, all_preds, target_names=class_names))


# ============================================================================
# CELL 14: Plot confusion matrix
# ============================================================================
import seaborn as sns

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================================================
# CELL 15: Copy to Google Drive
# ============================================================================
import shutil

backup_dir = '/content/drive/MyDrive/tomato_disease_trained'
os.makedirs(backup_dir, exist_ok=True)

shutil.copy('models/best_model.pth', f'{backup_dir}/best_model.pth')
shutil.copy('outputs/training_history.png', f'{backup_dir}/training_history.png')
shutil.copy('outputs/confusion_matrix.png', f'{backup_dir}/confusion_matrix.png')

print(f"✅ Files backed up to {backup_dir}")


# ============================================================================
# CELL 16: Download files (optional)
# ============================================================================
from google.colab import files

files.download('models/best_model.pth')
files.download('outputs/training_history.png')
files.download('outputs/confusion_matrix.png')

print("✅ Files downloaded!")

"""
Train Tomato Disease Model Locally

Train DenseNet121 on RTX 3050 Laptop (4GB VRAM)
Optimized for low memory usage
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from pathlib import Path
import time

# ============================================================================
# Configuration
# ============================================================================

# Paths
DATA_DIR = Path("data/side_prepared")
OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)

# Model config
NUM_CLASSES = 10
BATCH_SIZE = 32  # Larger batch for CPU efficiency
NUM_EPOCHS = 40  # Good balance for accuracy
LEARNING_RATE = 0.001
NUM_WORKERS = 0  # Set to 0 for Windows
SAVE_CHECKPOINT_EVERY = 5  # Save every 5 epochs

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Warning if using CPU
if not torch.cuda.is_available():
    print("\n" + "="*80)
    print("⚠️  TRAINING ON CPU (GPU NOT AVAILABLE)")
    print("="*80)
    print("PyTorch CUDA is not available for Python 3.14 on Windows yet.")
    print("\nEstimated time: 8-12 hours (overnight training)")
    print("\nAlternatives:")
    print("  1. Use Google Colab (2-3 hours with free GPU)")
    print("  2. Continue with CPU training (slower but works)")
    print("\nPress Ctrl+C within 10 seconds to cancel...")
    print("="*80)
    import time
    try:
        time.sleep(10)
    except KeyboardInterrupt:
        print("\n\nTraining cancelled!")
        exit(0)
    print("\nStarting CPU training...\n")

print("=" * 80)
print("TRAINING CONFIGURATION")
print("=" * 80)
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"Batch Size: {BATCH_SIZE}")
print(f"Epochs: {NUM_EPOCHS}")
print("=" * 80)

# ============================================================================
# Data Loading
# ============================================================================

print("\nLoading datasets...")

# Data transforms
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load datasets
train_dataset = datasets.ImageFolder(DATA_DIR / 'train', transform=train_transform)
val_dataset = datasets.ImageFolder(DATA_DIR / 'val', transform=val_transform)
test_dataset = datasets.ImageFolder(DATA_DIR / 'test', transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                        num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                         num_workers=NUM_WORKERS, pin_memory=True)

print(f"\nTrain: {len(train_dataset)} images")
print(f"Val: {len(val_dataset)} images")
print(f"Test: {len(test_dataset)} images")
print(f"\nClasses: {train_dataset.classes}")

# ============================================================================
# Model
# ============================================================================

print("\nCreating model...")

model = models.densenet121(pretrained=True)
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
model = model.to(DEVICE)

# Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                                  patience=3)

print("Model ready!")

# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/len(loader):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss/len(loader), 100.*correct/total


def validate(model, loader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validating'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss/len(loader), 100.*correct/total


# ============================================================================
# Training Loop
# ============================================================================

print("\n" + "=" * 80)
print("STARTING TRAINING")
print("=" * 80)

best_val_acc = 0.0
train_losses = []
val_losses = []
train_accs = []
val_accs = []

start_time = time.time()

for epoch in range(NUM_EPOCHS):
    print(f"\n{'='*60}")
    print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
    print(f"{'='*60}")
    
    # Train
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
    
    # Validate
    val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
    
    # Scheduler
    scheduler.step(val_loss)
    
    # Save history
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    
    print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), OUTPUT_DIR / 'best_model.pth')
        print(f"✅ Saved best model! (Val Acc: {val_acc:.2f}%)")
    
    # Save checkpoint every N epochs
    if (epoch + 1) % SAVE_CHECKPOINT_EVERY == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, OUTPUT_DIR / f'checkpoint_epoch_{epoch+1}.pth')
        print(f"💾 Saved checkpoint at epoch {epoch+1}")

elapsed_time = time.time() - start_time

print(f"\n{'='*60}")
print(f"Training Complete!")
print(f"Best Val Accuracy: {best_val_acc:.2f}%")
print(f"Total Time: {elapsed_time/3600:.2f} hours")
print(f"{'='*60}")

# ============================================================================
# Plot Training History
# ============================================================================

print("\nPlotting training history...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Loss
ax1.plot(train_losses, label='Train Loss')
ax1.plot(val_losses, label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training & Validation Loss')
ax1.legend()
ax1.grid(True)

# Accuracy
ax2.plot(train_accs, label='Train Acc')
ax2.plot(val_accs, label='Val Acc')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training & Validation Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'training_history.png', dpi=150, bbox_inches='tight')
print(f"✅ Saved: {OUTPUT_DIR / 'training_history.png'}")

# ============================================================================
# Evaluate on Test Set
# ============================================================================

print("\n" + "=" * 80)
print("EVALUATING ON TEST SET")
print("=" * 80)

# Load best model
model.load_state_dict(torch.load(OUTPUT_DIR / 'best_model.pth'))
model.eval()

# Test
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc='Testing'):
        images = images.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

# Classification report
print("\n" + "="*80)
print("CLASSIFICATION REPORT")
print("="*80)
print(classification_report(all_labels, all_preds, target_names=train_dataset.classes))

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(12, 10))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(len(train_dataset.classes))
plt.xticks(tick_marks, train_dataset.classes, rotation=45, ha='right')
plt.yticks(tick_marks, train_dataset.classes)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
print(f"\n✅ Saved: {OUTPUT_DIR / 'confusion_matrix.png'}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING SUMMARY")
print("=" * 80)
print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
print(f"Total Training Time: {elapsed_time/3600:.2f} hours")
print(f"\nModel saved to: {OUTPUT_DIR / 'best_model.pth'}")
print(f"Training history: {OUTPUT_DIR / 'training_history.png'}")
print(f"Confusion matrix: {OUTPUT_DIR / 'confusion_matrix.png'}")
print("=" * 80)
print("\n✅ DONE! Model is ready to use!")
print("\nNext steps:")
print("1. The model is already in models/best_model.pth")
print("2. Restart ML service: python server.py")
print("3. Test with real images!")
print("=" * 80)

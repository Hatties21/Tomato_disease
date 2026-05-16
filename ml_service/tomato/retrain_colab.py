"""
RETRAIN: Tomato Disease Model - Anti-Shortcut Learning
======================================================
Copy từng CELL vào Google Colab notebook và chạy tuần tự.

Khác biệt so với script cũ:
1. Background Augmentation - Random background thay thế để model không học nền
2. CutMix - Trộn vùng ảnh giữa các class, buộc model học đặc trưng cục bộ
3. RandomErasing - Xóa patch ngẫu nhiên, buộc model không phụ thuộc 1 vùng
4. Consistent Preprocessing - Train và Inference dùng cùng 1 pipeline
5. Gradient-weighted Class Activation test - Verify model focus đúng vùng bệnh
"""


# ============================================================================
# CELL 1: Setup & Check GPU
# ============================================================================
import torch
import os
import sys

print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing: {device}")


# ============================================================================
# CELL 2: Mount Google Drive
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')
print("Drive mounted!")


# ============================================================================
# CELL 3: Install dependencies
# ============================================================================
# !pip install -q torch torchvision torchaudio
# !pip install -q pillow opencv-python
# !pip install -q tqdm matplotlib seaborn
# !pip install -q scikit-learn pandas numpy
# !pip install -q albumentations  # Advanced augmentation library

print("Dependencies ready!")


# ============================================================================
# CELL 4: Download PlantVillage Dataset
# ============================================================================
# Option A: From Kaggle
# !pip install -q kaggle
# Upload kaggle.json first, then:
# !mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !kaggle datasets download -d arjuntejaswi/plant-village
# !unzip -q plant-village.zip -d data/raw

# Option B: From existing Google Drive backup
# import shutil
# shutil.copytree('/content/drive/MyDrive/your_dataset_path', 'data/raw')

print("Download dataset using Option A or B above, then continue.")


# ============================================================================
# CELL 5: Organize dataset into train/val/test (70/15/15)
# ============================================================================
import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)

# ===== EDIT THIS PATH to where your raw data is =====
RAW_DATA_DIR = 'data/raw'

# Class mapping: folder name patterns → standardized class names
CLASS_MAPPING = {
    'bacterial_spot': 'Bacterial_Spot',
    'early_blight': 'Early_Blight',
    'late_blight': 'Late_Blight',
    'leaf_mold': 'Leaf_Mold',
    'septoria': 'Septoria_Leaf_Spot',
    'spider': 'Spider_Mites',
    'target_spot': 'Target_Spot',
    'yellow': 'Yellow_Leaf_Curl_Virus',  # matches "yellow" + "curl"
    'mosaic': 'Mosaic_Virus',
    'healthy': 'Healthy',
}

# Scan for images
images_by_class = defaultdict(list)

for root, dirs, files in os.walk(RAW_DATA_DIR):
    for file in files:
        if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        
        dir_name = Path(root).name.lower()
        
        # Skip non-tomato folders
        if 'tomato' not in dir_name and 'tomato' not in Path(root).parent.name.lower():
            continue
        
        # Map to class
        matched_class = None
        for pattern, class_name in CLASS_MAPPING.items():
            if pattern in dir_name:
                # Special case: "yellow" should also have "curl" nearby
                if pattern == 'yellow' and 'curl' not in dir_name:
                    continue
                matched_class = class_name
                break
        
        if matched_class:
            images_by_class[matched_class].append(Path(root) / file)

# Print statistics
print("Found images:")
total = 0
for cls in sorted(images_by_class.keys()):
    count = len(images_by_class[cls])
    total += count
    print(f"  {cls}: {count}")
print(f"  TOTAL: {total}")

# Split and copy
OUTPUT_DIR = Path('data/organized')
for cls, images in images_by_class.items():
    random.shuffle(images)
    
    n = len(images)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    
    splits = {
        'train': images[:n_train],
        'val': images[n_train:n_train + n_val],
        'test': images[n_train + n_val:],
    }
    
    for split_name, split_images in splits.items():
        dest = OUTPUT_DIR / split_name / cls
        dest.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(split_images):
            shutil.copy2(src, dest / f"{cls}_{i:04d}{src.suffix}")

# Verify
for split in ['train', 'val', 'test']:
    split_path = OUTPUT_DIR / split
    count = sum(len(list((split_path / c).glob('*'))) for c in os.listdir(split_path))
    print(f"{split}: {count} images")

print("\nDataset organized!")


# ============================================================================
# CELL 6: Define Anti-Shortcut Augmentation Pipeline
# ============================================================================
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision import datasets, models
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
from PIL import Image, ImageFilter
import random

# -------------------------------------------------------
# KEY DIFFERENCE: Background-aware augmentation
# -------------------------------------------------------

class LeafBackgroundAugmentation:
    """
    Segments the leaf and replaces background with random textures.
    This forces the model to learn LEAF features, not background.
    """
    def __init__(self, p=0.5):
        self.p = p
        # Random background generators
        self.bg_generators = [
            self._solid_color_bg,
            self._gradient_bg,
            self._noise_bg,
            self._blur_bg,
        ]
    
    def __call__(self, img):
        if random.random() > self.p:
            return img
        
        img_array = np.array(img)
        
        # Create leaf mask using HSV thresholding
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Broad range to capture green + yellow/brown diseased areas
        mask_green = cv2.inRange(hsv, np.array([15, 20, 20]), np.array([95, 255, 255]))
        mask_brown = cv2.inRange(hsv, np.array([5, 20, 30]), np.array([20, 255, 255]))
        mask = cv2.bitwise_or(mask_green, mask_brown)
        
        # Clean up mask
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # If mask is too small (< 10% of image), skip augmentation
        if mask.sum() / (mask.shape[0] * mask.shape[1] * 255) < 0.10:
            return img
        
        # Generate random background
        bg_func = random.choice(self.bg_generators)
        bg = bg_func(img_array.shape)
        
        # Composite: leaf on new background
        mask_3ch = np.stack([mask, mask, mask], axis=-1) / 255.0
        result = (img_array * mask_3ch + bg * (1 - mask_3ch)).astype(np.uint8)
        
        return Image.fromarray(result)
    
    def _solid_color_bg(self, shape):
        color = [random.randint(0, 255) for _ in range(3)]
        return np.full(shape, color, dtype=np.uint8)
    
    def _gradient_bg(self, shape):
        h, w = shape[:2]
        c1 = np.array([random.randint(0, 255) for _ in range(3)])
        c2 = np.array([random.randint(0, 255) for _ in range(3)])
        gradient = np.linspace(0, 1, h).reshape(-1, 1, 1)
        bg = (c1 * (1 - gradient) + c2 * gradient).astype(np.uint8)
        return np.broadcast_to(bg, shape).copy()
    
    def _noise_bg(self, shape):
        return np.random.randint(0, 256, shape, dtype=np.uint8)
    
    def _blur_bg(self, shape):
        # Heavy gaussian noise then blur
        bg = np.random.randint(0, 256, shape, dtype=np.uint8)
        bg = cv2.GaussianBlur(bg, (31, 31), 0)
        return bg


class CutMixTransform:
    """
    CutMix: Cut a patch from one image and paste onto another.
    Forces model to learn local disease features, not global patterns.
    Applied at the batch level during training.
    """
    def __init__(self, alpha=1.0, p=0.3):
        self.alpha = alpha
        self.p = p
    
    def __call__(self, images, labels):
        if random.random() > self.p:
            return images, labels, labels, 1.0
        
        batch_size = images.size(0)
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Random permutation for mixing
        rand_index = torch.randperm(batch_size)
        
        # Random box
        _, _, h, w = images.shape
        cut_h = int(h * np.sqrt(1. - lam))
        cut_w = int(w * np.sqrt(1. - lam))
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        
        # Apply CutMix
        images[:, :, y1:y2, x1:x2] = images[rand_index, :, y1:y2, x1:x2]
        
        # Adjust lambda
        lam = 1 - ((x2 - x1) * (y2 - y1) / (h * w))
        
        return images, labels, labels[rand_index], lam


# -------------------------------------------------------
# Transforms - CONSISTENT between train and inference
# -------------------------------------------------------

# Base: Resize(256) → CenterCrop(224) → Normalize(ImageNet)
# This is IDENTICAL to what inference uses in preprocessing.py

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    # Step 1: Background augmentation (BEFORE standard transforms)
    LeafBackgroundAugmentation(p=0.5),
    
    # Step 2: Standard augmentation (operates on PIL images)
    transforms.Resize(256),
    transforms.RandomCrop(224),  # RandomCrop instead of CenterCrop for training
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
    transforms.RandomGrayscale(p=0.05),
    
    # Step 3: To tensor + normalize (same as inference)
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    
    # Step 4: RandomErasing (operates on tensors, must be AFTER ToTensor)
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

# Validation/Test: EXACTLY the same as inference pipeline
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

print("Augmentation pipeline defined!")
print("\nKey anti-shortcut techniques:")
print("  1. LeafBackgroundAugmentation (p=0.5) - Random background replacement")
print("  2. RandomErasing (p=0.2) - Random patch erasure")
print("  3. CutMix (p=0.3) - Cross-image patch mixing")
print("  4. Aggressive color jitter - Handle real-world lighting")


# ============================================================================
# CELL 7: Create Dataloaders
# ============================================================================

DATA_DIR = Path('data/organized')
BATCH_SIZE = 32

train_dataset = datasets.ImageFolder(str(DATA_DIR / 'train'), transform=train_transform)
val_dataset = datasets.ImageFolder(str(DATA_DIR / 'val'), transform=val_transform)
test_dataset = datasets.ImageFolder(str(DATA_DIR / 'test'), transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=2, pin_memory=True)

# IMPORTANT: Print class order to verify it matches DISEASE_CLASSES
class_names = train_dataset.classes
print(f"\nClass order (from ImageFolder):")
for i, name in enumerate(class_names):
    print(f"  {i}: {name}")

assert len(class_names) == 10, f"Expected 10 classes, got {len(class_names)}"
print(f"\n✅ {len(class_names)} classes found")
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")


# ============================================================================
# CELL 8: Create Model (DenseNet121 - no wrapper, direct save)
# ============================================================================
import torchvision.models as models

NUM_CLASSES = 10

# Load pretrained DenseNet121
model = models.densenet121(weights='IMAGENET1K_V1')

# Replace classifier head
num_features = model.classifier.in_features
model.classifier = nn.Linear(num_features, NUM_CLASSES)

model = model.to(device)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_params:,}")
print(f"Trainable: {trainable_params:,}")

# IMPORTANT: Save model.state_dict() directly (NO wrapper class)
# This ensures classifier.py can load it without prefix stripping
print("\n✅ Model created WITHOUT wrapper - state_dict will be clean")


# ============================================================================
# CELL 9: Training with CutMix
# ============================================================================
import torch.optim as optim
from tqdm import tqdm
import time

# Hyperparameters
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 12

# Optimizer: AdamW (better weight decay handling than Adam)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# Scheduler: Cosine annealing (smooth LR decay, better than StepLR)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

# Loss
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing reduces overconfidence

# CutMix
cutmix = CutMixTransform(alpha=1.0, p=0.3)

# Training state
best_val_acc = 0.0
patience_counter = 0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

start_time = time.time()

for epoch in range(NUM_EPOCHS):
    # ---- Train ----
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Apply CutMix at batch level
        images_mixed, labels_a, labels_b, lam = cutmix(images, labels)
        
        optimizer.zero_grad()
        outputs = model(images_mixed)
        
        # CutMix loss: weighted combination of two labels
        loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()  # Evaluate on original labels
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.*train_correct/train_total:.1f}%")
    
    train_loss /= len(train_loader)
    train_acc = 100. * train_correct / train_total
    
    # ---- Validate ----
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    
    val_loss /= len(val_loader)
    val_acc = 100. * val_correct / val_total
    
    scheduler.step()
    
    # Save history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"\nEpoch {epoch+1}: Train {train_acc:.2f}% | Val {val_acc:.2f}% | LR {scheduler.get_last_lr()[0]:.6f}")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        # Save state_dict directly (NO wrapper prefix)
        torch.save(model.state_dict(), 'models/best_model.pth')
        print(f"  ✅ Best model saved! Val Acc: {val_acc:.2f}%")
        patience_counter = 0
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= PATIENCE:
        print(f"\n⚠️  Early stopping at epoch {epoch+1}")
        break
    
    # Checkpoint every 10 epochs
    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), f'models/checkpoint_epoch_{epoch+1}.pth')

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"Training complete! Best Val Acc: {best_val_acc:.2f}%")
print(f"Time: {elapsed/3600:.2f} hours")
print(f"{'='*60}")


# ============================================================================
# CELL 10: Evaluate on Test Set
# ============================================================================
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load best model
model.load_state_dict(torch.load('models/best_model.pth'))
model.eval()

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

all_probs = np.array(all_probs)

# Print results
print("\n" + "="*60)
print("TEST SET RESULTS")
print("="*60)
print(classification_report(all_labels, all_preds, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix (Retrained Model)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================================================
# CELL 11: Verify Model Focus (Grad-CAM sanity check)
# ============================================================================
import torch.nn.functional as F

def quick_gradcam(model, image_tensor, target_class=None):
    """Quick Grad-CAM to verify model focuses on leaf, not background"""
    model.eval()
    
    # Hook into last denseblock
    activations = {}
    gradients = {}
    
    def fwd_hook(m, i, o):
        activations['value'] = o.detach()
    def bwd_hook(m, gi, go):
        gradients['value'] = go[0].detach()
    
    # Target: features.denseblock4
    target_layer = model.features.denseblock4
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    
    # Forward
    image_tensor.requires_grad_(True)
    output = model(image_tensor)
    
    if target_class is None:
        target_class = output.argmax(dim=1).item()
    
    # Backward
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0][target_class] = 1
    output.backward(gradient=one_hot)
    
    # Compute CAM
    acts = activations['value']
    grads = gradients['value']
    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * acts, dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = cam.squeeze().cpu().numpy()
    
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    
    h1.remove()
    h2.remove()
    
    return cam, target_class


def verify_model_focus(model, test_dataset, num_samples=8):
    """Check if model focuses on leaf regions instead of background"""
    print("\n" + "="*60)
    print("MODEL FOCUS VERIFICATION")
    print("="*60)
    
    leaf_focus_scores = []
    
    fig, axes = plt.subplots(2, num_samples, figsize=(4*num_samples, 8))
    
    indices = random.sample(range(len(test_dataset)), min(num_samples, len(test_dataset)))
    
    for col, idx in enumerate(indices):
        image, label = test_dataset[idx]
        image_tensor = image.unsqueeze(0).to(device)
        
        # Get Grad-CAM
        cam, pred_class = quick_gradcam(model, image_tensor)
        
        # Resize CAM to image size
        cam_resized = cv2.resize(cam, (224, 224))
        
        # Denormalize image for display
        img_display = image.permute(1, 2, 0).numpy()
        img_display = img_display * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        img_display = np.clip(img_display, 0, 1)
        
        # Create simple leaf mask
        img_uint8 = (img_display * 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
        mask_green = cv2.inRange(hsv, np.array([15, 20, 20]), np.array([95, 255, 255]))
        mask_brown = cv2.inRange(hsv, np.array([5, 20, 30]), np.array([20, 255, 255]))
        leaf_mask = cv2.bitwise_or(mask_green, mask_brown) / 255.0
        
        # Calculate leaf focus percentage
        total_act = cam_resized.sum()
        leaf_act = (cam_resized * leaf_mask).sum()
        leaf_pct = (leaf_act / total_act * 100) if total_act > 0 else 0
        leaf_focus_scores.append(leaf_pct)
        
        # Plot
        axes[0, col].imshow(img_display)
        axes[0, col].set_title(f"True: {class_names[label]}\nPred: {class_names[pred_class]}", fontsize=8)
        axes[0, col].axis('off')
        
        axes[1, col].imshow(img_display)
        axes[1, col].imshow(cam_resized, cmap='jet', alpha=0.5)
        color = 'green' if leaf_pct > 60 else 'red'
        axes[1, col].set_title(f"Leaf focus: {leaf_pct:.0f}%", fontsize=8, color=color)
        axes[1, col].axis('off')
    
    plt.suptitle("Model Focus Verification (Grad-CAM)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/focus_verification.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    avg_focus = np.mean(leaf_focus_scores)
    print(f"\nAverage leaf focus: {avg_focus:.1f}%")
    
    if avg_focus > 60:
        print("✅ GOOD - Model primarily focuses on leaf regions!")
    elif avg_focus > 40:
        print("⚠️  WARNING - Model focus is split between leaf and background")
    else:
        print("❌ PROBLEM - Model focuses too much on background!")
    
    return avg_focus

avg_focus = verify_model_focus(model, test_dataset)


# ============================================================================
# CELL 12: Plot Training History
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(history['train_loss'], label='Train')
ax1.plot(history['val_loss'], label='Val')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Loss')
ax1.legend()
ax1.grid(True)

ax2.plot(history['train_acc'], label='Train')
ax2.plot(history['val_acc'], label='Val')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('outputs/training_history.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================================================
# CELL 13: Save Class Mapping & Backup to Drive
# ============================================================================
import json

# Save class mapping for verification during inference
class_mapping = {
    "class_names": class_names,
    "class_to_idx": train_dataset.class_to_idx,
    "idx_to_class": {str(v): k for k, v in train_dataset.class_to_idx.items()},
    "training_info": {
        "dataset": "PlantVillage (organized)",
        "augmentation": "anti-shortcut (bg_replace + cutmix + random_erasing + label_smoothing)",
        "epochs_trained": len(history['train_loss']),
        "best_val_acc": best_val_acc,
        "avg_leaf_focus": float(avg_focus),
    }
}

with open('models/class_mapping.json', 'w') as f:
    json.dump(class_mapping, f, indent=2)

# Backup to Google Drive
backup_dir = '/content/drive/MyDrive/tomato_disease_retrained'
os.makedirs(backup_dir, exist_ok=True)

import shutil
for f in ['models/best_model.pth', 'models/class_mapping.json',
          'outputs/training_history.png', 'outputs/confusion_matrix.png',
          'outputs/focus_verification.png']:
    if os.path.exists(f):
        shutil.copy(f, backup_dir)

print(f"✅ All files backed up to: {backup_dir}")
print(f"\nFiles to download and copy to your project:")
print(f"  models/best_model.pth → ml_service/tomato/models/best_model.pth")
print(f"  models/class_mapping.json → ml_service/tomato/models/class_mapping.json")


# ============================================================================
# CELL 14: Download model (optional)
# ============================================================================
from google.colab import files

files.download('models/best_model.pth')
files.download('models/class_mapping.json')

print("✅ Download complete! Copy best_model.pth to ml_service/tomato/models/")

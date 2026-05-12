"""
Automatic Retraining with Feedback Data

This script:
1. Loads feedback data
2. Combines with original training data
3. Retrains model
4. Evaluates improvement
5. Deploys new model if better
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms, models
from tqdm import tqdm
from pathlib import Path
import shutil
from datetime import datetime

from feedback_system import get_feedback_system
from classifier import TomatoDiseaseClassifier
import config

# Config
ORIGINAL_DATASET = Path("data/side_prepared")
CURRENT_MODEL = Path("models/best_model.pth")
BACKUP_DIR = Path("models/backups")
NUM_EPOCHS = 10  # Fine-tuning epochs
LEARNING_RATE = 0.0001  # Lower LR for fine-tuning
DEVICE = config.get_device()

def retrain_with_feedback():
    """
    Retrain model with feedback data
    """
    print("=" * 80)
    print("AUTOMATIC RETRAINING WITH FEEDBACK")
    print("=" * 80)
    
    # Step 1: Get feedback system
    feedback_system = get_feedback_system()
    stats = feedback_system.get_feedback_stats()
    
    print(f"\n📊 Feedback Statistics:")
    print(f"   Total feedback: {stats['total_feedback']}")
    print(f"   Unused feedback: {stats['unused_feedback']}")
    print(f"   Ready for retrain: {stats['ready_for_retrain']}")
    
    if not stats['ready_for_retrain']:
        print(f"\n⚠️  Not enough feedback data yet.")
        print(f"   Need {config.RETRAIN_THRESHOLD - stats['unused_feedback']} more samples")
        return
    
    # Step 2: Prepare feedback dataset
    print(f"\n📦 Preparing feedback dataset...")
    feedback_dataset_dir = feedback_system.prepare_retrain_dataset()
    
    if not feedback_dataset_dir:
        print("❌ Failed to prepare feedback dataset")
        return
    
    # Step 3: Backup current model
    print(f"\n💾 Backing up current model...")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"model_backup_{timestamp}.pth"
    shutil.copy2(CURRENT_MODEL, backup_path)
    print(f"   Backed up to: {backup_path}")
    
    # Step 4: Evaluate current model
    print(f"\n📈 Evaluating current model...")
    current_classifier = TomatoDiseaseClassifier(model_path=CURRENT_MODEL)
    
    # Load test set
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder(ORIGINAL_DATASET / 'test', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    old_accuracy = evaluate_model(current_classifier.model, test_loader, DEVICE)
    print(f"   Current model accuracy: {old_accuracy:.2f}%")
    
    # Step 5: Create combined dataset
    print(f"\n🔄 Creating combined dataset...")
    
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Original training data
    original_train = datasets.ImageFolder(ORIGINAL_DATASET / 'train', transform=train_transform)
    
    # Feedback data
    feedback_train = datasets.ImageFolder(feedback_dataset_dir, transform=train_transform)
    
    # Combine datasets
    combined_train = ConcatDataset([original_train, feedback_train])
    
    print(f"   Original training: {len(original_train)} images")
    print(f"   Feedback data: {len(feedback_train)} images")
    print(f"   Combined: {len(combined_train)} images")
    
    # Create data loaders
    train_loader = DataLoader(combined_train, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(
        datasets.ImageFolder(ORIGINAL_DATASET / 'val', transform=test_transform),
        batch_size=32, shuffle=False, num_workers=0
    )
    
    # Step 6: Fine-tune model
    print(f"\n🏋️  Fine-tuning model...")
    print(f"   Epochs: {NUM_EPOCHS}")
    print(f"   Learning Rate: {LEARNING_RATE}")
    
    # Load current model
    model = models.densenet121(pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, config.NUM_CLASSES)
    model.load_state_dict(torch.load(CURRENT_MODEL, map_location=DEVICE))
    model = model.to(DEVICE)
    
    # Optimizer and loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    best_val_acc = 0.0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            new_model_path = Path("models/retrained_model.pth")
            torch.save(model.state_dict(), new_model_path)
            print(f"✅ Saved best retrained model! (Val Acc: {val_acc:.2f}%)")
    
    # Step 7: Evaluate new model
    print(f"\n📊 Evaluating retrained model...")
    new_accuracy = evaluate_model(model, test_loader, DEVICE)
    print(f"   New model accuracy: {new_accuracy:.2f}%")
    
    improvement = new_accuracy - old_accuracy
    print(f"\n{'='*60}")
    print(f"IMPROVEMENT: {improvement:+.2f}%")
    print(f"{'='*60}")
    
    # Step 8: Deploy if better
    if improvement > 0:
        print(f"\n✅ New model is better! Deploying...")
        
        # Replace current model
        shutil.copy2("models/retrained_model.pth", CURRENT_MODEL)
        print(f"   Deployed to: {CURRENT_MODEL}")
        
        # Mark feedback as used
        conn = feedback_system.db_path
        # Get all unused feedback IDs
        import sqlite3
        conn = sqlite3.connect(feedback_system.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM feedback WHERE used_in_retrain = 0")
        feedback_ids = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        feedback_system.mark_feedback_used(feedback_ids)
        
        # Log retrain
        feedback_system.log_retrain(
            num_samples=len(feedback_train),
            old_model_path=str(backup_path),
            new_model_path=str(CURRENT_MODEL),
            old_accuracy=old_accuracy,
            new_accuracy=new_accuracy
        )
        
        print(f"\n🎉 Retraining completed successfully!")
        print(f"   Old accuracy: {old_accuracy:.2f}%")
        print(f"   New accuracy: {new_accuracy:.2f}%")
        print(f"   Improvement: {improvement:+.2f}%")
        
    else:
        print(f"\n⚠️  New model is not better. Keeping current model.")
        print(f"   Current: {old_accuracy:.2f}%")
        print(f"   New: {new_accuracy:.2f}%")
        print(f"   Difference: {improvement:+.2f}%")
    
    print("=" * 80)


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


def evaluate_model(model, loader, device):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Evaluating'):
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels.cpu()).sum().item()
    
    return 100. * correct / total


if __name__ == "__main__":
    retrain_with_feedback()

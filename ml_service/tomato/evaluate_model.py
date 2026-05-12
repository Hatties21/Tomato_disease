"""
Evaluate Trained Model on Test Set

This script evaluates the trained model on the test set and provides:
1. Overall accuracy
2. Per-class accuracy
3. Confusion matrix analysis
4. Comparison with training/validation accuracy
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json

# Configuration
MODEL_PATH = Path("models/best_model.pth")
TEST_DATA_PATH = Path("data/side_prepared/test")
NUM_CLASSES = 10
BATCH_SIZE = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class names
CLASS_NAMES = [
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

def load_model(model_path):
    """Load trained model"""
    print(f"Loading model from {model_path}...")
    
    # Create model architecture
    model = models.densenet121(pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    print(f"✅ Model loaded successfully")
    return model

def load_test_data():
    """Load test dataset"""
    print(f"\nLoading test data from {TEST_DATA_PATH}...")
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder(TEST_DATA_PATH, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"✅ Test data loaded: {len(test_dataset)} images")
    return test_loader, test_dataset

def evaluate(model, test_loader):
    """Evaluate model on test set"""
    print(f"\n{'='*80}")
    print("EVALUATING MODEL ON TEST SET")
    print(f"{'='*80}")
    
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_confidences = []
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating'):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # Forward pass
            outputs = model(images)
            
            # Get predictions
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted = probabilities.max(1)
            
            # Store results
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
            
            # Calculate accuracy
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    # Overall accuracy
    accuracy = 100. * correct / total
    
    return accuracy, all_predictions, all_labels, all_confidences

def calculate_per_class_accuracy(predictions, labels, class_names):
    """Calculate per-class accuracy"""
    print(f"\n{'='*80}")
    print("PER-CLASS ACCURACY")
    print(f"{'='*80}")
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    per_class_acc = {}
    
    for i, class_name in enumerate(class_names):
        # Get indices for this class
        class_indices = labels == i
        
        if class_indices.sum() == 0:
            continue
        
        # Calculate accuracy for this class
        class_correct = (predictions[class_indices] == labels[class_indices]).sum()
        class_total = class_indices.sum()
        class_acc = 100. * class_correct / class_total
        
        per_class_acc[class_name] = {
            'accuracy': float(class_acc),
            'correct': int(class_correct),
            'total': int(class_total)
        }
        
        # Print
        print(f"{class_name:50s} | {class_acc:6.2f}% ({class_correct}/{class_total})")
    
    return per_class_acc

def calculate_confusion_pairs(predictions, labels, class_names):
    """Find most confused class pairs"""
    print(f"\n{'='*80}")
    print("MOST CONFUSED CLASS PAIRS")
    print(f"{'='*80}")
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    confusion_pairs = []
    
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i == j:
                continue
            
            # Count misclassifications from i to j
            count = ((labels == i) & (predictions == j)).sum()
            
            if count > 0:
                confusion_pairs.append({
                    'true_class': class_names[i],
                    'predicted_class': class_names[j],
                    'count': int(count)
                })
    
    # Sort by count
    confusion_pairs.sort(key=lambda x: x['count'], reverse=True)
    
    # Print top 10
    print("\nTop 10 Most Confused Pairs:")
    for i, pair in enumerate(confusion_pairs[:10], 1):
        print(f"{i:2d}. {pair['true_class']:40s} → {pair['predicted_class']:40s} : {pair['count']} times")
    
    return confusion_pairs

def analyze_confidence(confidences, predictions, labels):
    """Analyze confidence distribution"""
    print(f"\n{'='*80}")
    print("CONFIDENCE ANALYSIS")
    print(f"{'='*80}")
    
    confidences = np.array(confidences)
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    # Overall confidence
    avg_confidence = confidences.mean() * 100
    print(f"\nAverage confidence: {avg_confidence:.2f}%")
    
    # Confidence for correct predictions
    correct_mask = predictions == labels
    correct_confidences = confidences[correct_mask]
    avg_correct_conf = correct_confidences.mean() * 100 if len(correct_confidences) > 0 else 0
    print(f"Average confidence (correct): {avg_correct_conf:.2f}%")
    
    # Confidence for incorrect predictions
    incorrect_confidences = confidences[~correct_mask]
    avg_incorrect_conf = incorrect_confidences.mean() * 100 if len(incorrect_confidences) > 0 else 0
    print(f"Average confidence (incorrect): {avg_incorrect_conf:.2f}%")
    
    # Confidence distribution
    print(f"\nConfidence Distribution:")
    bins = [0, 50, 60, 70, 80, 90, 100]
    for i in range(len(bins)-1):
        count = ((confidences * 100 >= bins[i]) & (confidences * 100 < bins[i+1])).sum()
        percentage = 100. * count / len(confidences)
        print(f"  {bins[i]:3d}% - {bins[i+1]:3d}%: {count:4d} samples ({percentage:5.2f}%)")
    
    return {
        'avg_confidence': float(avg_confidence),
        'avg_correct_confidence': float(avg_correct_conf),
        'avg_incorrect_confidence': float(avg_incorrect_conf)
    }

def save_results(results, output_path='models/evaluation_results.json'):
    """Save evaluation results to JSON"""
    print(f"\n{'='*80}")
    print("SAVING RESULTS")
    print(f"{'='*80}")
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Results saved to {output_path}")

def main():
    """Main evaluation function"""
    print("=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)
    
    # Load model
    model = load_model(MODEL_PATH)
    
    # Load test data
    test_loader, test_dataset = load_test_data()
    
    # Evaluate
    accuracy, predictions, labels, confidences = evaluate(model, test_loader)
    
    # Print overall accuracy
    print(f"\n{'='*80}")
    print("OVERALL RESULTS")
    print(f"{'='*80}")
    print(f"\n🎯 Test Accuracy: {accuracy:.2f}%")
    print(f"   Correct: {sum(np.array(predictions) == np.array(labels))}/{len(labels)}")
    
    # Per-class accuracy
    per_class_acc = calculate_per_class_accuracy(predictions, labels, CLASS_NAMES)
    
    # Confusion pairs
    confusion_pairs = calculate_confusion_pairs(predictions, labels, CLASS_NAMES)
    
    # Confidence analysis
    confidence_stats = analyze_confidence(confidences, predictions, labels)
    
    # Save results
    results = {
        'overall_accuracy': float(accuracy),
        'total_samples': len(labels),
        'correct_predictions': int(sum(np.array(predictions) == np.array(labels))),
        'per_class_accuracy': per_class_acc,
        'confusion_pairs': confusion_pairs[:20],  # Top 20
        'confidence_stats': confidence_stats
    }
    
    save_results(results)
    
    # Final summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"\n✅ Model evaluation completed!")
    print(f"\n📊 Key Metrics:")
    print(f"   Test Accuracy: {accuracy:.2f}%")
    print(f"   Average Confidence: {confidence_stats['avg_confidence']:.2f}%")
    print(f"   Correct Predictions Confidence: {confidence_stats['avg_correct_confidence']:.2f}%")
    print(f"   Incorrect Predictions Confidence: {confidence_stats['avg_incorrect_confidence']:.2f}%")
    
    # Recommendation
    print(f"\n💡 Recommendation:")
    if accuracy >= 90:
        print(f"   ✅ EXCELLENT! Deploy this model to production.")
    elif accuracy >= 85:
        print(f"   ⚠️  GOOD. Consider deploying, but monitor performance.")
    elif accuracy >= 80:
        print(f"   ⚠️  ACCEPTABLE. May need improvement before production.")
    else:
        print(f"   ❌ NEEDS IMPROVEMENT. Do not deploy yet.")
    
    print(f"\n{'='*80}")

if __name__ == "__main__":
    main()

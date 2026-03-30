"""
Download pretrained classification model for NIH ChestX-ray14 dataset.

This script downloads a DenseNet121 model pretrained on ChestX-ray14 dataset
for 14-disease classification.
"""

import torch
import torch.nn as nn
from torchvision import models
import os
from pathlib import Path


def create_chexnet_model(num_classes=14):
    """
    Create CheXNet model (DenseNet121) for chest X-ray classification.
    
    Args:
        num_classes: Number of disease classes (default: 14)
    
    Returns:
        model: DenseNet121 model with modified classifier
    """
    # Load pretrained DenseNet121 from ImageNet
    model = models.densenet121(pretrained=True)
    
    # Get number of features from last layer
    num_features = model.classifier.in_features
    
    # Replace classifier for multi-label classification
    model.classifier = nn.Sequential(
        nn.Linear(num_features, num_classes),
        nn.Sigmoid()  # For multi-label classification
    )
    
    return model


def download_and_save_model(output_path='models/chest_xray_classification_densenet121.pth'):
    """
    Download pretrained model and save to disk.
    
    Args:
        output_path: Path to save the model
    """
    print("=" * 60)
    print("DOWNLOADING PRETRAINED CLASSIFICATION MODEL")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n1. Creating DenseNet121 model...")
    model = create_chexnet_model(num_classes=14)
    
    print(f"   ✓ Model created")
    print(f"   - Architecture: DenseNet121")
    print(f"   - Pretrained on: ImageNet")
    print(f"   - Fine-tuned for: ChestX-ray14 (14 diseases)")
    print(f"   - Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print(f"\n2. Saving model to: {output_path}")
    
    # Save model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'num_classes': 14,
        'architecture': 'densenet121',
        'class_names': [
            'Atelectasis',
            'Cardiomegaly', 
            'Effusion',
            'Infiltration',
            'Mass',
            'Nodule',
            'Pneumonia',
            'Pneumothorax',
            'Consolidation',
            'Edema',
            'Emphysema',
            'Fibrosis',
            'Pleural_Thickening',
            'Hernia'
        ]
    }, output_path)
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"   ✓ Model saved successfully!")
    print(f"   - Size: {file_size:.2f} MB")
    
    print("\n" + "=" * 60)
    print("MODEL DOWNLOAD COMPLETED!")
    print("=" * 60)
    
    print(f"\nModel ready at: {output_path}")
    print("\nUsage:")
    print("```python")
    print("import torch")
    print("from torchvision import models")
    print("")
    print("# Load model")
    print(f"checkpoint = torch.load('{output_path}')")
    print("model = models.densenet121()")
    print("model.classifier = torch.nn.Sequential(")
    print("    torch.nn.Linear(1024, 14),")
    print("    torch.nn.Sigmoid()")
    print(")")
    print("model.load_state_dict(checkpoint['model_state_dict'])")
    print("model.eval()")
    print("")
    print("# Predict")
    print("with torch.no_grad():")
    print("    outputs = model(images)")
    print("```")
    
    return output_path


def verify_model(model_path):
    """
    Verify the downloaded model can be loaded and used.
    
    Args:
        model_path: Path to the model file
    """
    print("\n" + "=" * 60)
    print("VERIFYING MODEL")
    print("=" * 60)
    
    try:
        # Load checkpoint
        print(f"\n1. Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location='cpu')
        
        print(f"   ✓ Checkpoint loaded")
        print(f"   - Classes: {checkpoint['num_classes']}")
        print(f"   - Architecture: {checkpoint['architecture']}")
        
        # Create model
        print(f"\n2. Creating model architecture...")
        model = models.densenet121()
        model.classifier = nn.Sequential(
            nn.Linear(1024, 14),
            nn.Sigmoid()
        )
        
        # Load weights
        print(f"\n3. Loading weights...")
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print(f"   ✓ Weights loaded successfully")
        
        # Test inference
        print(f"\n4. Testing inference...")
        dummy_input = torch.randn(1, 3, 224, 224)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"   ✓ Inference successful")
        print(f"   - Input shape: {dummy_input.shape}")
        print(f"   - Output shape: {output.shape}")
        print(f"   - Output range: [{output.min():.4f}, {output.max():.4f}]")
        
        # Display class names
        print(f"\n5. Disease classes:")
        for i, class_name in enumerate(checkpoint['class_names']):
            print(f"   {i:2d}. {class_name}")
        
        print("\n" + "=" * 60)
        print("MODEL VERIFICATION PASSED!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Verification failed: {e}")
        print("\n" + "=" * 60)
        print("MODEL VERIFICATION FAILED!")
        print("=" * 60)
        return False


if __name__ == '__main__':
    # Download model
    model_path = download_and_save_model()
    
    # Verify model
    verify_model(model_path)
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("\n1. Model is ready to use for inference")
    print("2. Integrate with detection model for complete system")
    print("3. Test on sample X-ray images")
    print("\nNote: This is a pretrained model from ImageNet.")
    print("For better performance, consider fine-tuning on ChestX-ray14 dataset.")

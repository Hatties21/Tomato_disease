"""
Data Preprocessing Pipeline for Tomato Disease Detection

This module provides preprocessing functions for training and inference:
- Image loading and validation
- Resize and center crop
- RGB conversion
- ImageNet normalization
- Data augmentation (for training)
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

from config import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    AUGMENTATION_CONFIG
)


# ============================================================================
# Preprocessing Transforms
# ============================================================================

def get_train_transforms():
    """
    Get preprocessing transforms for training
    
    Includes data augmentation:
    - Random horizontal flip
    - Random rotation
    - Color jitter
    - Random resized crop
    - Resize to 256x256
    - Center crop to 224x224
    - Convert to tensor
    - ImageNet normalization
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    transform_list = []
    
    # Random resized crop
    if AUGMENTATION_CONFIG.get('random_crop_scale'):
        transform_list.append(
            transforms.RandomResizedCrop(
                IMAGE_SIZE,
                scale=AUGMENTATION_CONFIG['random_crop_scale'],
                ratio=AUGMENTATION_CONFIG.get('random_crop_ratio', (0.9, 1.1))
            )
        )
    else:
        # Standard resize and crop
        transform_list.extend([
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE)
        ])
    
    # Random horizontal flip
    if AUGMENTATION_CONFIG.get('random_horizontal_flip'):
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    
    # Random rotation
    if AUGMENTATION_CONFIG.get('random_rotation_degrees'):
        transform_list.append(
            transforms.RandomRotation(
                degrees=AUGMENTATION_CONFIG['random_rotation_degrees']
            )
        )
    
    # Color jitter
    if AUGMENTATION_CONFIG.get('color_jitter'):
        jitter_params = AUGMENTATION_CONFIG['color_jitter']
        transform_list.append(
            transforms.ColorJitter(
                brightness=jitter_params.get('brightness', 0),
                contrast=jitter_params.get('contrast', 0),
                saturation=jitter_params.get('saturation', 0),
                hue=jitter_params.get('hue', 0)
            )
        )
    
    # Convert to tensor and normalize
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    return transforms.Compose(transform_list)


def get_val_transforms():
    """
    Get preprocessing transforms for validation/test
    
    No data augmentation:
    - Resize to 256x256
    - Center crop to 224x224
    - Convert to tensor
    - ImageNet normalization
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def get_inference_transforms():
    """
    Get preprocessing transforms for inference
    
    Same as validation transforms
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    return get_val_transforms()


# ============================================================================
# Image Loading and Preprocessing
# ============================================================================

def load_and_preprocess_image(image_path, transform=None):
    """
    Load and preprocess an image for inference
    
    Args:
        image_path: Path to image file
        transform: Optional transform to apply (default: inference transforms)
        
    Returns:
        torch.Tensor: Preprocessed image tensor (1, 3, 224, 224)
        
    Raises:
        FileNotFoundError: If image file not found
        ValueError: If image cannot be loaded or converted
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Convert to RGB (handle grayscale and RGBA)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transforms
        if transform is None:
            transform = get_inference_transforms()
        
        image_tensor = transform(image)
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    except Exception as e:
        raise ValueError(f"Failed to load and preprocess image: {str(e)}")


def preprocess_batch(images, transform=None):
    """
    Preprocess a batch of images
    
    Args:
        images: List of PIL Images or image paths
        transform: Optional transform to apply
        
    Returns:
        torch.Tensor: Batch of preprocessed images (N, 3, 224, 224)
    """
    if transform is None:
        transform = get_inference_transforms()
    
    batch = []
    
    for image in images:
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image)
        
        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transforms
        image_tensor = transform(image)
        batch.append(image_tensor)
    
    # Stack into batch
    return torch.stack(batch)


# ============================================================================
# Denormalization (for visualization)
# ============================================================================

def denormalize_image(tensor, mean=None, std=None):
    """
    Denormalize an image tensor for visualization
    
    Args:
        tensor: Normalized image tensor (C, H, W) or (N, C, H, W)
        mean: Mean values used for normalization (default: ImageNet mean)
        std: Std values used for normalization (default: ImageNet std)
        
    Returns:
        torch.Tensor: Denormalized image tensor
    """
    if mean is None:
        mean = IMAGENET_MEAN
    if std is None:
        std = IMAGENET_STD
    
    # Convert to tensors
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    # Handle batch dimension
    if tensor.dim() == 4:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    
    # Denormalize
    denormalized = tensor * std + mean
    
    # Clip to [0, 1]
    denormalized = torch.clamp(denormalized, 0, 1)
    
    return denormalized


def tensor_to_numpy(tensor):
    """
    Convert image tensor to numpy array for visualization
    
    Args:
        tensor: Image tensor (C, H, W) or (N, C, H, W)
        
    Returns:
        np.ndarray: Image array (H, W, C) or (N, H, W, C)
    """
    # Remove batch dimension if present
    if tensor.dim() == 4 and tensor.size(0) == 1:
        tensor = tensor.squeeze(0)
    
    # Convert to numpy
    if tensor.dim() == 3:
        # (C, H, W) -> (H, W, C)
        array = tensor.permute(1, 2, 0).cpu().numpy()
    else:
        # (N, C, H, W) -> (N, H, W, C)
        array = tensor.permute(0, 2, 3, 1).cpu().numpy()
    
    # Convert to uint8
    array = (array * 255).astype(np.uint8)
    
    return array


def numpy_to_tensor(array):
    """
    Convert numpy array to image tensor
    
    Args:
        array: Image array (H, W, C) or (N, H, W, C)
        
    Returns:
        torch.Tensor: Image tensor (C, H, W) or (N, C, H, W)
    """
    # Normalize to [0, 1]
    array = array.astype(np.float32) / 255.0
    
    # Convert to tensor
    tensor = torch.from_numpy(array)
    
    # Permute dimensions
    if tensor.dim() == 3:
        # (H, W, C) -> (C, H, W)
        tensor = tensor.permute(2, 0, 1)
    else:
        # (N, H, W, C) -> (N, C, H, W)
        tensor = tensor.permute(0, 3, 1, 2)
    
    return tensor


# ============================================================================
# Utility Functions
# ============================================================================

def get_image_stats(image_path):
    """
    Get statistics of an image
    
    Args:
        image_path: Path to image file
        
    Returns:
        dict: Image statistics (width, height, mode, format, size_bytes)
    """
    image = Image.open(image_path)
    
    return {
        'width': image.width,
        'height': image.height,
        'mode': image.mode,
        'format': image.format,
        'size_bytes': image_path.stat().st_size if hasattr(image_path, 'stat') else None
    }


def visualize_augmentation(image_path, num_samples=5):
    """
    Visualize data augmentation by generating multiple augmented versions
    
    Args:
        image_path: Path to image file
        num_samples: Number of augmented samples to generate
        
    Returns:
        list: List of augmented image tensors
    """
    transform = get_train_transforms()
    
    image = Image.open(image_path)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    augmented_images = []
    for _ in range(num_samples):
        augmented = transform(image)
        augmented_images.append(augmented)
    
    return augmented_images


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Preprocessing Pipeline - Test")
    print("=" * 80)
    
    # Test transforms
    print("\nTrain transforms:")
    print(get_train_transforms())
    
    print("\nValidation transforms:")
    print(get_val_transforms())
    
    print("\nInference transforms:")
    print(get_inference_transforms())
    
    print("\n✅ Preprocessing pipeline loaded successfully!")

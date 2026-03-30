"""
Data Augmentation for Chest X-ray Images

This module provides augmentation functions for training the lung disease detection model.
Augmentations are designed specifically for medical imaging to preserve diagnostic features.

Augmentation Strategy:
- Geometric: rotation, horizontal flip (NOT vertical - anatomically incorrect)
- Intensity: brightness, contrast adjustment
- Noise: Gaussian noise (simulates poor image quality)
- CLAHE: Contrast enhancement (preprocessing step)
"""

import os
import sys
import numpy as np
import cv2
from typing import Tuple, Dict, List, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exceptions import MLServiceException


class ChestXrayAugmentation:
    """
    Augmentation pipeline for chest X-ray images with bounding boxes
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int] = (512, 512),
        augment_train: bool = True,
        augment_val: bool = False
    ):
        """
        Initialize augmentation pipeline
        
        Args:
            image_size: Target image size (width, height)
            augment_train: Whether to apply augmentation to training data
            augment_val: Whether to apply augmentation to validation data
        """
        self.image_size = image_size
        self.augment_train = augment_train
        self.augment_val = augment_val
        
        # Create augmentation pipelines
        self.train_transform = self._create_train_transform()
        self.val_transform = self._create_val_transform()
        self.test_transform = self._create_test_transform()
        
        logging.info(f"Augmentation initialized (image_size={image_size})")
    
    def _create_train_transform(self) -> A.Compose:
        """
        Create training augmentation pipeline
        
        Returns:
            Albumentations Compose object
        """
        if not self.augment_train:
            return self._create_test_transform()
        
        transform = A.Compose([
            # Resize to target size
            A.Resize(height=self.image_size[1], width=self.image_size[0], always_apply=True),
            
            # Geometric augmentations
            A.HorizontalFlip(p=0.5),  # Chest X-rays can be flipped horizontally
            A.ShiftScaleRotate(
                shift_limit=0.05,      # Small shifts (5%)
                scale_limit=0.1,       # Scale ±10%
                rotate_limit=10,       # Rotate ±10 degrees
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.5
            ),
            
            # Intensity augmentations (simulate different X-ray machine settings)
            A.RandomBrightnessContrast(
                brightness_limit=0.2,  # ±20% brightness
                contrast_limit=0.2,    # ±20% contrast
                p=0.5
            ),
            A.RandomGamma(
                gamma_limit=(80, 120),  # Gamma correction
                p=0.3
            ),
            
            # Noise augmentation (simulate poor image quality)
            A.GaussNoise(
                var_limit=(10.0, 50.0),
                p=0.3
            ),
            
            # CLAHE for contrast enhancement
            A.CLAHE(
                clip_limit=2.0,
                tile_grid_size=(8, 8),
                p=0.5
            ),
            
            # Normalization (ImageNet statistics - common for transfer learning)
            A.Normalize(
                mean=[0.485],  # Grayscale
                std=[0.229],
                max_pixel_value=255.0,
                always_apply=True
            ),
            
            # Convert to PyTorch tensor
            ToTensorV2(always_apply=True)
        ], bbox_params=A.BboxParams(
            format='pascal_voc',  # (x_min, y_min, x_max, y_max)
            label_fields=['class_labels'],
            min_visibility=0.3  # Keep bbox if at least 30% visible after augmentation
        ))
        
        return transform
    
    def _create_val_transform(self) -> A.Compose:
        """
        Create validation augmentation pipeline (minimal augmentation)
        
        Returns:
            Albumentations Compose object
        """
        if self.augment_val:
            # Light augmentation for validation
            transform = A.Compose([
                A.Resize(height=self.image_size[1], width=self.image_size[0], always_apply=True),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
                A.Normalize(mean=[0.485], std=[0.229], max_pixel_value=255.0, always_apply=True),
                ToTensorV2(always_apply=True)
            ], bbox_params=A.BboxParams(
                format='pascal_voc',
                label_fields=['class_labels'],
                min_visibility=0.3
            ))
        else:
            # No augmentation for validation (only resize + normalize)
            transform = self._create_test_transform()
        
        return transform
    
    def _create_test_transform(self) -> A.Compose:
        """
        Create test/inference augmentation pipeline (no augmentation, only preprocessing)
        
        Returns:
            Albumentations Compose object
        """
        transform = A.Compose([
            A.Resize(height=self.image_size[1], width=self.image_size[0], always_apply=True),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), always_apply=True),
            A.Normalize(mean=[0.485], std=[0.229], max_pixel_value=255.0, always_apply=True),
            ToTensorV2(always_apply=True)
        ], bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['class_labels'],
            min_visibility=0.3
        ))
        
        return transform
    
    def augment(
        self,
        image: np.ndarray,
        bboxes: List[List[float]],
        class_labels: List[int],
        mode: str = 'train'
    ) -> Dict:
        """
        Apply augmentation to image and bounding boxes
        
        Args:
            image: Input image (H, W) or (H, W, C)
            bboxes: List of bounding boxes in pascal_voc format [[x_min, y_min, x_max, y_max], ...]
            class_labels: List of class labels corresponding to bboxes
            mode: 'train', 'val', or 'test'
            
        Returns:
            Dictionary with keys: 'image', 'bboxes', 'class_labels'
        """
        try:
            # Ensure image is grayscale
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Ensure image is 2D
            if len(image.shape) == 2:
                image = np.expand_dims(image, axis=-1)  # Add channel dimension
            
            # Select transform based on mode
            if mode == 'train':
                transform = self.train_transform
            elif mode == 'val':
                transform = self.val_transform
            else:  # test
                transform = self.test_transform
            
            # Apply transformation
            transformed = transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
            
            return transformed
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def augment_batch(
        self,
        images: List[np.ndarray],
        bboxes_list: List[List[List[float]]],
        class_labels_list: List[List[int]],
        mode: str = 'train'
    ) -> List[Dict]:
        """
        Apply augmentation to a batch of images
        
        Args:
            images: List of images
            bboxes_list: List of bounding box lists
            class_labels_list: List of class label lists
            mode: 'train', 'val', or 'test'
            
        Returns:
            List of augmented dictionaries
        """
        try:
            results = []
            for image, bboxes, class_labels in zip(images, bboxes_list, class_labels_list):
                result = self.augment(image, bboxes, class_labels, mode)
                results.append(result)
            return results
            
        except Exception as e:
            raise MLServiceException(e, sys)


def visualize_augmentation(
    image: np.ndarray,
    bboxes: List[List[float]],
    class_labels: List[int],
    class_names: List[str],
    num_samples: int = 4
):
    """
    Visualize augmentation results
    
    Args:
        image: Original image
        bboxes: Bounding boxes
        class_labels: Class labels
        class_names: List of class names
        num_samples: Number of augmented samples to generate
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    try:
        augmenter = ChestXrayAugmentation(image_size=(512, 512), augment_train=True)
        
        fig, axes = plt.subplots(2, num_samples // 2, figsize=(15, 8))
        axes = axes.flatten()
        
        for i in range(num_samples):
            # Apply augmentation
            result = augmenter.augment(image, bboxes, class_labels, mode='train')
            
            # Convert tensor back to numpy for visualization
            aug_image = result['image'].numpy().transpose(1, 2, 0)
            aug_image = (aug_image * 0.229 + 0.485) * 255  # Denormalize
            aug_image = aug_image.astype(np.uint8)
            
            # Plot image
            axes[i].imshow(aug_image, cmap='gray')
            axes[i].set_title(f'Augmented {i+1}')
            axes[i].axis('off')
            
            # Draw bounding boxes
            for bbox, label in zip(result['bboxes'], result['class_labels']):
                x_min, y_min, x_max, y_max = bbox
                width = x_max - x_min
                height = y_max - y_min
                
                rect = patches.Rectangle(
                    (x_min, y_min), width, height,
                    linewidth=2, edgecolor='red', facecolor='none'
                )
                axes[i].add_patch(rect)
                
                # Add label
                axes[i].text(
                    x_min, y_min - 5,
                    class_names[label],
                    color='red', fontsize=8,
                    bbox=dict(facecolor='white', alpha=0.7)
                )
        
        plt.tight_layout()
        plt.savefig('Artifacts/augmentation_samples.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logging.info("✓ Augmentation visualization saved to Artifacts/augmentation_samples.png")
        
    except Exception as e:
        logging.error(f"Error visualizing augmentation: {str(e)}")


def main():
    """Test augmentation pipeline"""
    try:
        # Create dummy image and bounding boxes
        image = np.random.randint(0, 255, (1024, 1024), dtype=np.uint8)
        bboxes = [[100, 100, 300, 300], [400, 400, 600, 600]]
        class_labels = [0, 1]
        class_names = ['Pneumothorax', 'Pleural Effusion']
        
        # Test augmentation
        augmenter = ChestXrayAugmentation(image_size=(512, 512))
        
        # Train mode
        result_train = augmenter.augment(image, bboxes, class_labels, mode='train')
        print(f"✓ Train augmentation: image shape = {result_train['image'].shape}")
        print(f"  Bboxes: {len(result_train['bboxes'])}")
        
        # Test mode
        result_test = augmenter.augment(image, bboxes, class_labels, mode='test')
        print(f"✓ Test augmentation: image shape = {result_test['image'].shape}")
        print(f"  Bboxes: {len(result_test['bboxes'])}")
        
        # Visualize
        visualize_augmentation(image, bboxes, class_labels, class_names, num_samples=4)
        
        print("\n✓ Augmentation pipeline test successful!")
        
    except Exception as e:
        logging.error(f"Error testing augmentation: {str(e)}")
        raise


if __name__ == "__main__":
    main()

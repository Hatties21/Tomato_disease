"""
VinDr-CXR Dataset Preparation Script

This script handles the complete preparation of VinDr-CXR dataset:
1. Download dataset (with instructions)
2. Parse annotations
3. Validate bounding boxes
4. Create train/test split
5. Test data augmentation

Usage:
    python ml_service/scripts/prepare_vindrcxr_dataset.py
"""

import os
import sys
from pathlib import Path

# Add ml_service to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from components.vindrcxr_dataset_loader import VinDrCXRDatasetLoader
from components.data_augmentation import ChestXrayAugmentation
from logger import logging


def main():
    """Main execution function"""
    try:
        print("=" * 80)
        print("VinDr-CXR Dataset Preparation")
        print("=" * 80)
        print()
        
        # Step 1: Initialize dataset loader
        print("Step 1: Initializing dataset loader...")
        loader = VinDrCXRDatasetLoader(data_dir="data/vindrcxr")
        print("✓ Dataset loader initialized")
        print()
        
        # Step 2: Check/download dataset
        print("Step 2: Checking dataset availability...")
        dataset_available = loader.download_dataset()
        
        if not dataset_available:
            print()
            print("⚠ VinDr-CXR dataset not found!")
            print()
            print("Please follow the instructions above to download the dataset.")
            print()
            print("Alternative: Use ChestX-ray14 dataset (already available)")
            print("  Location: data/Data_Entry_2017.csv, data/BBox_List_2017.csv")
            print("  Images: data/images_001/")
            print()
            print("Would you like to:")
            print("  1. Wait for VinDr-CXR download")
            print("  2. Use ChestX-ray14 dataset instead")
            print()
            
            # For now, we'll create a placeholder
            print("Creating placeholder structure for when dataset is available...")
            loader.data_dir.mkdir(parents=True, exist_ok=True)
            loader.images_dir.mkdir(parents=True, exist_ok=True)
            loader.annotations_dir.mkdir(parents=True, exist_ok=True)
            print("✓ Directory structure created")
            print()
            
            return False
        
        # Step 3: Prepare dataset
        print("Step 3: Preparing dataset (load, validate, split)...")
        success = loader.prepare_dataset()
        
        if not success:
            print("✗ Dataset preparation failed")
            return False
        
        print("✓ Dataset preparation successful")
        print()
        
        # Step 4: Test data augmentation
        print("Step 4: Testing data augmentation...")
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=True,
            augment_val=False
        )
        print("✓ Augmentation pipeline created")
        print()
        
        # Summary
        print("=" * 80)
        print("Dataset Preparation Complete!")
        print("=" * 80)
        print()
        print("Files created:")
        print("  - Artifacts/lung_train_data.csv")
        print("  - Artifacts/lung_test_data.csv")
        print("  - Artifacts/lung_data_split_summary.json")
        print()
        print("Next steps:")
        print("  1. Implement PyTorch Dataset class")
        print("  2. Train YOLOv8 detection model")
        print("  3. Evaluate on test set")
        print()
        
        return True
        
    except Exception as e:
        logging.error(f"Error in dataset preparation: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

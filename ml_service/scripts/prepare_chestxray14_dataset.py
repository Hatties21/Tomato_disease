"""
ChestX-ray14 Dataset Preparation Script

This script prepares the ChestX-ray14 (NIH) dataset as an alternative to VinDr-CXR.

Dataset: NIH ChestX-ray14
- 112,120 chest X-ray images
- 14 disease classes
- ~1,000 images with bounding boxes for 8 diseases
- Already available in data/ directory

Usage:
    python ml_service/scripts/prepare_chestxray14_dataset.py
"""

import os
import sys
from pathlib import Path

# Add ml_service to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from components.chestxray14_dataset_loader import ChestXray14DatasetLoader
from components.data_augmentation import ChestXrayAugmentation
from logger import logging


def main():
    """Main execution function"""
    try:
        print("=" * 80)
        print("ChestX-ray14 (NIH) Dataset Preparation")
        print("=" * 80)
        print()
        print("Using existing ChestX-ray14 dataset as alternative to VinDr-CXR")
        print("(VinDr-CXR requires PhysioNet approval - can switch later)")
        print()
        
        # Step 1: Initialize dataset loader
        print("Step 1: Initializing ChestX-ray14 loader...")
        loader = ChestXray14DatasetLoader(
            data_dir="data",
            images_dir="data/images_001/images"
        )
        print("✓ Loader initialized")
        print()
        
        # Step 2: Check dataset availability
        print("Step 2: Checking dataset availability...")
        if not loader.check_dataset_availability():
            print()
            print("✗ ChestX-ray14 dataset not found!")
            print()
            print("Expected files:")
            print("  - data/Data_Entry_2017.csv (image labels)")
            print("  - data/BBox_List_2017.csv (bounding boxes)")
            print("  - data/images_001/images/ (image files)")
            print()
            print("Please download from:")
            print("  https://www.kaggle.com/datasets/nih-chest-xrays/data")
            print()
            return False
        print("✓ Dataset files found")
        print()
        
        # Step 3: Prepare dataset
        print("Step 3: Preparing dataset...")
        print("  - Loading labels (112,120 images)")
        print("  - Parsing disease labels (14 classes)")
        print("  - Loading bounding boxes (~1,000 annotations)")
        print("  - Creating train/test split (80/20)")
        print("  - Saving metadata...")
        print()
        
        success = loader.prepare_dataset()
        
        if not success:
            print("✗ Dataset preparation failed")
            return False
        
        print("✓ Dataset preparation successful!")
        print()
        
        # Step 4: Test data augmentation
        print("Step 4: Testing data augmentation...")
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=True,
            augment_val=False
        )
        print("✓ Augmentation pipeline ready")
        print()
        
        # Summary
        print("=" * 80)
        print("Dataset Preparation Complete!")
        print("=" * 80)
        print()
        print("Dataset: ChestX-ray14 (NIH)")
        print("  - 112,120 total images")
        print("  - 14 disease classes")
        print("  - ~1,000 images with bounding boxes")
        print()
        print("Files created:")
        print("  - Artifacts/lung_train_labels.csv")
        print("  - Artifacts/lung_test_labels.csv")
        print("  - Artifacts/lung_train_boxes.csv")
        print("  - Artifacts/lung_test_boxes.csv")
        print("  - Artifacts/lung_data_split_summary.json")
        print()
        print("Disease classes:")
        print("  1. Atelectasis")
        print("  2. Cardiomegaly")
        print("  3. Effusion (Pleural Effusion)")
        print("  4. Infiltration")
        print("  5. Mass")
        print("  6. Nodule")
        print("  7. Pneumonia")
        print("  8. Pneumothorax")
        print("  9. Consolidation")
        print("  10. Edema")
        print("  11. Emphysema")
        print("  12. Fibrosis")
        print("  13. Pleural_Thickening")
        print("  14. Hernia")
        print()
        print("Diseases with bounding boxes:")
        print("  - Atelectasis, Cardiomegaly, Effusion, Infiltration")
        print("  - Mass, Nodule, Pneumonia, Pneumothorax")
        print()
        print("Next steps:")
        print("  1. Implement PyTorch Dataset class")
        print("  2. Train YOLOv8 detection model")
        print("  3. Evaluate on test set")
        print()
        print("Note: You can switch to VinDr-CXR later when approved")
        print("      (VinDr-CXR has more bounding box annotations)")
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

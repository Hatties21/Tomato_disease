"""
Prepare Side Dataset for Training

Organize images from data/side/ into train/val/test splits
"""

import os
import shutil
from pathlib import Path
import random

# Set random seed
random.seed(42)

# Paths
SOURCE_DIR = Path("data/side")
OUTPUT_DIR = Path("data/side_prepared")

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

def prepare_dataset():
    """Organize dataset into train/val/test splits"""
    
    print("=" * 80)
    print("PREPARING SIDE DATASET")
    print("=" * 80)
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        split_dir = OUTPUT_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all class folders
    class_folders = [f for f in SOURCE_DIR.iterdir() if f.is_dir()]
    
    total_images = 0
    train_count = 0
    val_count = 0
    test_count = 0
    
    for class_folder in sorted(class_folders):
        class_name = class_folder.name
        print(f"\n📁 Processing: {class_name}")
        
        # Get all images
        images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.JPG")) + \
                 list(class_folder.glob("*.png")) + list(class_folder.glob("*.PNG"))
        
        # Shuffle
        random.shuffle(images)
        
        # Calculate split indices
        n_images = len(images)
        n_train = int(n_images * TRAIN_RATIO)
        n_val = int(n_images * VAL_RATIO)
        
        # Split
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        # Copy to splits
        for split, split_images in [('train', train_images), ('val', val_images), ('test', test_images)]:
            split_class_dir = OUTPUT_DIR / split / class_name
            split_class_dir.mkdir(parents=True, exist_ok=True)
            
            for img in split_images:
                shutil.copy2(img, split_class_dir / img.name)
        
        print(f"   Total: {n_images}")
        print(f"   Train: {len(train_images)} ({len(train_images)/n_images*100:.1f}%)")
        print(f"   Val:   {len(val_images)} ({len(val_images)/n_images*100:.1f}%)")
        print(f"   Test:  {len(test_images)} ({len(test_images)/n_images*100:.1f}%)")
        
        total_images += n_images
        train_count += len(train_images)
        val_count += len(val_images)
        test_count += len(test_images)
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total images: {total_images}")
    print(f"Train: {train_count} ({train_count/total_images*100:.1f}%)")
    print(f"Val:   {val_count} ({val_count/total_images*100:.1f}%)")
    print(f"Test:  {test_count} ({test_count/total_images*100:.1f}%)")
    print(f"\nOutput directory: {OUTPUT_DIR.absolute()}")
    print("=" * 80)


if __name__ == "__main__":
    prepare_dataset()

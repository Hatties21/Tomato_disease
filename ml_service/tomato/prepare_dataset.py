"""
Prepare PlantVillage Dataset for Training

This script:
1. Renames folders from PlantVillage format to our format
2. Splits dataset into train/val/test (70%/15%/15%)
3. Organizes into proper structure for training

Usage:
    python prepare_dataset.py
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

# Set random seed for reproducibility
random.seed(42)

# Mapping from PlantVillage folder names to our class names
FOLDER_MAPPING = {
    "Tomato_Bacterial_spot": "Bacterial_Spot",
    "Tomato_Early_blight": "Early_Blight",
    "Tomato_Late_blight": "Late_Blight",
    "Tomato_Leaf_Mold": "Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Septoria_Leaf_Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spider_Mites",
    "Tomato__Target_Spot": "Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus": "Mosaic_Virus",
    "Tomato_healthy": "Healthy"
}

# Paths
BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "plantvillage"

# Split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def prepare_dataset():
    """
    Prepare dataset by renaming and splitting into train/val/test
    """
    print("=" * 80)
    print("🍅 Preparing PlantVillage Tomato Dataset")
    print("=" * 80)
    
    # Check if raw directory exists
    if not RAW_DIR.exists():
        print(f"❌ Error: Raw directory not found: {RAW_DIR}")
        print("Please copy PlantVillage tomato folders to data/raw/")
        return
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        (OUTPUT_DIR / split).mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Source: {RAW_DIR}")
    print(f"📁 Output: {OUTPUT_DIR}")
    print(f"📊 Split: Train {TRAIN_RATIO*100}% | Val {VAL_RATIO*100}% | Test {TEST_RATIO*100}%")
    
    # Statistics
    total_images = 0
    class_stats = {}
    
    # Process each class
    print("\n" + "=" * 80)
    print("Processing Classes")
    print("=" * 80)
    
    for raw_folder_name, class_name in FOLDER_MAPPING.items():
        raw_folder = RAW_DIR / raw_folder_name
        
        if not raw_folder.exists():
            print(f"⚠️  Warning: Folder not found: {raw_folder_name}")
            continue
        
        print(f"\n📂 Processing: {raw_folder_name} → {class_name}")
        
        # Get all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        images = []
        for ext in image_extensions:
            images.extend(list(raw_folder.glob(f'*{ext}')))
        
        if len(images) == 0:
            print(f"   ⚠️  No images found in {raw_folder_name}")
            continue
        
        print(f"   Found: {len(images)} images")
        
        # Split into train, val, test
        train_images, temp_images = train_test_split(
            images,
            train_size=TRAIN_RATIO,
            random_state=42
        )
        
        val_images, test_images = train_test_split(
            temp_images,
            train_size=VAL_RATIO / (VAL_RATIO + TEST_RATIO),
            random_state=42
        )
        
        # Copy images to respective directories
        splits = {
            'train': train_images,
            'val': val_images,
            'test': test_images
        }
        
        for split_name, image_list in splits.items():
            split_class_dir = OUTPUT_DIR / split_name / class_name
            split_class_dir.mkdir(parents=True, exist_ok=True)
            
            for image in image_list:
                dest = split_class_dir / image.name
                shutil.copy2(image, dest)
        
        # Update statistics
        class_stats[class_name] = {
            'total': len(images),
            'train': len(train_images),
            'val': len(val_images),
            'test': len(test_images)
        }
        
        total_images += len(images)
        
        print(f"   ✅ Split: Train={len(train_images)} | Val={len(val_images)} | Test={len(test_images)}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("📊 DATASET SUMMARY")
    print("=" * 80)
    
    print(f"\n{'Class':<30} {'Total':<8} {'Train':<8} {'Val':<8} {'Test':<8}")
    print("-" * 80)
    
    for class_name, stats in class_stats.items():
        print(f"{class_name:<30} {stats['total']:<8} {stats['train']:<8} {stats['val']:<8} {stats['test']:<8}")
    
    print("-" * 80)
    
    # Calculate totals
    total_train = sum(s['train'] for s in class_stats.values())
    total_val = sum(s['val'] for s in class_stats.values())
    total_test = sum(s['test'] for s in class_stats.values())
    
    print(f"{'TOTAL':<30} {total_images:<8} {total_train:<8} {total_val:<8} {total_test:<8}")
    
    print("\n" + "=" * 80)
    print("✅ Dataset Preparation Complete!")
    print("=" * 80)
    
    print(f"\n📁 Dataset Location:")
    print(f"   Train: {OUTPUT_DIR / 'train'}")
    print(f"   Val:   {OUTPUT_DIR / 'val'}")
    print(f"   Test:  {OUTPUT_DIR / 'test'}")
    
    print(f"\n🚀 Next Steps:")
    print(f"   1. Verify dataset structure")
    print(f"   2. Run training: python train.py")
    print(f"   3. Evaluate model: python evaluate.py")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        prepare_dataset()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

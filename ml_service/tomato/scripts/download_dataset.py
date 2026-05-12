"""
Download and prepare PlantVillage tomato dataset

This script downloads the PlantVillage dataset from Kaggle and organizes it
into train/val/test splits (70/15/15).

Requirements:
- Kaggle API credentials (~/.kaggle/kaggle.json)
- kaggle package: pip install kaggle

Usage:
    python scripts/download_dataset.py
"""

import os
import sys
import shutil
import zipfile
from pathlib import Path
import random
from collections import defaultdict

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    DATA_DIR, DATASET_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR,
    DISEASE_CLASSES, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED
)

# Set random seed for reproducibility
random.seed(RANDOM_SEED)


def download_from_kaggle():
    """
    Download PlantVillage dataset from Kaggle
    
    Returns:
        str: Path to downloaded zip file
    """
    print("=" * 80)
    print("Downloading PlantVillage dataset from Kaggle...")
    print("=" * 80)
    
    try:
        import kaggle
        
        # Dataset identifier on Kaggle
        dataset_name = "arjuntejaswi/plant-village"
        
        # Download to data directory
        print(f"Downloading {dataset_name}...")
        kaggle.api.dataset_download_files(
            dataset_name,
            path=DATA_DIR,
            unzip=False
        )
        
        zip_path = DATA_DIR / "plant-village.zip"
        
        if not zip_path.exists():
            print("ERROR: Download failed - zip file not found")
            return None
        
        print(f"Downloaded successfully: {zip_path}")
        return zip_path
        
    except ImportError:
        print("ERROR: Kaggle package not installed")
        print("Install with: pip install kaggle")
        print("\nAlternatively, download manually from:")
        print("https://www.kaggle.com/datasets/arjuntejaswi/plant-village")
        return None
        
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {str(e)}")
        print("\nMake sure you have:")
        print("1. Kaggle API credentials in ~/.kaggle/kaggle.json")
        print("2. Accepted the dataset terms on Kaggle website")
        print("\nAlternatively, download manually from:")
        print("https://www.kaggle.com/datasets/arjuntejaswi/plant-village")
        return None


def extract_dataset(zip_path):
    """
    Extract downloaded dataset
    
    Args:
        zip_path: Path to zip file
        
    Returns:
        Path: Path to extracted directory
    """
    print("\n" + "=" * 80)
    print("Extracting dataset...")
    print("=" * 80)
    
    extract_dir = DATA_DIR / "plantvillage_raw"
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        print(f"Extracted to: {extract_dir}")
        return extract_dir
        
    except Exception as e:
        print(f"ERROR: Failed to extract dataset: {str(e)}")
        return None


def find_tomato_images(extract_dir):
    """
    Find all tomato disease images in extracted directory
    
    Args:
        extract_dir: Path to extracted directory
        
    Returns:
        dict: Dictionary mapping disease class to list of image paths
    """
    print("\n" + "=" * 80)
    print("Finding tomato disease images...")
    print("=" * 80)
    
    images_by_class = defaultdict(list)
    
    # Search for tomato images
    # PlantVillage structure: PlantVillage/Tomato___Disease_Name/*.jpg
    for root, dirs, files in os.walk(extract_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                # Check if this is a tomato image
                if 'tomato' in root.lower():
                    # Extract disease name from directory
                    dir_name = Path(root).name
                    
                    # Map directory name to our disease class
                    disease_class = map_directory_to_class(dir_name)
                    
                    if disease_class:
                        image_path = Path(root) / file
                        images_by_class[disease_class].append(image_path)
    
    # Print statistics
    print(f"\nFound images for {len(images_by_class)} disease classes:")
    total_images = 0
    for disease_class in sorted(images_by_class.keys()):
        count = len(images_by_class[disease_class])
        total_images += count
        print(f"  {disease_class:30s}: {count:5d} images")
    
    print(f"\nTotal images: {total_images}")
    
    return images_by_class


def map_directory_to_class(dir_name):
    """
    Map PlantVillage directory name to our disease class
    
    Args:
        dir_name: Directory name from PlantVillage dataset
        
    Returns:
        str: Disease class name or None if not recognized
    """
    dir_name_lower = dir_name.lower()
    
    # Mapping from PlantVillage naming to our class names
    mappings = {
        'bacterial_spot': 'Bacterial_Spot',
        'early_blight': 'Early_Blight',
        'late_blight': 'Late_Blight',
        'leaf_mold': 'Leaf_Mold',
        'septoria_leaf_spot': 'Septoria_Leaf_Spot',
        'spider_mites': 'Spider_Mites',
        'target_spot': 'Target_Spot',
        'yellow_leaf_curl_virus': 'Yellow_Leaf_Curl_Virus',
        'mosaic_virus': 'Mosaic_Virus',
        'healthy': 'Healthy'
    }
    
    for key, value in mappings.items():
        if key in dir_name_lower:
            return value
    
    return None


def split_dataset(images_by_class):
    """
    Split images into train/val/test sets
    
    Args:
        images_by_class: Dictionary mapping disease class to list of image paths
        
    Returns:
        tuple: (train_images, val_images, test_images)
    """
    print("\n" + "=" * 80)
    print("Splitting dataset into train/val/test...")
    print("=" * 80)
    print(f"Split ratios: Train={TRAIN_RATIO:.0%}, Val={VAL_RATIO:.0%}, Test={TEST_RATIO:.0%}")
    
    train_images = defaultdict(list)
    val_images = defaultdict(list)
    test_images = defaultdict(list)
    
    for disease_class, images in images_by_class.items():
        # Shuffle images
        images = list(images)
        random.shuffle(images)
        
        # Calculate split indices
        n_total = len(images)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)
        
        # Split
        train_images[disease_class] = images[:n_train]
        val_images[disease_class] = images[n_train:n_train + n_val]
        test_images[disease_class] = images[n_train + n_val:]
    
    # Print statistics
    print("\nSplit statistics:")
    print(f"{'Class':<30s} {'Train':>8s} {'Val':>8s} {'Test':>8s} {'Total':>8s}")
    print("-" * 80)
    
    for disease_class in sorted(DISEASE_CLASSES):
        n_train = len(train_images[disease_class])
        n_val = len(val_images[disease_class])
        n_test = len(test_images[disease_class])
        n_total = n_train + n_val + n_test
        
        print(f"{disease_class:<30s} {n_train:>8d} {n_val:>8d} {n_test:>8d} {n_total:>8d}")
    
    # Totals
    total_train = sum(len(imgs) for imgs in train_images.values())
    total_val = sum(len(imgs) for imgs in val_images.values())
    total_test = sum(len(imgs) for imgs in test_images.values())
    total_all = total_train + total_val + total_test
    
    print("-" * 80)
    print(f"{'TOTAL':<30s} {total_train:>8d} {total_val:>8d} {total_test:>8d} {total_all:>8d}")
    
    return train_images, val_images, test_images


def copy_images(images_by_class, target_dir, split_name):
    """
    Copy images to target directory
    
    Args:
        images_by_class: Dictionary mapping disease class to list of image paths
        target_dir: Target directory (TRAIN_DIR, VAL_DIR, or TEST_DIR)
        split_name: Name of split (for logging)
    """
    print(f"\nCopying {split_name} images to {target_dir}...")
    
    for disease_class, images in images_by_class.items():
        # Create class directory
        class_dir = target_dir / disease_class
        class_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy images
        for i, src_path in enumerate(images):
            # Generate new filename: {class}_{index}.jpg
            ext = src_path.suffix
            dst_filename = f"{disease_class}_{i:04d}{ext}"
            dst_path = class_dir / dst_filename
            
            shutil.copy2(src_path, dst_path)
        
        print(f"  {disease_class}: {len(images)} images copied")


def verify_dataset():
    """
    Verify that dataset is properly organized
    
    Returns:
        bool: True if verification passed
    """
    print("\n" + "=" * 80)
    print("Verifying dataset...")
    print("=" * 80)
    
    all_good = True
    
    for split_name, split_dir in [("Train", TRAIN_DIR), ("Val", VAL_DIR), ("Test", TEST_DIR)]:
        print(f"\n{split_name} set:")
        
        for disease_class in DISEASE_CLASSES:
            class_dir = split_dir / disease_class
            
            if not class_dir.exists():
                print(f"  ERROR: {disease_class} directory not found")
                all_good = False
                continue
            
            images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))
            print(f"  {disease_class:30s}: {len(images):5d} images")
            
            if len(images) == 0:
                print(f"  WARNING: No images found for {disease_class}")
                all_good = False
    
    if all_good:
        print("\n✅ Dataset verification passed!")
    else:
        print("\n❌ Dataset verification failed!")
    
    return all_good


def cleanup(extract_dir, zip_path):
    """
    Clean up temporary files
    
    Args:
        extract_dir: Path to extracted directory
        zip_path: Path to zip file
    """
    print("\n" + "=" * 80)
    print("Cleaning up temporary files...")
    print("=" * 80)
    
    try:
        if extract_dir and extract_dir.exists():
            shutil.rmtree(extract_dir)
            print(f"Removed: {extract_dir}")
        
        if zip_path and zip_path.exists():
            zip_path.unlink()
            print(f"Removed: {zip_path}")
        
        print("Cleanup completed!")
        
    except Exception as e:
        print(f"WARNING: Cleanup failed: {str(e)}")
        print("You may need to manually delete temporary files")


def main():
    """Main function"""
    print("=" * 80)
    print("PlantVillage Tomato Dataset - Download and Preparation")
    print("=" * 80)
    
    # Check if dataset already exists
    if TRAIN_DIR.exists() and any(TRAIN_DIR.iterdir()):
        print("\nDataset already exists!")
        response = input("Do you want to re-download and overwrite? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("Aborted.")
            return
        
        # Clean up existing dataset
        for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
            if split_dir.exists():
                shutil.rmtree(split_dir)
                split_dir.mkdir(parents=True)
    
    # Step 1: Download dataset
    zip_path = download_from_kaggle()
    if not zip_path:
        print("\n❌ Download failed!")
        print("\nManual download instructions:")
        print("1. Go to: https://www.kaggle.com/datasets/arjuntejaswi/plant-village")
        print("2. Download the dataset")
        print(f"3. Extract to: {DATA_DIR}")
        print("4. Run this script again")
        return
    
    # Step 2: Extract dataset
    extract_dir = extract_dataset(zip_path)
    if not extract_dir:
        print("\n❌ Extraction failed!")
        return
    
    # Step 3: Find tomato images
    images_by_class = find_tomato_images(extract_dir)
    if not images_by_class:
        print("\n❌ No tomato images found!")
        cleanup(extract_dir, zip_path)
        return
    
    # Verify all classes are present
    missing_classes = set(DISEASE_CLASSES) - set(images_by_class.keys())
    if missing_classes:
        print(f"\n⚠️  WARNING: Missing classes: {missing_classes}")
    
    # Step 4: Split dataset
    train_images, val_images, test_images = split_dataset(images_by_class)
    
    # Step 5: Copy images to organized structure
    copy_images(train_images, TRAIN_DIR, "train")
    copy_images(val_images, VAL_DIR, "validation")
    copy_images(test_images, TEST_DIR, "test")
    
    # Step 6: Verify dataset
    verify_dataset()
    
    # Step 7: Cleanup
    cleanup(extract_dir, zip_path)
    
    print("\n" + "=" * 80)
    print("✅ Dataset preparation completed successfully!")
    print("=" * 80)
    print(f"\nDataset location: {DATASET_DIR}")
    print(f"  Train: {TRAIN_DIR}")
    print(f"  Val:   {VAL_DIR}")
    print(f"  Test:  {TEST_DIR}")
    print("\nNext steps:")
    print("1. Train model: python scripts/train_model.py")
    print("2. Evaluate model: python scripts/evaluate_model.py")


if __name__ == "__main__":
    main()

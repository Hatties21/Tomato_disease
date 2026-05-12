"""
Prepare dataset for labeling with LabelImg or Roboflow

This script:
1. Copies images to a flat structure for easy labeling
2. Creates classes.txt file
3. Creates empty labels folder
4. Generates labeling instructions
"""

import shutil
from pathlib import Path
from tqdm import tqdm

# Config
SOURCE_DIR = Path("data/side")  # Your current dataset
OUTPUT_DIR = Path("data/for_labeling")  # Flat structure for labeling
CLASSES_FILE = OUTPUT_DIR / "classes.txt"

# Disease classes (for bounding box detection)
CLASSES = [
    "early_blight_lesion",
    "late_blight_lesion", 
    "leaf_mold_spot",
    "bacterial_spot",
    "septoria_spot",
    "spider_mite_damage",
    "target_spot",
    "mosaic_pattern",
    "tylcv_symptom",
    # Note: "healthy_leaf" usually doesn't need bounding boxes
]

def prepare_for_labeling():
    """Prepare dataset for labeling"""
    
    print("=" * 80)
    print("PREPARING DATASET FOR LABELING")
    print("=" * 80)
    
    # Create output directories
    images_dir = OUTPUT_DIR / "images"
    labels_dir = OUTPUT_DIR / "labels"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Output directory: {OUTPUT_DIR}")
    print(f"   - images/")
    print(f"   - labels/")
    
    # Create classes.txt
    print(f"\n📝 Creating classes.txt...")
    with open(CLASSES_FILE, 'w') as f:
        for cls in CLASSES:
            f.write(f"{cls}\n")
    
    print(f"✅ Created: {CLASSES_FILE}")
    print(f"   Classes: {len(CLASSES)}")
    
    # Copy images from all disease folders
    print(f"\n📦 Copying images...")
    
    total_copied = 0
    
    for disease_folder in SOURCE_DIR.iterdir():
        if not disease_folder.is_dir():
            continue
        
        disease_name = disease_folder.name
        print(f"\n   Processing: {disease_name}")
        
        # Get all images
        image_files = list(disease_folder.glob("*.jpg")) + \
                     list(disease_folder.glob("*.jpeg")) + \
                     list(disease_folder.glob("*.png")) + \
                     list(disease_folder.glob("*.JPG"))
        
        # Copy with progress bar
        for img_file in tqdm(image_files, desc=f"   {disease_name}"):
            # Create unique filename: disease_originalname.jpg
            new_name = f"{disease_name}_{img_file.name}"
            dest_path = images_dir / new_name
            
            # Copy file
            shutil.copy2(img_file, dest_path)
            total_copied += 1
    
    print(f"\n✅ Copied {total_copied} images to {images_dir}")
    
    # Create README
    readme_path = OUTPUT_DIR / "README.txt"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("TOMATO DISEASE DETECTION - LABELING DATASET\n")
        f.write("=" * 80 + "\n\n")
        f.write("📁 Structure:\n")
        f.write("   - images/     : All images (flat structure)\n")
        f.write("   - labels/     : YOLO format labels (will be created by LabelImg)\n")
        f.write("   - classes.txt : List of classes\n\n")
        f.write("🏷️ How to label:\n\n")
        f.write("1. Install LabelImg:\n")
        f.write("   pip install labelImg\n\n")
        f.write("2. Run LabelImg:\n")
        f.write(f"   labelImg {images_dir} {labels_dir}\n\n")
        f.write("3. Important settings:\n")
        f.write("   - Click 'YOLO' button (top left) to use YOLO format\n")
        f.write("   - Load classes.txt file\n\n")
        f.write("4. Label workflow:\n")
        f.write("   - Press 'W' to draw bounding box\n")
        f.write("   - Select class from dropdown\n")
        f.write("   - Press 'Ctrl+S' to save\n")
        f.write("   - Press 'D' for next image\n\n")
        f.write("5. Classes to label:\n")
        for i, cls in enumerate(CLASSES):
            f.write(f"   {i}. {cls}\n")
        f.write("\n")
        f.write("📖 See LABELING_GUIDE.md for detailed instructions\n\n")
        f.write("=" * 80 + "\n")
    
    print(f"\n✅ Created: {readme_path}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"✅ Total images: {total_copied}")
    print(f"✅ Classes: {len(CLASSES)}")
    print(f"✅ Output: {OUTPUT_DIR}")
    print("\n📝 Next steps:")
    print("   1. Read LABELING_GUIDE.md")
    print("   2. Install LabelImg: pip install labelImg")
    print(f"   3. Run: labelImg {images_dir} {labels_dir}")
    print("   4. Start labeling!")
    print("=" * 80)


if __name__ == "__main__":
    prepare_for_labeling()

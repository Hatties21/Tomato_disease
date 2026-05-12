"""
Zip Side Dataset for Colab Upload

Create a zip file of the prepared dataset
"""

import zipfile
from pathlib import Path
from tqdm import tqdm

SOURCE_DIR = Path("data/side_prepared")
OUTPUT_FILE = "side_dataset.zip"

def zip_dataset():
    """Create zip file of dataset"""
    
    print("=" * 80)
    print("ZIPPING SIDE DATASET FOR COLAB")
    print("=" * 80)
    
    # Get all files
    all_files = list(SOURCE_DIR.rglob("*"))
    all_files = [f for f in all_files if f.is_file()]
    
    print(f"\nTotal files to zip: {len(all_files)}")
    print(f"Creating: {OUTPUT_FILE}")
    
    # Create zip
    with zipfile.ZipFile(OUTPUT_FILE, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file in tqdm(all_files, desc="Zipping"):
            arcname = file.relative_to(SOURCE_DIR.parent)
            zipf.write(file, arcname)
    
    # Get file size
    size_mb = Path(OUTPUT_FILE).stat().st_size / (1024 * 1024)
    
    print(f"\n✅ Created: {OUTPUT_FILE}")
    print(f"📦 Size: {size_mb:.1f} MB")
    print("\n" + "=" * 80)
    print("NEXT STEPS:")
    print("=" * 80)
    print("1. Upload side_dataset.zip to Google Colab")
    print("2. Open TRAIN_SIDE_DATASET_COLAB.ipynb")
    print("3. Run all cells to train model")
    print("4. Download best_model.pth when done")
    print("=" * 80)


if __name__ == "__main__":
    zip_dataset()

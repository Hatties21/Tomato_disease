"""
Zip dataset for uploading to Google Colab

This script creates a zip file of the plantvillage dataset
that can be easily uploaded to Colab for training.

Usage:
    python zip_dataset_for_colab.py
"""

import zipfile
from pathlib import Path
from tqdm import tqdm

def zip_dataset():
    """
    Create zip file of plantvillage dataset
    """
    print("=" * 80)
    print("📦 Zipping Dataset for Colab")
    print("=" * 80)
    
    # Paths
    data_dir = Path("data/plantvillage")
    output_file = Path("plantvillage_dataset.zip")
    
    if not data_dir.exists():
        print(f"❌ Error: Dataset directory not found: {data_dir}")
        print("Please run prepare_dataset.py first!")
        return
    
    # Count total files
    print("\n🔍 Counting files...")
    all_files = []
    for split in ['train', 'val', 'test']:
        split_dir = data_dir / split
        if split_dir.exists():
            files = list(split_dir.rglob('*.jpg')) + list(split_dir.rglob('*.png'))
            all_files.extend([(f, split) for f in files])
    
    print(f"Found {len(all_files)} files to zip")
    
    # Create zip file
    print(f"\n📦 Creating {output_file}...")
    print("This may take a few minutes...")
    
    with zipfile.ZipFile(output_file, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path, split in tqdm(all_files, desc="Zipping"):
            # Get relative path from data_dir
            arcname = file_path.relative_to(data_dir.parent)
            zipf.write(file_path, arcname)
    
    # Get file size
    file_size_mb = output_file.stat().st_size / (1024 * 1024)
    
    print("\n" + "=" * 80)
    print("✅ Dataset Zipped Successfully!")
    print("=" * 80)
    print(f"📁 Output file: {output_file}")
    print(f"📊 File size: {file_size_mb:.2f} MB")
    print(f"📦 Total files: {len(all_files)}")
    
    print("\n🚀 Next Steps:")
    print("1. Open the Colab notebook: TRAIN_ON_COLAB.ipynb")
    print("2. Go to: https://colab.research.google.com/")
    print("3. Upload the notebook (File > Upload notebook)")
    print("4. Change runtime to GPU (Runtime > Change runtime type > GPU)")
    print("5. Run Step 2 and upload this zip file")
    print("6. Continue with training!")
    
    print("\n💡 Tips:")
    print("- Training with GPU (T4): ~2-4 hours")
    print("- Expected accuracy: ≥90%")
    print("- Download best_model.pth after training")
    print("- Replace the old model in: tomato_disease/ml_service/tomato/models/")
    
    print("=" * 80)

if __name__ == "__main__":
    try:
        zip_dataset()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

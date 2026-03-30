"""
Check Training Readiness
Kiểm tra hệ thống có sẵn sàng train không và ước tính thời gian
"""

import sys
import os
from pathlib import Path

def check_gpu():
    """Kiểm tra GPU"""
    print("=" * 80)
    print("1. KIỂM TRA GPU")
    print("=" * 80)
    
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            cuda_version = torch.version.cuda
            
            print(f"✅ GPU detected: {gpu_name}")
            print(f"✅ GPU memory: {gpu_memory:.1f} GB")
            print(f"✅ CUDA version: {cuda_version}")
            
            # Estimate training time
            if "4090" in gpu_name or "A100" in gpu_name:
                speed = "VERY FAST"
                time_fastest = "1 hour"
                time_balanced = "2 hours"
                time_best = "3-4 hours"
            elif "3080" in gpu_name or "3090" in gpu_name:
                speed = "FAST"
                time_fastest = "1.5-2 hours"
                time_balanced = "3-4 hours"
                time_best = "5-6 hours"
            elif "3060" in gpu_name or "3070" in gpu_name:
                speed = "GOOD"
                time_fastest = "2-3 hours"
                time_balanced = "4-5 hours"
                time_best = "6-8 hours"
            elif "2080" in gpu_name or "2070" in gpu_name:
                speed = "MODERATE"
                time_fastest = "3-4 hours"
                time_balanced = "6-7 hours"
                time_best = "10-12 hours"
            else:
                speed = "SLOW"
                time_fastest = "4-6 hours"
                time_balanced = "8-10 hours"
                time_best = "12-16 hours"
            
            print(f"\n📊 Training speed: {speed}")
            print(f"   FASTEST mode (30% data, 15 epochs): {time_fastest}")
            print(f"   BALANCED mode (50% data, 20 epochs): {time_balanced}")
            print(f"   BEST mode (100% data, 25 epochs): {time_best}")
            
            # Recommend batch size
            if gpu_memory >= 24:
                batch_size = 128
            elif gpu_memory >= 12:
                batch_size = 64
            elif gpu_memory >= 8:
                batch_size = 32
            else:
                batch_size = 16
            
            print(f"\n💡 Recommended batch size: {batch_size}")
            
            return True, gpu_memory, batch_size
        else:
            print("❌ No GPU detected!")
            print("⚠️  Training on CPU will be VERY slow (10-20x slower)")
            print("💡 Recommend using:")
            print("   - Google Colab (free GPU)")
            print("   - AWS/Azure/GCP cloud GPU")
            print("   - Local machine with NVIDIA GPU")
            return False, 0, 16
            
    except ImportError:
        print("❌ PyTorch not installed!")
        print("Install with: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117")
        return False, 0, 16

def check_dataset():
    """Kiểm tra dataset"""
    print("\n" + "=" * 80)
    print("2. KIỂM TRA DATASET")
    print("=" * 80)
    
    data_dir = Path('data/images_001')
    annotations_file = Path('data/BBox_List_2017.csv')
    
    dataset_ok = True
    
    # Check images
    if data_dir.exists():
        # Count subdirectories
        subdirs = list(data_dir.glob('images_*'))
        print(f"✅ Dataset directory found: {data_dir}")
        print(f"✅ Image subdirectories: {len(subdirs)}")
        
        # Estimate total images
        if len(subdirs) > 0:
            sample_dir = subdirs[0]
            sample_count = len(list(sample_dir.glob('*.png')))
            total_estimate = sample_count * len(subdirs)
            print(f"✅ Estimated total images: ~{total_estimate:,}")
        else:
            print("⚠️  No image subdirectories found")
            dataset_ok = False
    else:
        print(f"❌ Dataset directory not found: {data_dir}")
        print("💡 Download ChestX-ray14 dataset from:")
        print("   https://nihcc.app.box.com/v/ChestXray-NIHCC")
        dataset_ok = False
    
    # Check annotations
    if annotations_file.exists():
        print(f"✅ Annotations file found: {annotations_file}")
        
        # Count annotations
        try:
            import pandas as pd
            df = pd.read_csv(annotations_file)
            print(f"✅ Total annotations: {len(df):,}")
        except:
            print("⚠️  Could not read annotations file")
    else:
        print(f"❌ Annotations file not found: {annotations_file}")
        dataset_ok = False
    
    return dataset_ok

def check_dependencies():
    """Kiểm tra dependencies"""
    print("\n" + "=" * 80)
    print("3. KIỂM TRA DEPENDENCIES")
    print("=" * 80)
    
    deps = {
        'torch': 'PyTorch',
        'ultralytics': 'YOLOv8',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'opencv-python': 'OpenCV',
        'yaml': 'PyYAML'
    }
    
    all_ok = True
    for module, name in deps.items():
        try:
            __import__(module)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} not installed")
            all_ok = False
    
    if not all_ok:
        print("\n💡 Install missing packages:")
        print("   pip install ultralytics torch torchvision opencv-python-headless pandas pyyaml")
    
    return all_ok

def check_disk_space():
    """Kiểm tra disk space"""
    print("\n" + "=" * 80)
    print("4. KIỂM TRA DISK SPACE")
    print("=" * 80)
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        
        free_gb = free / (1024**3)
        print(f"Free space: {free_gb:.1f} GB")
        
        if free_gb >= 50:
            print("✅ Sufficient disk space")
            return True
        else:
            print("⚠️  Low disk space (need 50GB+)")
            return False
    except:
        print("⚠️  Could not check disk space")
        return True

def main():
    print("\n" + "=" * 80)
    print("TRAINING READINESS CHECK")
    print("=" * 80)
    print()
    
    # Check all
    gpu_ok, gpu_memory, batch_size = check_gpu()
    dataset_ok = check_dataset()
    deps_ok = check_dependencies()
    disk_ok = check_disk_space()
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    all_ok = gpu_ok and dataset_ok and deps_ok and disk_ok
    
    if all_ok:
        print("✅ System is ready for training!")
        print("\n🚀 Recommended command:")
        print(f"   python train_model\\quick_train_lung_detection.py --epochs 20 --subset 0.5 --batch-size {batch_size}")
        print("\n📖 See QUICK_TRAINING_GUIDE.md for more options")
    else:
        print("❌ System is NOT ready for training")
        print("\n🔧 Fix the issues above before training")
        
        if not gpu_ok:
            print("\n💡 No GPU? Try:")
            print("   - Google Colab: https://colab.research.google.com/")
            print("   - Kaggle Notebooks: https://www.kaggle.com/")
        
        if not dataset_ok:
            print("\n💡 Missing dataset? Download from:")
            print("   https://nihcc.app.box.com/v/ChestXray-NIHCC")
        
        if not deps_ok:
            print("\n💡 Missing packages? Run:")
            print("   pip install ultralytics torch torchvision opencv-python-headless pandas pyyaml")
    
    print("=" * 80)

if __name__ == '__main__':
    main()

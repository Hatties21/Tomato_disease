"""
Generate Mock X-ray Dataset for Testing

This script generates synthetic X-ray images for testing the pipeline
without requiring large dataset downloads.

Usage:
    python ml_service/scripts/generate_mock_dataset.py
"""

import os
import sys
from pathlib import Path

# Add ml_service to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from components.mock_dataset_loader import MockXrayDatasetLoader
from logger import logging


def main():
    """Main execution"""
    try:
        print("=" * 80)
        print("Mock X-ray Dataset Generation")
        print("=" * 80)
        print()
        print("⚠ WARNING: This generates SYNTHETIC data for testing only!")
        print("   Use real dataset (VinDr-CXR or ChestX-ray14) for training.")
        print()
        print("This is useful for:")
        print("  - Testing the complete pipeline without large downloads")
        print("  - Development and debugging")
        print("  - CI/CD without data dependencies")
        print("  - Quick prototyping")
        print()
        
        # Ask user for confirmation
        response = input("Generate mock dataset? (y/n): ").strip().lower()
        if response != 'y':
            print("Cancelled.")
            return False
        
        print()
        print("Generating mock dataset...")
        print("  - 100 training images (512x512)")
        print("  - 20 test images (512x512)")
        print("  - 10 disease classes")
        print("  - Random bounding boxes")
        print()
        
        # Generate dataset
        loader = MockXrayDatasetLoader(
            output_dir="data/mock_xray",
            n_train=100,
            n_test=20,
            image_size=(512, 512)
        )
        
        success = loader.prepare_dataset()
        
        if success:
            print()
            print("=" * 80)
            print("✓ Mock Dataset Generated!")
            print("=" * 80)
            print()
            print("Files created:")
            print("  - data/mock_xray/train/ (100 images)")
            print("  - data/mock_xray/test/ (20 images)")
            print("  - Artifacts/lung_train_data.csv")
            print("  - Artifacts/lung_test_data.csv")
            print("  - Artifacts/lung_data_split_summary.json")
            print()
            print("Next steps:")
            print("  1. Test preprocessing pipeline")
            print("  2. Test data augmentation")
            print("  3. Test model training (quick sanity check)")
            print()
            print("⚠ Remember:")
            print("  - This is SYNTHETIC data - not for real training!")
            print("  - Download real dataset when ready:")
            print("    • VinDr-CXR (best quality, requires approval)")
            print("    • RSNA Pneumonia (~3GB, has bounding boxes)")
            print("    • COVID-19 Radiography (~500MB, easy download)")
            print()
            
            return True
        
        return False
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

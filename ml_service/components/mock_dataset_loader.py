"""
Mock Dataset Loader for Testing Pipeline Without Real Images

This loader generates synthetic X-ray-like images and annotations
for testing the complete object detection pipeline without requiring
large dataset downloads.

Use this for:
- Pipeline development and testing
- Property-based testing
- CI/CD without large data dependencies
- Quick prototyping

Switch to real dataset (VinDr-CXR or ChestX-ray14) for actual training.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from PIL import Image, ImageDraw, ImageFilter
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException


class MockXrayDatasetLoader:
    """
    Mock dataset loader that generates synthetic X-ray images
    """
    
    DISEASE_CLASSES = [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Pleural Effusion",
        "Pneumonia",
        "Pneumothorax",
        "Mass",
        "Nodule",
        "Infiltration"
    ]
    
    def __init__(
        self,
        output_dir: str = "data/mock_xray",
        n_train: int = 1000,
        n_test: int = 200,
        image_size: Tuple[int, int] = (1024, 1024)
    ):
        """
        Initialize mock dataset loader
        
        Args:
            output_dir: Directory to save mock data
            n_train: Number of training images to generate
            n_test: Number of test images to generate
            image_size: Size of generated images (width, height)
        """
        self.output_dir = Path(output_dir)
        self.n_train = n_train
        self.n_test = n_test
        self.image_size = image_size
        
        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.train_dir = self.output_dir / "train"
        self.test_dir = self.output_dir / "test"
        self.train_dir.mkdir(exist_ok=True)
        self.test_dir.mkdir(exist_ok=True)
        
        logging.info(f"Mock dataset directory: {self.output_dir}")
        logging.info(f"Will generate {n_train} train + {n_test} test images")
    
    def generate_synthetic_xray(
        self,
        image_id: str,
        diseases: List[str],
        save_path: Path
    ) -> List[Dict]:
        """
        Generate a synthetic X-ray image with simulated abnormalities
        
        Args:
            image_id: Image identifier
            diseases: List of diseases to simulate
            save_path: Path to save the image
            
        Returns:
            List of bounding box dictionaries
        """
        # Create base X-ray image (grayscale with lung-like texture)
        img = Image.new('L', self.image_size, color=40)  # Dark background
        draw = ImageDraw.Draw(img)
        
        # Draw lung fields (two oval shapes)
        lung_width = self.image_size[0] // 3
        lung_height = int(self.image_size[1] * 0.6)
        
        # Left lung
        left_lung_bbox = [
            self.image_size[0] // 6,
            self.image_size[1] // 5,
            self.image_size[0] // 6 + lung_width,
            self.image_size[1] // 5 + lung_height
        ]
        draw.ellipse(left_lung_bbox, fill=120, outline=150)
        
        # Right lung
        right_lung_bbox = [
            self.image_size[0] // 2 + self.image_size[0] // 12,
            self.image_size[1] // 5,
            self.image_size[0] // 2 + self.image_size[0] // 12 + lung_width,
            self.image_size[1] // 5 + lung_height
        ]
        draw.ellipse(right_lung_bbox, fill=120, outline=150)
        
        # Add texture (simulate lung tissue)
        img = img.filter(ImageFilter.GaussianBlur(radius=3))
        
        # Add noise
        img_array = np.array(img)
        noise = np.random.normal(0, 10, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        draw = ImageDraw.Draw(img)
        
        # Generate bounding boxes for diseases
        bboxes = []
        for disease in diseases:
            # Random position within lung fields
            if np.random.random() > 0.5:
                # Left lung
                base_x = left_lung_bbox[0]
                base_y = left_lung_bbox[1]
                max_x = left_lung_bbox[2]
                max_y = left_lung_bbox[3]
            else:
                # Right lung
                base_x = right_lung_bbox[0]
                base_y = right_lung_bbox[1]
                max_x = right_lung_bbox[2]
                max_y = right_lung_bbox[3]
            
            # Random bbox size
            bbox_w = np.random.randint(50, 150)
            bbox_h = np.random.randint(50, 150)
            
            # Random position
            x_min = np.random.randint(base_x, max(base_x + 1, max_x - bbox_w))
            y_min = np.random.randint(base_y, max(base_y + 1, max_y - bbox_h))
            x_max = min(x_min + bbox_w, max_x)
            y_max = min(y_min + bbox_h, max_y)
            
            # Draw abnormality (darker or lighter region)
            if disease in ['Pneumothorax', 'Emphysema']:
                # Darker region
                draw.ellipse([x_min, y_min, x_max, y_max], fill=60)
            else:
                # Lighter region (consolidation, mass, etc.)
                draw.ellipse([x_min, y_min, x_max, y_max], fill=180)
            
            bboxes.append({
                'image_id': image_id,
                'class_name': disease,
                'x_min': int(x_min),
                'y_min': int(y_min),
                'x_max': int(x_max),
                'y_max': int(y_max)
            })
        
        # Save image
        img.save(save_path)
        
        return bboxes
    
    def generate_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate complete mock dataset
        
        Returns:
            Tuple of (train_df, test_df) with annotations
        """
        try:
            logging.info("Generating mock X-ray dataset...")
            
            train_annotations = []
            test_annotations = []
            
            # Generate training images
            logging.info(f"Generating {self.n_train} training images...")
            for i in range(self.n_train):
                image_id = f"train_{i:06d}.png"
                
                # Random number of diseases (0-3)
                n_diseases = np.random.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1])
                diseases = np.random.choice(
                    self.DISEASE_CLASSES, 
                    size=n_diseases, 
                    replace=False
                ).tolist() if n_diseases > 0 else []
                
                # Generate image
                save_path = self.train_dir / image_id
                bboxes = self.generate_synthetic_xray(image_id, diseases, save_path)
                train_annotations.extend(bboxes)
                
                if (i + 1) % 100 == 0:
                    logging.info(f"  Generated {i + 1}/{self.n_train} training images")
            
            # Generate test images
            logging.info(f"Generating {self.n_test} test images...")
            for i in range(self.n_test):
                image_id = f"test_{i:06d}.png"
                
                # Random number of diseases
                n_diseases = np.random.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1])
                diseases = np.random.choice(
                    self.DISEASE_CLASSES,
                    size=n_diseases,
                    replace=False
                ).tolist() if n_diseases > 0 else []
                
                # Generate image
                save_path = self.test_dir / image_id
                bboxes = self.generate_synthetic_xray(image_id, diseases, save_path)
                test_annotations.extend(bboxes)
                
                if (i + 1) % 50 == 0:
                    logging.info(f"  Generated {i + 1}/{self.n_test} test images")
            
            # Create DataFrames
            train_df = pd.DataFrame(train_annotations) if train_annotations else pd.DataFrame(columns=['image_id', 'class_name', 'x_min', 'y_min', 'x_max', 'y_max'])
            test_df = pd.DataFrame(test_annotations) if test_annotations else pd.DataFrame(columns=['image_id', 'class_name', 'x_min', 'y_min', 'x_max', 'y_max'])
            
            logging.info(f"✓ Generated {len(train_df)} training annotations")
            logging.info(f"✓ Generated {len(test_df)} test annotations")
            
            return train_df, test_df
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def save_annotations(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_dir: str = "Artifacts"
    ):
        """
        Save annotations to CSV files
        
        Args:
            train_df: Training annotations
            test_df: Test annotations
            output_dir: Output directory
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save annotations
            train_df.to_csv(output_path / "lung_train_data.csv", index=False)
            test_df.to_csv(output_path / "lung_test_data.csv", index=False)
            
            # Save summary
            summary = {
                "dataset": "Mock X-ray Dataset (Synthetic)",
                "train_images": self.n_train,
                "test_images": self.n_test,
                "train_annotations": len(train_df),
                "test_annotations": len(test_df),
                "image_size": self.image_size,
                "disease_classes": self.DISEASE_CLASSES,
                "note": "This is synthetic data for testing only. Use real dataset for training."
            }
            
            with open(output_path / "lung_data_split_summary.json", 'w') as f:
                json.dump(summary, f, indent=2)
            
            logging.info(f"✓ Saved annotations to {output_path}")
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def prepare_dataset(self) -> bool:
        """
        Complete mock dataset preparation
        
        Returns:
            True if successful
        """
        try:
            logging.info("=" * 80)
            logging.info("Mock X-ray Dataset Generation")
            logging.info("=" * 80)
            logging.info("⚠ WARNING: This is SYNTHETIC data for testing only!")
            logging.info("   Use real dataset (VinDr-CXR or ChestX-ray14) for training.")
            logging.info("=" * 80)
            
            # Generate dataset
            train_df, test_df = self.generate_dataset()
            
            # Save annotations
            self.save_annotations(train_df, test_df)
            
            logging.info("=" * 80)
            logging.info("✓ Mock dataset generation complete!")
            logging.info("=" * 80)
            logging.info(f"Images saved to: {self.output_dir}")
            logging.info(f"  - Train: {self.train_dir} ({self.n_train} images)")
            logging.info(f"  - Test: {self.test_dir} ({self.n_test} images)")
            logging.info("")
            logging.info("Annotations saved to: Artifacts/")
            logging.info("  - lung_train_data.csv")
            logging.info("  - lung_test_data.csv")
            logging.info("  - lung_data_split_summary.json")
            logging.info("")
            logging.info("⚠ Remember: This is for TESTING ONLY!")
            logging.info("   Download real dataset for actual training:")
            logging.info("   - VinDr-CXR: https://physionet.org/content/vindr-cxr/")
            logging.info("   - ChestX-ray14: https://www.kaggle.com/datasets/nih-chest-xrays/")
            logging.info("   - RSNA Pneumonia: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge")
            
            return True
            
        except Exception as e:
            raise MLServiceException(e, sys)


def main():
    """Main function"""
    try:
        # Generate small mock dataset for testing
        loader = MockXrayDatasetLoader(
            output_dir="data/mock_xray",
            n_train=100,  # Small for quick testing
            n_test=20,
            image_size=(512, 512)  # Smaller for faster generation
        )
        
        success = loader.prepare_dataset()
        
        if success:
            print("\n✓ Mock dataset generated successfully!")
            print("\nYou can now test the pipeline with synthetic data.")
            print("Remember to switch to real dataset for actual training!")
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()

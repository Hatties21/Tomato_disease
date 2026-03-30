"""
Mask Exporter Component

This module implements export functionality for segmentation masks.
Supports multiple formats: PNG, COCO JSON, RLE.

Key Features:
- PNG export with lossless compression
- COCO JSON format for annotations
- Run-Length Encoding (RLE) format
- Batch export support
- Metadata embedding (patient_id, timestamp, disease, area, severity)
"""

import os
import sys
import json
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from components.segmentation_models import SegmentationMask, ExportError


# ============================================================================
# Mask_Exporter Class
# ============================================================================

class Mask_Exporter:
    """
    Export segmentation masks to various formats
    
    Supported formats:
    - PNG: Lossless binary mask images
    - COCO JSON: COCO annotation format
    - RLE: Run-Length Encoding format
    
    All exports include metadata for traceability.
    """

    
    def __init__(self, output_dir: str = "backend/uploads/segmentation_masks"):
        """
        Initialize mask exporter
        
        Args:
            output_dir: Directory for exported files
        """
        self.output_dir = output_dir
        
        # Create output directory if not exists
        os.makedirs(output_dir, exist_ok=True)
        
        logging.info(f"Mask_Exporter initialized:")
        logging.info(f"  Output directory: {output_dir}")
    
    def export_png(
        self,
        mask: SegmentationMask,
        filename: str,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Export mask as PNG with metadata
        
        Args:
            mask: SegmentationMask object
            filename: Output filename (without extension)
            metadata: Optional additional metadata
            
        Returns:
            Path to exported PNG file
        """
        try:
            # Create full path
            output_path = os.path.join(self.output_dir, f"{filename}.png")
            
            # Save mask as PNG (lossless)
            cv2.imwrite(output_path, mask.mask * 255)
            
            # Save metadata as JSON sidecar
            metadata_dict = {
                'disease_name': mask.disease_name,
                'confidence': float(mask.confidence),
                'bbox': list(mask.bbox),
                'area_pixels': int(mask.area_pixels),
                'area_percentage': float(mask.area_percentage),
                'severity_level': mask.severity_level,
                'mask_shape': list(mask.mask.shape),
                'export_timestamp': datetime.now().isoformat()
            }
            
            # Add additional metadata if provided
            if metadata:
                metadata_dict.update(metadata)
            
            # Save metadata
            metadata_path = os.path.join(self.output_dir, f"{filename}_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata_dict, f, indent=2)
            
            logging.info(f"  Exported PNG: {output_path}")
            
            return output_path
            
        except Exception as e:
            raise ExportError(f"PNG export failed: {str(e)}")

    
    def export_coco_json(
        self,
        mask: SegmentationMask,
        image_id: int,
        annotation_id: int,
        image_filename: str,
        image_width: int,
        image_height: int
    ) -> Dict:
        """
        Export mask in COCO annotation format
        
        Args:
            mask: SegmentationMask object
            image_id: COCO image ID
            annotation_id: COCO annotation ID
            image_filename: Original image filename
            image_width: Image width
            image_height: Image height
            
        Returns:
            COCO annotation dictionary
        """
        try:
            # Get RLE encoding
            rle = mask.to_rle()
            
            # Get polygon
            polygons = mask.to_polygon()
            
            # Flatten polygons for COCO format
            segmentation = []
            for polygon in polygons:
                flat_polygon = [coord for point in polygon for coord in point]
                if len(flat_polygon) >= 6:  # Valid polygon needs at least 3 points
                    segmentation.append(flat_polygon)
            
            # Calculate bbox in COCO format [x, y, width, height]
            x_min, y_min, x_max, y_max = mask.bbox
            bbox_coco = [x_min, y_min, x_max - x_min, y_max - y_min]
            
            # Create COCO annotation
            annotation = {
                'id': annotation_id,
                'image_id': image_id,
                'category_id': 1,  # Single category for now
                'category_name': mask.disease_name,
                'segmentation': segmentation,
                'area': int(mask.area_pixels),
                'bbox': bbox_coco,
                'iscrowd': 0,
                'confidence': float(mask.confidence),
                'severity_level': mask.severity_level,
                'area_percentage': float(mask.area_percentage)
            }
            
            return annotation
            
        except Exception as e:
            raise ExportError(f"COCO JSON export failed: {str(e)}")
    
    def export_rle(
        self,
        mask: SegmentationMask,
        filename: str,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Export mask in RLE format
        
        Args:
            mask: SegmentationMask object
            filename: Output filename (without extension)
            metadata: Optional additional metadata
            
        Returns:
            Path to exported RLE JSON file
        """
        try:
            # Get RLE encoding
            rle = mask.to_rle()
            
            # Add metadata
            rle_dict = {
                'rle': rle,
                'disease_name': mask.disease_name,
                'confidence': float(mask.confidence),
                'area_pixels': int(mask.area_pixels),
                'area_percentage': float(mask.area_percentage),
                'severity_level': mask.severity_level,
                'export_timestamp': datetime.now().isoformat()
            }
            
            # Add additional metadata if provided
            if metadata:
                rle_dict.update(metadata)
            
            # Save RLE
            output_path = os.path.join(self.output_dir, f"{filename}_rle.json")
            with open(output_path, 'w') as f:
                json.dump(rle_dict, f, indent=2)
            
            logging.info(f"  Exported RLE: {output_path}")
            
            return output_path
            
        except Exception as e:
            raise ExportError(f"RLE export failed: {str(e)}")

    
    def export_batch(
        self,
        masks: List[SegmentationMask],
        base_filename: str,
        formats: List[str] = ['png', 'rle'],
        metadata: Optional[Dict] = None
    ) -> Dict[str, List[str]]:
        """
        Export multiple masks in batch
        
        Args:
            masks: List of SegmentationMask objects
            base_filename: Base filename for exports
            formats: List of formats to export ('png', 'coco_json', 'rle')
            metadata: Optional metadata for all masks
            
        Returns:
            Dictionary mapping format -> list of exported file paths
        """
        exported_files = {fmt: [] for fmt in formats}
        
        try:
            for i, mask in enumerate(masks):
                filename = f"{base_filename}_{mask.disease_name}_{i}"
                
                # Export PNG
                if 'png' in formats:
                    png_path = self.export_png(mask, filename, metadata)
                    exported_files['png'].append(png_path)
                
                # Export RLE
                if 'rle' in formats:
                    rle_path = self.export_rle(mask, filename, metadata)
                    exported_files['rle'].append(rle_path)
                
                # COCO JSON requires image info, handled separately
                if 'coco_json' in formats:
                    logging.warning("COCO JSON export in batch mode requires image info")
            
            logging.info(f"  Batch export complete: {len(masks)} masks")
            
            return exported_files
            
        except Exception as e:
            raise ExportError(f"Batch export failed: {str(e)}")
    
    def create_coco_dataset(
        self,
        masks_by_image: Dict[str, List[SegmentationMask]],
        image_info: Dict[str, Dict],
        output_filename: str = "coco_annotations.json"
    ) -> str:
        """
        Create complete COCO dataset JSON
        
        Args:
            masks_by_image: Dict mapping image_id -> list of masks
            image_info: Dict mapping image_id -> image metadata
            output_filename: Output JSON filename
            
        Returns:
            Path to COCO JSON file
        """
        try:
            # Initialize COCO structure
            coco_dataset = {
                'info': {
                    'description': 'Lung Disease Segmentation Dataset',
                    'version': '1.0',
                    'year': datetime.now().year,
                    'date_created': datetime.now().isoformat()
                },
                'licenses': [],
                'images': [],
                'annotations': [],
                'categories': [
                    {
                        'id': 1,
                        'name': 'lung_disease',
                        'supercategory': 'medical'
                    }
                ]
            }
            
            annotation_id = 1
            
            # Process each image
            for image_id_str, masks in masks_by_image.items():
                image_id = int(image_id_str) if image_id_str.isdigit() else hash(image_id_str) % 1000000
                
                # Get image info
                img_info = image_info.get(image_id_str, {})
                
                # Add image entry
                coco_dataset['images'].append({
                    'id': image_id,
                    'file_name': img_info.get('filename', f'image_{image_id}.png'),
                    'width': img_info.get('width', 512),
                    'height': img_info.get('height', 512)
                })
                
                # Add annotations for this image
                for mask in masks:
                    annotation = self.export_coco_json(
                        mask=mask,
                        image_id=image_id,
                        annotation_id=annotation_id,
                        image_filename=img_info.get('filename', f'image_{image_id}.png'),
                        image_width=img_info.get('width', 512),
                        image_height=img_info.get('height', 512)
                    )
                    coco_dataset['annotations'].append(annotation)
                    annotation_id += 1
            
            # Save COCO dataset
            output_path = os.path.join(self.output_dir, output_filename)
            with open(output_path, 'w') as f:
                json.dump(coco_dataset, f, indent=2)
            
            logging.info(f"  Created COCO dataset: {output_path}")
            logging.info(f"    Images: {len(coco_dataset['images'])}")
            logging.info(f"    Annotations: {len(coco_dataset['annotations'])}")
            
            return output_path
            
        except Exception as e:
            raise ExportError(f"COCO dataset creation failed: {str(e)}")
    
    def get_exporter_info(self) -> Dict:
        """
        Get exporter configuration
        
        Returns:
            Dictionary with exporter settings
        """
        return {
            'output_dir': self.output_dir,
            'supported_formats': ['png', 'coco_json', 'rle']
        }



def main():
    """Test Mask_Exporter"""
    try:
        print("Testing Mask_Exporter")
        print("=" * 80)
        
        # Initialize exporter
        test_output_dir = "test_exports"
        exporter = Mask_Exporter(output_dir=test_output_dir)
        
        print("\n✓ Exporter initialized successfully!")
        
        # Get exporter info
        info = exporter.get_exporter_info()
        print("\nExporter Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # ========================================================================
        # Test 1: Export PNG
        # ========================================================================
        print("\n1. Testing export_png()...")
        print("-" * 80)
        
        from components.segmentation_models import SegmentationMask
        
        # Create test mask
        test_mask_array = np.zeros((512, 512), dtype=np.uint8)
        test_mask_array[100:200, 150:250] = 1
        
        mask = SegmentationMask(
            mask=test_mask_array,
            confidence=0.85,
            bbox=(150, 100, 250, 200),
            disease_name="Pneumonia",
            area_pixels=10000,
            area_percentage=15.5,
            severity_level="moderate"
        )
        
        png_path = exporter.export_png(
            mask=mask,
            filename="test_pneumonia",
            metadata={'patient_id': 'P12345', 'timestamp': '2024-01-15'}
        )
        
        print(f"  Exported PNG: {png_path}")
        print(f"  File exists: {os.path.exists(png_path)}")
        
        # Check metadata file
        metadata_path = png_path.replace('.png', '_metadata.json')
        print(f"  Metadata exists: {os.path.exists(metadata_path)}")
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"  Metadata keys: {list(metadata.keys())}")
        
        # ========================================================================
        # Test 2: Export RLE
        # ========================================================================
        print("\n2. Testing export_rle()...")
        print("-" * 80)
        
        rle_path = exporter.export_rle(
            mask=mask,
            filename="test_pneumonia",
            metadata={'patient_id': 'P12345'}
        )
        
        print(f"  Exported RLE: {rle_path}")
        print(f"  File exists: {os.path.exists(rle_path)}")
        
        if os.path.exists(rle_path):
            with open(rle_path, 'r') as f:
                rle_data = json.load(f)
            print(f"  RLE keys: {list(rle_data.keys())}")
            print(f"  RLE counts length: {len(rle_data['rle']['counts'])}")
        
        # ========================================================================
        # Test 3: Export COCO JSON
        # ========================================================================
        print("\n3. Testing export_coco_json()...")
        print("-" * 80)
        
        coco_annotation = exporter.export_coco_json(
            mask=mask,
            image_id=1,
            annotation_id=1,
            image_filename="test_image.png",
            image_width=512,
            image_height=512
        )
        
        print(f"  COCO annotation keys: {list(coco_annotation.keys())}")
        print(f"  Image ID: {coco_annotation['image_id']}")
        print(f"  Category: {coco_annotation['category_name']}")
        print(f"  Bbox: {coco_annotation['bbox']}")
        print(f"  Area: {coco_annotation['area']}")
        
        # ========================================================================
        # Test 4: Batch export
        # ========================================================================
        print("\n4. Testing export_batch()...")
        print("-" * 80)
        
        # Create multiple masks
        mask2_array = np.zeros((512, 512), dtype=np.uint8)
        mask2_array[250:350, 300:400] = 1
        
        mask2 = SegmentationMask(
            mask=mask2_array,
            confidence=0.75,
            bbox=(300, 250, 400, 350),
            disease_name="Infiltration",
            area_pixels=10000,
            area_percentage=12.0,
            severity_level="mild"
        )
        
        masks = [mask, mask2]
        
        exported_files = exporter.export_batch(
            masks=masks,
            base_filename="batch_test",
            formats=['png', 'rle'],
            metadata={'patient_id': 'P12345'}
        )
        
        print(f"  Exported formats: {list(exported_files.keys())}")
        for fmt, files in exported_files.items():
            print(f"    {fmt}: {len(files)} files")
            for file_path in files:
                print(f"      - {os.path.basename(file_path)}")
        
        # ========================================================================
        # Test 5: Create COCO dataset
        # ========================================================================
        print("\n5. Testing create_coco_dataset()...")
        print("-" * 80)
        
        masks_by_image = {
            'image_001': [mask, mask2],
            'image_002': [mask]
        }
        
        image_info = {
            'image_001': {'filename': 'xray_001.png', 'width': 512, 'height': 512},
            'image_002': {'filename': 'xray_002.png', 'width': 512, 'height': 512}
        }
        
        coco_path = exporter.create_coco_dataset(
            masks_by_image=masks_by_image,
            image_info=image_info,
            output_filename="test_coco_dataset.json"
        )
        
        print(f"  COCO dataset: {coco_path}")
        print(f"  File exists: {os.path.exists(coco_path)}")
        
        if os.path.exists(coco_path):
            with open(coco_path, 'r') as f:
                coco_data = json.load(f)
            print(f"  Images: {len(coco_data['images'])}")
            print(f"  Annotations: {len(coco_data['annotations'])}")
            print(f"  Categories: {len(coco_data['categories'])}")
        
        # ========================================================================
        # Cleanup
        # ========================================================================
        print("\n6. Cleanup test files...")
        print("-" * 80)
        
        import shutil
        if os.path.exists(test_output_dir):
            shutil.rmtree(test_output_dir)
            print(f"  Removed test directory: {test_output_dir}")
        
        print("\n" + "=" * 80)
        print("✓ Mask_Exporter test successful!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

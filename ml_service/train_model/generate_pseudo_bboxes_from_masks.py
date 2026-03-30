"""
Generate pseudo bounding boxes from segmentation masks for RSNA Pneumonia dataset.
This script processes mask images and creates bounding boxes around lung regions.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
import logging
from tqdm import tqdm
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PseudoBBoxGenerator:
    """Generate pseudo bounding boxes from segmentation masks."""
    
    def __init__(
        self,
        masks_dir: str,
        images_dir: str,
        output_csv: str,
        min_area: int = 1000,
        merge_threshold: float = 0.3,
        padding: int = 10
    ):
        """
        Initialize the generator.
        
        Args:
            masks_dir: Directory containing mask images
            images_dir: Directory containing original images
            output_csv: Path to save the output CSV
            min_area: Minimum contour area to consider (pixels)
            merge_threshold: IoU threshold for merging nearby boxes
            padding: Padding to add around detected regions (pixels)
        """
        self.masks_dir = Path(masks_dir)
        self.images_dir = Path(images_dir)
        self.output_csv = Path(output_csv)
        self.min_area = min_area
        self.merge_threshold = merge_threshold
        self.padding = padding
        
        self.stats = {
            'total_images': 0,
            'images_with_boxes': 0,
            'total_boxes': 0,
            'skipped_images': 0,
            'errors': []
        }
    
    def process_mask(self, mask_path: Path) -> List[Dict]:
        """
        Process a single mask and extract bounding boxes.
        
        Args:
            mask_path: Path to the mask image
            
        Returns:
            List of bounding box dictionaries
        """
        try:
            # Read mask
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                logger.warning(f"Could not read mask: {mask_path}")
                return []
            
            # Get image dimensions
            height, width = mask.shape
            
            # Threshold mask (in case it's not binary)
            _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            # Find contours
            contours, _ = cv2.findContours(
                binary_mask, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            # Extract bounding boxes from contours
            boxes = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_area:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # Add padding
                x = max(0, x - self.padding)
                y = max(0, y - self.padding)
                w = min(width - x, w + 2 * self.padding)
                h = min(height - y, h + 2 * self.padding)
                
                # Normalize coordinates to [0, 1]
                boxes.append({
                    'x': x / width,
                    'y': y / height,
                    'w': w / width,
                    'h': h / height,
                    'x_abs': x,
                    'y_abs': y,
                    'w_abs': w,
                    'h_abs': h,
                    'area': area,
                    'confidence': 1.0  # Pseudo boxes have confidence 1.0
                })
            
            # Merge overlapping boxes
            if len(boxes) > 1:
                boxes = self._merge_boxes(boxes)
            
            return boxes
            
        except Exception as e:
            logger.error(f"Error processing mask {mask_path}: {e}")
            self.stats['errors'].append(str(mask_path))
            return []
    
    def _merge_boxes(self, boxes: List[Dict]) -> List[Dict]:
        """
        Merge overlapping bounding boxes.
        
        Args:
            boxes: List of bounding box dictionaries
            
        Returns:
            List of merged bounding boxes
        """
        if len(boxes) <= 1:
            return boxes
        
        # Sort by area (largest first)
        boxes = sorted(boxes, key=lambda x: x['area'], reverse=True)
        
        merged = []
        used = set()
        
        for i, box1 in enumerate(boxes):
            if i in used:
                continue
            
            # Start with current box
            merged_box = box1.copy()
            used.add(i)
            
            # Check for overlaps with remaining boxes
            for j, box2 in enumerate(boxes[i+1:], start=i+1):
                if j in used:
                    continue
                
                iou = self._calculate_iou(box1, box2)
                if iou > self.merge_threshold:
                    # Merge boxes
                    merged_box = self._merge_two_boxes(merged_box, box2)
                    used.add(j)
            
            merged.append(merged_box)
        
        return merged
    
    def _calculate_iou(self, box1: Dict, box2: Dict) -> float:
        """Calculate IoU between two boxes."""
        x1_min = box1['x']
        y1_min = box1['y']
        x1_max = box1['x'] + box1['w']
        y1_max = box1['y'] + box1['h']
        
        x2_min = box2['x']
        y2_min = box2['y']
        x2_max = box2['x'] + box2['w']
        y2_max = box2['y'] + box2['h']
        
        # Intersection
        x_inter_min = max(x1_min, x2_min)
        y_inter_min = max(y1_min, y2_min)
        x_inter_max = min(x1_max, x2_max)
        y_inter_max = min(y1_max, y2_max)
        
        if x_inter_max <= x_inter_min or y_inter_max <= y_inter_min:
            return 0.0
        
        inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)
        
        # Union
        box1_area = box1['w'] * box1['h']
        box2_area = box2['w'] * box2['h']
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _merge_two_boxes(self, box1: Dict, box2: Dict) -> Dict:
        """Merge two boxes into one."""
        x_min = min(box1['x'], box2['x'])
        y_min = min(box1['y'], box2['y'])
        x_max = max(box1['x'] + box1['w'], box2['x'] + box2['w'])
        y_max = max(box1['y'] + box1['h'], box2['y'] + box2['h'])
        
        return {
            'x': x_min,
            'y': y_min,
            'w': x_max - x_min,
            'h': y_max - y_min,
            'area': (x_max - x_min) * (y_max - y_min),
            'confidence': max(box1['confidence'], box2['confidence'])
        }
    
    def generate_all(self) -> pd.DataFrame:
        """
        Generate pseudo bounding boxes for all masks.
        
        Returns:
            DataFrame with bounding box information
        """
        logger.info(f"Scanning masks in {self.masks_dir}")
        mask_files = sorted(self.masks_dir.glob("*.png"))
        
        if not mask_files:
            logger.error(f"No mask files found in {self.masks_dir}")
            return pd.DataFrame()
        
        logger.info(f"Found {len(mask_files)} mask files")
        self.stats['total_images'] = len(mask_files)
        
        results = []
        
        for mask_path in tqdm(mask_files, desc="Processing masks"):
            # Get corresponding image ID
            image_id = mask_path.stem
            image_path = self.images_dir / f"{image_id}.png"
            
            # Check if image exists
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                self.stats['skipped_images'] += 1
                continue
            
            # Process mask
            boxes = self.process_mask(mask_path)
            
            if boxes:
                self.stats['images_with_boxes'] += 1
                self.stats['total_boxes'] += len(boxes)
                
                for idx, box in enumerate(boxes):
                    results.append({
                        'image_id': image_id,
                        'image_path': str(image_path),
                        'mask_path': str(mask_path),
                        'box_id': idx,
                        'x_norm': box['x'],
                        'y_norm': box['y'],
                        'w_norm': box['w'],
                        'h_norm': box['h'],
                        'x_abs': box.get('x_abs', 0),
                        'y_abs': box.get('y_abs', 0),
                        'w_abs': box.get('w_abs', 0),
                        'h_abs': box.get('h_abs', 0),
                        'area': box['area'],
                        'confidence': box['confidence'],
                        'source': 'pseudo_mask'
                    })
        
        df = pd.DataFrame(results)
        
        # Save to CSV
        if not df.empty:
            self.output_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.output_csv, index=False)
            logger.info(f"Saved {len(df)} bounding boxes to {self.output_csv}")
        
        # Print statistics
        self._print_stats()
        
        return df
    
    def _print_stats(self):
        """Print generation statistics."""
        logger.info("=" * 60)
        logger.info("PSEUDO BOUNDING BOX GENERATION STATISTICS")
        logger.info("=" * 60)
        logger.info(f"Total images processed: {self.stats['total_images']}")
        logger.info(f"Images with boxes: {self.stats['images_with_boxes']}")
        logger.info(f"Images without boxes: {self.stats['total_images'] - self.stats['images_with_boxes']}")
        logger.info(f"Total boxes generated: {self.stats['total_boxes']}")
        logger.info(f"Skipped images: {self.stats['skipped_images']}")
        logger.info(f"Errors: {len(self.stats['errors'])}")
        
        if self.stats['images_with_boxes'] > 0:
            avg_boxes = self.stats['total_boxes'] / self.stats['images_with_boxes']
            logger.info(f"Average boxes per image: {avg_boxes:.2f}")
        
        logger.info("=" * 60)


def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate pseudo bounding boxes from masks')
    parser.add_argument('--masks-dir', type=str, default='data/dl/Training/Masks',
                       help='Directory containing mask images')
    parser.add_argument('--images-dir', type=str, default='data/dl/Training/Images',
                       help='Directory containing original images')
    parser.add_argument('--output-csv', type=str, default='data/dl/pseudo_bboxes.csv',
                       help='Output CSV file path')
    parser.add_argument('--min-area', type=int, default=1000,
                       help='Minimum contour area (pixels)')
    parser.add_argument('--merge-threshold', type=float, default=0.3,
                       help='IoU threshold for merging boxes')
    parser.add_argument('--padding', type=int, default=10,
                       help='Padding around boxes (pixels)')
    
    args = parser.parse_args()
    
    generator = PseudoBBoxGenerator(
        masks_dir=args.masks_dir,
        images_dir=args.images_dir,
        output_csv=args.output_csv,
        min_area=args.min_area,
        merge_threshold=args.merge_threshold,
        padding=args.padding
    )
    
    df = generator.generate_all()
    
    if not df.empty:
        logger.info(f"Successfully generated {len(df)} pseudo bounding boxes")
        logger.info(f"Output saved to: {args.output_csv}")
    else:
        logger.error("No bounding boxes were generated")


if __name__ == "__main__":
    main()

"""
Visualize YOLO format labels on images

This script draws bounding boxes on images to verify labeling quality
"""

import cv2
import numpy as np
from pathlib import Path
import random
import sys

# Colors for each class (BGR format)
COLORS = [
    (0, 0, 255),      # Red
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 255, 255),    # Yellow
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Cyan
    (128, 0, 128),    # Purple
    (255, 165, 0),    # Orange
    (0, 128, 128),    # Teal
    (128, 128, 0),    # Olive
]


def visualize_labels(images_dir="data/for_labeling/images",
                     labels_dir="data/for_labeling/labels",
                     classes_file="data/for_labeling/classes.txt",
                     output_dir="data/for_labeling/visualized",
                     num_samples=10):
    """
    Visualize YOLO labels on images
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing labels
        classes_file: File containing class names
        output_dir: Directory to save visualized images
        num_samples: Number of random samples to visualize
    """
    
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    classes_file = Path(classes_file)
    output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("VISUALIZING YOLO LABELS")
    print("=" * 80)
    
    # Load classes
    if not classes_file.exists():
        print(f"❌ Classes file not found: {classes_file}")
        return
    
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]
    
    print(f"\n📋 Classes: {len(classes)}")
    
    # Get labeled images
    label_files = list(labels_dir.glob("*.txt"))
    
    if not label_files:
        print(f"❌ No label files found in {labels_dir}")
        return
    
    print(f"📊 Found {len(label_files)} labeled images")
    
    # Sample random images
    if len(label_files) > num_samples:
        label_files = random.sample(label_files, num_samples)
    
    print(f"🎨 Visualizing {len(label_files)} samples...")
    
    for label_file in label_files:
        # Find corresponding image
        image_name = label_file.stem
        
        # Try different extensions
        image_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            potential_path = images_dir / f"{image_name}{ext}"
            if potential_path.exists():
                image_path = potential_path
                break
        
        if not image_path:
            print(f"⚠️  Image not found for label: {label_file.name}")
            continue
        
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"⚠️  Failed to read image: {image_path}")
            continue
        
        h, w = image.shape[:2]
        
        # Read labels
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        # Draw bounding boxes
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            try:
                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:])
                
                # Convert YOLO format to pixel coordinates
                x_center_px = int(x_center * w)
                y_center_px = int(y_center * h)
                width_px = int(width * w)
                height_px = int(height * h)
                
                # Calculate top-left and bottom-right corners
                x1 = int(x_center_px - width_px / 2)
                y1 = int(y_center_px - height_px / 2)
                x2 = int(x_center_px + width_px / 2)
                y2 = int(y_center_px + height_px / 2)
                
                # Get class name and color
                class_name = classes[class_id] if class_id < len(classes) else f"Class_{class_id}"
                color = COLORS[class_id % len(COLORS)]
                
                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                label_text = f"{class_name}"
                (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(image, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
                
                # Draw label text
                cv2.putText(image, label_text, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            except Exception as e:
                print(f"⚠️  Error processing box in {label_file.name}: {str(e)}")
                continue
        
        # Save visualized image
        output_path = output_dir / f"{image_name}_labeled.jpg"
        cv2.imwrite(str(output_path), image)
        print(f"   ✅ {output_path.name}")
    
    print(f"\n✅ Saved {len(label_files)} visualized images to {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    num_samples = 10
    
    if len(sys.argv) > 1:
        try:
            num_samples = int(sys.argv[1])
        except ValueError:
            print(f"Invalid number: {sys.argv[1]}, using default: 10")
    
    visualize_labels(num_samples=num_samples)

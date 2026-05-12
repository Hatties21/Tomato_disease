"""
Check and validate YOLO format labels

This script:
1. Counts labeled images
2. Validates label format
3. Shows statistics per class
4. Detects common errors
"""

from pathlib import Path
from collections import defaultdict
import sys

def check_labels(labels_dir="data/for_labeling/labels", 
                 images_dir="data/for_labeling/images",
                 classes_file="data/for_labeling/classes.txt"):
    """
    Check YOLO format labels
    
    Args:
        labels_dir: Directory containing .txt label files
        images_dir: Directory containing images
        classes_file: File containing class names
    """
    
    labels_dir = Path(labels_dir)
    images_dir = Path(images_dir)
    classes_file = Path(classes_file)
    
    print("=" * 80)
    print("CHECKING YOLO LABELS")
    print("=" * 80)
    
    # Load classes
    if not classes_file.exists():
        print(f"❌ Classes file not found: {classes_file}")
        return
    
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]
    
    print(f"\n📋 Classes ({len(classes)}):")
    for i, cls in enumerate(classes):
        print(f"   {i}: {cls}")
    
    # Count images
    image_files = list(images_dir.glob("*.jpg")) + \
                  list(images_dir.glob("*.jpeg")) + \
                  list(images_dir.glob("*.png")) + \
                  list(images_dir.glob("*.JPG"))
    
    total_images = len(image_files)
    
    # Count labels
    label_files = list(labels_dir.glob("*.txt"))
    total_labels = len(label_files)
    
    print(f"\n📊 Statistics:")
    print(f"   Total images: {total_images}")
    print(f"   Labeled images: {total_labels}")
    print(f"   Unlabeled images: {total_images - total_labels}")
    print(f"   Progress: {total_labels/total_images*100:.1f}%")
    
    # Analyze labels
    print(f"\n🔍 Analyzing labels...")
    
    class_counts = defaultdict(int)
    bbox_counts = defaultdict(int)
    errors = []
    
    for label_file in label_files:
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            if not lines:
                errors.append(f"Empty label file: {label_file.name}")
                continue
            
            bbox_counts[label_file.name] = len(lines)
            
            for line_num, line in enumerate(lines, 1):
                parts = line.strip().split()
                
                if len(parts) != 5:
                    errors.append(
                        f"{label_file.name}:{line_num} - "
                        f"Invalid format (expected 5 values, got {len(parts)})"
                    )
                    continue
                
                try:
                    class_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                    
                    # Validate class_id
                    if class_id < 0 or class_id >= len(classes):
                        errors.append(
                            f"{label_file.name}:{line_num} - "
                            f"Invalid class_id {class_id} (must be 0-{len(classes)-1})"
                        )
                        continue
                    
                    # Validate coordinates (must be 0-1)
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                        errors.append(
                            f"{label_file.name}:{line_num} - "
                            f"Coordinates out of range (must be 0-1): "
                            f"x={x:.3f}, y={y:.3f}, w={w:.3f}, h={h:.3f}"
                        )
                        continue
                    
                    # Count class
                    class_counts[class_id] += 1
                    
                except ValueError as e:
                    errors.append(
                        f"{label_file.name}:{line_num} - "
                        f"Invalid number format: {str(e)}"
                    )
        
        except Exception as e:
            errors.append(f"Error reading {label_file.name}: {str(e)}")
    
    # Print class distribution
    print(f"\n📈 Class Distribution:")
    print(f"   {'Class':<30} {'Count':<10} {'%':<10}")
    print(f"   {'-'*50}")
    
    total_boxes = sum(class_counts.values())
    
    for i, cls in enumerate(classes):
        count = class_counts.get(i, 0)
        percentage = (count / total_boxes * 100) if total_boxes > 0 else 0
        print(f"   {cls:<30} {count:<10} {percentage:>6.1f}%")
    
    print(f"   {'-'*50}")
    print(f"   {'TOTAL':<30} {total_boxes:<10} {'100.0%':<10}")
    
    # Print bbox statistics
    print(f"\n📦 Bounding Boxes per Image:")
    if bbox_counts:
        avg_boxes = sum(bbox_counts.values()) / len(bbox_counts)
        max_boxes = max(bbox_counts.values())
        min_boxes = min(bbox_counts.values())
        
        print(f"   Average: {avg_boxes:.1f}")
        print(f"   Min: {min_boxes}")
        print(f"   Max: {max_boxes}")
        
        # Find images with most boxes
        top_images = sorted(bbox_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\n   Top 5 images with most boxes:")
        for img, count in top_images:
            print(f"      {img}: {count} boxes")
    
    # Print errors
    if errors:
        print(f"\n⚠️  Errors Found ({len(errors)}):")
        for error in errors[:20]:  # Show first 20 errors
            print(f"   - {error}")
        
        if len(errors) > 20:
            print(f"   ... and {len(errors) - 20} more errors")
    else:
        print(f"\n✅ No errors found!")
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    
    if total_labels < total_images:
        remaining = total_images - total_labels
        print(f"   - Label {remaining} more images ({remaining/total_images*100:.1f}% remaining)")
    
    if total_boxes < 500:
        print(f"   - Need more boxes for training (current: {total_boxes}, recommended: 500+)")
    
    # Check class imbalance
    if class_counts:
        max_count = max(class_counts.values())
        min_count = min(class_counts.values()) if class_counts else 0
        
        if max_count > 0 and min_count > 0:
            imbalance_ratio = max_count / min_count
            if imbalance_ratio > 5:
                print(f"   - Class imbalance detected (ratio: {imbalance_ratio:.1f}:1)")
                print(f"     Consider labeling more images for underrepresented classes")
    
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        check_labels(labels_dir=sys.argv[1])
    else:
        check_labels()

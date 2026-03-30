"""
Test dataset preparation
"""
import pandas as pd
from pathlib import Path

# Paths
DATA_DIR = Path('..') / 'data'
BBOX_CSV = DATA_DIR / 'images_001' / 'BBox_List_2017.csv'
IMAGES_DIR = DATA_DIR / 'images_001'

print(f"Reading {BBOX_CSV}...")
bbox_df = pd.read_csv(BBOX_CSV)
print(f"Total rows: {len(bbox_df)}")

# Get unique images
images_with_boxes = bbox_df['Image Index'].unique()
print(f"Images with bboxes: {len(images_with_boxes)}")

# Test finding first 5 images
print("\nTesting image search:")
for i, img_name in enumerate(images_with_boxes[:5]):
    found = False
    for subfolder in IMAGES_DIR.glob('images_*'):
        potential_path = subfolder / img_name
        if potential_path.exists():
            print(f"✓ Found: {img_name} in {subfolder.name}")
            found = True
            break
    if not found:
        print(f"✗ NOT FOUND: {img_name}")

print("\nSubfolders:")
for subfolder in IMAGES_DIR.glob('images_*'):
    count = len(list(subfolder.glob('*.png')))
    print(f"  {subfolder.name}: {count} images")

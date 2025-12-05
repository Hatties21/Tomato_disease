#!/usr/bin/env python3
# Test với OCR text thực tế từ screenshot

import json
import sys
sys.path.insert(0, '.')

from parse_fields import parse_text

# OCR text từ screenshot (có vẻ bị cắt ngắn)
test_text = """
HỒ SƠ XÉT NGHIỆM

Tên: Trần Thị B

Giới tính: Nữ

Tuổi: 45

MRN: BN002

Đường huyết: 12.4 mmol/L

Cholesterol: 250 mg/dL
"""

print("=== Testing Real OCR ===")
print(f"Input text:\n{test_text}\n")

fields, warnings = parse_text(test_text)

print("=== Parsed Fields ===")
for key, val in sorted(fields.items()):
    print(f"  {key}: {val}")

print(f"\nTotal fields: {len(fields)}")

print("\n=== Warnings ===")
for w in warnings:
    print(f"- {w}")

# Test với text đầy đủ hơn
full_text = """
HỒ SƠ XÉT NGHIỆM

Tên: Trần Thị B
Giới tính: Nữ
Tuổi: 45
MRN: BN002

Đường huyết: 12.4 mmol/L
Cholesterol: 250 mg/dL
BMI: 31.2
bu: 28
sod: 140
pot: 4.1
alamine_aminotransferase: 30
aspartate_aminotransferase: 28
albumin: 4
sc: 0.9
"""

print("\n\n=== Testing Full Text ===")
print(f"Input text:\n{full_text}\n")

fields2, warnings2 = parse_text(full_text)

print("=== Parsed Fields ===")
for key, val in sorted(fields2.items()):
    print(f"  {key}: {val}")

print(f"\nTotal fields: {len(fields2)}")

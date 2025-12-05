#!/usr/bin/env python3
# Test parser với OCR text mẫu

import json
import sys
sys.path.insert(0, '.')

from parse_fields import parse_text

# OCR text từ hoso_test2.pdf
test_text = """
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
"""

print("=== Testing Parser ===")
print(f"Input text:\n{test_text}\n")

fields, warnings = parse_text(test_text)

print("=== Parsed Fields ===")
print(json.dumps(fields, indent=2))

print("\n=== Warnings ===")
for w in warnings:
    print(f"- {w}")

print("\n=== Expected Fields ===")
expected = {
    "Age": 45,
    "Gender": 0,  # Nữ
    "Glucose": 223.2,  # 12.4 mmol/L * 18
    "Cholesterol": 250,
    "BMI": 31.2,
    "bu": 28,
    "sod": 140,
    "pot": 4.1,
    "alamine_aminotransferase": 30,
    "aspartate_aminotransferase": 28
}

print(json.dumps(expected, indent=2))

print("\n=== Comparison ===")
for key in expected:
    if key in fields:
        if abs(fields[key] - expected[key]) < 0.1:
            print(f"✅ {key}: {fields[key]} (expected {expected[key]})")
        else:
            print(f"⚠️ {key}: {fields[key]} (expected {expected[key]}) - MISMATCH")
    else:
        print(f"❌ {key}: MISSING (expected {expected[key]})")

print("\n=== Extra Fields ===")
for key in fields:
    if key not in expected:
        print(f"➕ {key}: {fields[key]}")

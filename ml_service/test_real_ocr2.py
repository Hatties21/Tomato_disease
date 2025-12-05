#!/usr/bin/env python3
# Test với OCR text thực tế từ backend logs

import json
import sys
sys.path.insert(0, '.')

from parse_fields import parse_text

# OCR text từ backend logs
test_text = """
HÒ SƠ XÉT NGHIỆM BỆNH NHÂN

Tên: Nguyễn Văn A
Giới tính: Nam
Tuổi: 52

MRN: BN001

-- XÉT NGHIỆM MÁU ---

Đường huyết: 6.8 mmol/L
Cholesterol toàn phần: 220 mg/dL
Huyết áp: 145 mmHg

BMI: 28.5

Creatinine: 1.2 mg/dL
Ure máu: 35 mg/dL
Sodium: 138 mEq/L
Potassium: 4.2 mEq/L
Hemoglobin: 13.5 g/dL

Bilirubin toàn phần: 1.3 mg/dL
Bilirubin trực tiếp: 0.4 mg/dL
ALT (SGPT): 42

AST (SGOT): 38

Albumin: 3.8 g/dL

Tỉ lệ A/G: 1.1

—- TIÊN SỬ & LÂM SÀNG —-
Tăng huyết áp: Có
Tiểu đường: Không


=== PAGE BREAK ===

Bệnh mạch vành: Không
Phù: Không

Thiếu máu: Không

Hút thuốc: Đang hút
Hôn nhân: Đã kết hôn
Nghề nghiệp: Tư nhân
Nơi ở: Thành thị

Bệnh tim: 0
"""

print("=== Testing Real OCR from Backend ===")
print(f"Input text length: {len(test_text)} chars\n")

fields, warnings = parse_text(test_text)

print("=== Parsed Fields ===")
for key, val in sorted(fields.items()):
    print(f"  {key}: {val}")

print(f"\nTotal fields: {len(fields)}")

print("\n=== Expected Fields ===")
expected = {
    "Age": 52,
    "Gender": 1,  # Nam
    "Glucose": 122.4,  # 6.8 mmol/L * 18
    "Cholesterol": 220,
    "RestingBP": 145,
    "BMI": 28.5,
    "sc": 1.2,  # Creatinine
    "bu": 35,  # Ure máu
    "sod": 138,  # Sodium
    "pot": 4.2,  # Potassium
    "hemo": 13.5,  # Hemoglobin
    "total_bilirubin": 1.3,
    "direct_bilirubin": 0.4,
    "alamine_aminotransferase": 42,  # ALT
    "aspartate_aminotransferase": 38,  # AST
    "albumin": 3.8,
    "albumin_and_globulin_ratio": 1.1,
    "htn": 1,  # Tăng huyết áp: Có
    "dm": 0,  # Tiểu đường: Không
    "cad": 0,  # Bệnh mạch vành: Không
    "pe": 0,  # Phù: Không
    "ane": 0,  # Thiếu máu: Không
}

print(json.dumps(expected, indent=2, ensure_ascii=False))

print("\n=== Comparison ===")
missing = []
for key in expected:
    if key in fields:
        if abs(fields[key] - expected[key]) < 0.1:
            print(f"✅ {key}: {fields[key]} (expected {expected[key]})")
        else:
            print(f"⚠️ {key}: {fields[key]} (expected {expected[key]}) - MISMATCH")
    else:
        print(f"❌ {key}: MISSING (expected {expected[key]})")
        missing.append(key)

print("\n=== Extra Fields ===")
for key in fields:
    if key not in expected:
        print(f"➕ {key}: {fields[key]}")

print(f"\n=== Summary ===")
print(f"Parsed: {len(fields)}/{len(expected)} fields")
print(f"Success rate: {len(fields)/len(expected)*100:.1f}%")
if missing:
    print(f"\nMissing fields: {', '.join(missing)}")

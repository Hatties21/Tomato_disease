import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

# ==== (1) ĐƯỜNG DẪN FILE CSV ====
csv_path = r'C:\Do_An_Tot_Nghiep\data\Indian Liver Patient Dataset (ILPD).csv'  # Sửa lại nếu cần

df = pd.read_csv(csv_path)

# ==== (2) CHUẨN HÓA TÊN CỘT ====
df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()

# ==== (3) ÁNH XẠ CỘT FEATURE ====
feature_aliases = {
    'age': ['age'],
    'gender': ['gender'],
    'total_bilirubin': ['tot_bilirubin', 'total_bilirubin'],
    'direct_bilirubin': ['direct_bilirubin'],
    'alkaline_phosphotase': ['alkphos', 'alkaline_phosphotase', 'alkaline_phosphatase'],
    'alamine_aminotransferase': ['sgpt', 'alt', 'alamine_aminotransferase'],
    'aspartate_aminotransferase': ['sgot', 'ast', 'aspartate_aminotransferase'],
    'total_proteins': ['tot_proteins', 'total_proteins', 'tot_protiens'],
    'albumin': ['albumin'],
    'albumin_and_globulin_ratio': ['ag_ratio', 'albumin_and_globulin_ratio']
}

col_map = {}
for std, aliases in feature_aliases.items():
    for alias in aliases:
        if alias in df.columns:
            col_map[alias] = std
            break
    else:
        raise KeyError(f"Thiếu cột feature cho '{std}'. Các cột hiện có: {df.columns.tolist()}")
# Đổi tên thành chuẩn
df = df.rename(columns=col_map)

# ==== (4) XỬ LÝ DỮ LIỆU ====
# Loại bỏ dòng thiếu albumin_and_globulin_ratio
df = df.dropna(subset=['albumin_and_globulin_ratio']).reset_index(drop=True)

# Map gender thành số (male=1, female=0)
df['gender'] = df['gender'].str.lower().map({'male': 1, 'female': 0})
if df['gender'].isnull().any():
    invalid = df.loc[df['gender'].isnull(), 'gender'].unique()
    raise ValueError(f"Có giá trị gender không hợp lệ sau mapping: {invalid}")

# ==== (5) TẠO TARGET ====
dataset_aliases = ['dataset', 'is_patient']
dataset_col = next((c for c in df.columns if c in dataset_aliases), None)
if not dataset_col:
    raise KeyError(f"Không tìm thấy cột target trong file CSV. Các cột hiện có: {df.columns.tolist()}")
df['target'] = df[dataset_col].apply(lambda x: 1 if x == 1 else 0)

# ==== (6) CHUẨN BỊ DỮ LIỆU ====
feature_list = list(feature_aliases.keys())
X = df[feature_list]
y = df['target']

# ==== (7) SPLIT TRAIN/VAL ====
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ==== (8) IMPUTE & SCALE ====
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)

X_train_sc = scaler.fit_transform(X_train_imp)
X_val_sc = scaler.transform(X_val_imp)

# ==== (9) TRAIN MODEL ====
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_sc, y_train)

# ==== (10) ĐÁNH GIÁ ====
y_pred = model.predict(X_val_sc)
y_proba = model.predict_proba(X_val_sc)[:, 1]
print("=== Classification Report ===")
print(classification_report(y_val, y_pred))
print(f"ROC AUC: {roc_auc_score(y_val, y_proba):.4f}")

# ==== (11) LƯU MODEL ====
os.makedirs('models', exist_ok=True)
joblib.dump(model, os.path.join('models', 'liver_model.pkl'))
print("Saved model to models/liver_model.pkl")

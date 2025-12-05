import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

def train_multi_disease(data_paths, model_path='multi_disease_model.pkl',
                        imputer_path='imputer.pkl', scaler_path='scaler.pkl'):
    """
    data_paths: dict, {
        'diabetes': r'C:\Do_An_Tot_Nghiep\data\diabetes.csv',
        'heart':    r'C:\Do_An_Tot_Nghiep\data\heart.csv',
        'liver':    r'C:\Do_An_Tot_Nghiep\data\Indian Liver Patient Dataset (ILPD).csv',
        'ckd':      r'C:\Do_An_Tot_Nghiep\data\kidney_disease.csv',
        'hypertension': r'C:\Do_An_Tot_Nghiep\data\hypertension_dataset.csv',
        'stroke':   r'C:\Do_An_Tot_Nghiep\data\\healthcare-dataset-stroke-data.csv',
        'anemia':   r'C:\Do_An_Tot_Nghiep\data\diagnosed_cbc_data_v4.csv'   
    }
    """
    dfs = []
    label_cols = []
    for disease, path in data_paths.items():
        df = pd.read_csv(path)

        # Xử lý từng bệnh để đồng bộ trường nhãn
        if disease == 'hypertension':
            if 'Has_Hypertension' in df.columns:
                df = df.rename(columns={'Has_Hypertension': 'hypertension'})
            label = 'label_hypertension'
            df[label] = 1

        elif disease == 'ckd':
            if 'classification' in df.columns:
                label = 'label_ckd'
                df[label] = df['classification']
            else:
                raise ValueError("CKD file thiếu trường 'classification'")

        elif disease == 'stroke':
            if 'stroke' in df.columns:
                label = 'label_stroke'
                df[label] = df['stroke']
            else:
                raise ValueError("Stroke file thiếu trường 'stroke'")

        elif disease == 'anemia':
            # CBC dataset: Healthy=0, Anemia=1
            if 'Diagnosis' in df.columns:
                df['label_anemia'] = df['Diagnosis'].apply(
                    lambda x: 0 if str(x).strip().lower() == 'healthy' else 1
                )
                label = 'label_anemia'
            else:
                raise ValueError("Anemia file thiếu cột 'Diagnosis'")

        else:
            label = f'label_{disease}'
            df[label] = 1

        dfs.append(df)
        label_cols.append(label)

    # 2. Kết hợp và gán nhãn 0 cho các dòng không có bệnh
    data = pd.concat(dfs, sort=False).reset_index(drop=True)
    for lbl in label_cols:
        data[lbl] = data[lbl].fillna(0)

    # 3. Lấy feature chung
    feature_cols = [c for c in data.columns if not c.startswith('label_')]
    X = data[feature_cols].values
    y = data[label_cols].values

    # 4. Impute và scale
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    # 5. Huấn luyện Multi-Output RandomForest
    base_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    model = MultiOutputClassifier(base_clf, n_jobs=-1)
    model.fit(X_scaled, y)

    # 6. Lưu model và các transformer
    joblib.dump(model, model_path)
    joblib.dump(imputer, imputer_path)
    joblib.dump(scaler, scaler_path)

    print("Đã huấn luyện xong model đa bệnh với các nhãn:", label_cols)
    return model, imputer, scaler

def train_and_evaluate_rf(X_train, X_test, y_train, y_test):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    return rf

if __name__ == '__main__':
    data_paths = {
        'diabetes':    r'C:\Do_An_Tot_Nghiep\data\diabetes.csv',
        'heart':       r'C:\Do_An_Tot_Nghiep\data\heart.csv',
        'liver':       r'C:\Do_An_Tot_Nghiep\data\Indian Liver Patient Dataset (ILPD).csv',
        'ckd':         r'C:\Do_An_Tot_Nghiep\data\kidney_disease.csv',
        'hypertension':r'C:\Do_An_Tot_Nghiep\data\hypertension_dataset.csv',
        'stroke':      r'C:\Do_An_Tot_Nghiep\data\healthcare-dataset-stroke-data.csv',
        'anemia':      r'C:\Do_An_Tot_Nghiep\data\diagnosed_cbc_data_v4.csv'   
    }
    train_multi_disease(data_paths)
    print("Đã huấn luyện và lưu model đa bệnh.")

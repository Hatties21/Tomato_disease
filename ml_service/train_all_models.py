"""
Script để train TẤT CẢ models một lần và lưu vào disk
Chạy script này KHI:
- Lần đầu setup project
- Có dataset mới
- Muốn retrain với hyperparameters khác
"""
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import shutil

# Import config và utility functions
from config import *
from preprocessing import load_and_clean, split_and_scale
from models import train_and_evaluate_rf

def train_disease_model(disease_name, csv_path, label_col, 
                       model_path, scaler_path, features_path):
    """
    Train một model cho bệnh cụ thể và lưu vào disk
    
    Args:
        disease_name: Tên bệnh (để log)
        csv_path: Path đến CSV dataset
        label_col: Tên cột label
        model_path: Nơi lưu trained model
        scaler_path: Nơi lưu scaler
        features_path: Nơi lưu feature names
    """
    print(f"\n{'='*60}")
    print(f"Training {disease_name}...")
    print(f"{'='*60}")
    
    try:
        # Load và clean data
        df = load_and_clean(str(csv_path))
        print(f"✓ Loaded {len(df)} samples")
        
        # Split và scale
        X_train, X_test, y_train, y_test, scaler = split_and_scale(df, label_col)
        print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Train model
        model = train_and_evaluate_rf(X_train, X_test, y_train, y_test)
        print(f"✓ Model trained")
        
        # Lấy feature names
        feature_names = list(df.drop(columns=[label_col]).columns)
        
        # Save model, scaler, features
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        joblib.dump(feature_names, features_path)
        print(f"✓ Saved to {model_path.name}")
        
        # Evaluation metrics
        from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        print(f"\n📊 Performance:")
        print(f"   Accuracy: {acc:.3f}")
        print(f"   ROC-AUC: {auc:.3f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Negative', 'Positive'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error training {disease_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def train_liver_model():
    """
    Train liver model - có preprocessing đặc biệt
    """
    print(f"\n{'='*60}")
    print(f"Training Liver Disease...")
    print(f"{'='*60}")
    
    try:
        # Load data
        df = pd.read_csv(LIVER_CSV)
        df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
        
        # Feature mapping (handle different column names)
        feature_aliases = {
            'age': ['age'],
            'gender': ['gender'],
            'total_bilirubin': ['tot_bilirubin','total_bilirubin'],
            'direct_bilirubin': ['direct_bilirubin'],
            'alkaline_phosphotase': ['alkphos','alkaline_phosphotase','alkaline_phosphatase'],
            'alamine_aminotransferase': ['sgpt','alt','alamine_aminotransferase'],
            'aspartate_aminotransferase': ['sgot','ast','aspartate_aminotransferase'],
            'total_proteins': ['tot_proteins','total_proteins','tot_protiens'],
            'albumin': ['albumin'],
            'albumin_and_globulin_ratio': ['ag_ratio','albumin_and_globulin_ratio']
        }
        
        col_map = {}
        for std, aliases in feature_aliases.items():
            for a in aliases:
                if a in df.columns:
                    col_map[a] = std
                    break
        
        df = df.rename(columns=col_map)
        df = df.dropna(subset=['albumin_and_globulin_ratio']).reset_index(drop=True)
        df['gender'] = df['gender'].str.lower().map({'male':1,'female':0})
        
        # Target column
        target_col = 'dataset' if 'dataset' in df.columns else 'is_patient'
        df['target'] = df[target_col].apply(lambda x: 1 if x == 1 else 0)
        
        features = list(feature_aliases.keys())
        X = df[features]
        y = df['target']
        
        print(f"✓ Loaded {len(df)} samples")
        
        # Impute và scale
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        
        X_train_imp = imputer.fit_transform(X_train)
        X_train_sc = scaler.fit_transform(X_train_imp)
        
        X_test_imp = imputer.transform(X_test)
        X_test_sc = scaler.transform(X_test_imp)
        
        print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Train
        model = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, 
            random_state=RF_RANDOM_STATE, 
            n_jobs=RF_N_JOBS
        )
        model.fit(X_train_sc, y_train)
        print(f"✓ Model trained")
        
        # Save (scaler bao gồm cả imputer)
        pipeline_scaler = {'imputer': imputer, 'scaler': scaler}
        joblib.dump(model, LIVER_MODEL)
        joblib.dump(pipeline_scaler, LIVER_SCALER)
        joblib.dump(features, LIVER_FEATURES)
        print(f"✓ Saved to {LIVER_MODEL.name}")
        
        # Evaluation
        from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
        y_pred = model.predict(X_test_sc)
        y_proba = model.predict_proba(X_test_sc)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        print(f"\n📊 Performance:")
        print(f"   Accuracy: {acc:.3f}")
        print(f"   ROC-AUC: {auc:.3f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Healthy', 'Disease'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error training Liver: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def copy_lung_model():
    """
    Copy lung CNN model từ data sang models folder
    """
    print(f"\n{'='*60}")
    print(f"Copying Lung X-ray CNN Model...")
    print(f"{'='*60}")
    
    try:
        if LUNG_MODEL.exists():
            shutil.copy(LUNG_MODEL, LUNG_MODEL_TRAINED)
            print(f"✓ Copied {LUNG_MODEL.name} to models/")
            return True
        else:
            print(f"⚠ Warning: {LUNG_MODEL} not found. Skipping lung model.")
            return False
    except Exception as e:
        print(f"❌ Error copying lung model: {str(e)}")
        return False


def main():
    """
    Train tất cả models
    """
    print(f"\n{'#'*60}")
    print(f"# TRAINING ALL DISEASE PREDICTION MODELS")
    print(f"# Project: {PROJECT_ROOT.name}")
    print(f"# Models will be saved to: {MODELS_DIR}")
    print(f"{'#'*60}\n")
    
    results = {}
    
    # 1. Diabetes
    results['diabetes'] = train_disease_model(
        'Diabetes',
        DIABETES_CSV,
        'Outcome',
        DIABETES_MODEL,
        DIABETES_SCALER,
        DIABETES_FEATURES
    )
    
    # 2. Heart
    results['heart'] = train_disease_model(
        'Heart Disease',
        HEART_CSV,
        'HeartDisease',
        HEART_MODEL,
        HEART_SCALER,
        HEART_FEATURES
    )
    
    # 3. Liver (special case)
    results['liver'] = train_liver_model()
    
    # 4. CKD
    results['ckd'] = train_disease_model(
        'Chronic Kidney Disease',
        CKD_CSV,
        'classification',
        CKD_MODEL,
        CKD_SCALER,
        CKD_FEATURES
    )
    
    # 5. Hypertension
    results['hypertension'] = train_disease_model(
        'Hypertension',
        HYPERTENSION_CSV,
        'Has_Hypertension',
        HYPERTENSION_MODEL,
        HYPERTENSION_SCALER,
        HYPERTENSION_FEATURES
    )
    
    # 6. Stroke
    results['stroke'] = train_disease_model(
        'Stroke',
        STROKE_CSV,
        'stroke',
        STROKE_MODEL,
        STROKE_SCALER,
        STROKE_FEATURES
    )
    
    # 7. Anemia
    results['anemia'] = train_disease_model(
        'Anemia',
        ANEMIA_CSV,
        'target',
        ANEMIA_MODEL,
        ANEMIA_SCALER,
        ANEMIA_FEATURES
    )
    
    # 8. Thyroid
    results['thyroid'] = train_disease_model(
        'Thyroid Disease',
        THYROID_CSV,
        'thyroid_disease',
        THYROID_MODEL,
        THYROID_SCALER,
        THYROID_FEATURES
    )
    
    # 9. Gout
    results['gout'] = train_disease_model(
        'Gout',
        GOUT_CSV,
        'Gout',
        GOUT_MODEL,
        GOUT_SCALER,
        GOUT_FEATURES
    )
    
    # 10. Depression (Mental Health - PHQ-9)
    results['depression'] = train_disease_model(
        'Depression (PHQ-9)',
        MENTAL_HEALTH_CSV,
        'depression_diagnosis',
        DEPRESSION_MODEL,
        DEPRESSION_SCALER,
        DEPRESSION_FEATURES
    )
    
    # 11. Anxiety (Mental Health - GAD-7)
    results['anxiety'] = train_disease_model(
        'Anxiety (GAD-7)',
        MENTAL_HEALTH_CSV,
        'anxiety_diagnosis',
        ANXIETY_MODEL,
        ANXIETY_SCALER,
        ANXIETY_FEATURES
    )
    
    # 12. Bipolar Disorder (Mental Health - MDQ)
    results['bipolar'] = train_disease_model(
        'Bipolar Disorder (MDQ)',
        BIPOLAR_ADHD_CSV,
        'bipolar_diagnosis',
        BIPOLAR_MODEL,
        BIPOLAR_SCALER,
        BIPOLAR_FEATURES
    )
    
    # 13. ADHD (Mental Health - ASRS)
    results['adhd'] = train_disease_model(
        'ADHD (ASRS)',
        BIPOLAR_ADHD_CSV,
        'adhd_diagnosis',
        ADHD_MODEL,
        ADHD_SCALER,
        ADHD_FEATURES
    )
    
    # 14. Lung X-ray (CNN - just copy)
    results['lung'] = copy_lung_model()
    
    # Summary
    print(f"\n{'='*60}")
    print(f"TRAINING SUMMARY")
    print(f"{'='*60}")
    
    for disease, success in results.items():
        status = "Success" if success else "Failed"
        print(f"{disease:20s} {status}")
    
    total = len(results)
    success_count = sum(results.values())
    
    print(f"\n{'='*60}")
    print(f"Total: {success_count}/{total} models trained successfully")
    print(f"{'='*60}\n")
    
    if success_count == total:
        print("🎉 All models trained successfully!")
        print(f"Models saved to: {MODELS_DIR}")
        print("\nYou can now start the prediction service with:")
        print("  python app.py")
    else:
        print("⚠ Some models failed to train. Check errors above.")
        sys.exit(1)


if __name__ == '__main__':
    main()

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sys

def load_and_clean(path):
    df = pd.read_csv(path)

    if 'Outcome' in df.columns:
        # Diabetes dataset
        cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            median = df.loc[df[c] != 0, c].median()
            df[c] = df[c].replace(0, median)
        return df

    elif 'HeartDisease' in df.columns:
        # Heart disease dataset
        cats = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
        df = pd.get_dummies(df, columns=cats, drop_first=True)
        return df

    elif 'classification' in df.columns:
        # CKD dataset
        df = df.drop(columns=['id'], errors='ignore')
        df['classification'] = df['classification'].replace({'ckd': 1, 'notckd': 0, 'ckd\t': 1})
        df['classification'] = pd.to_numeric(df['classification'], errors='coerce')
        df = df.dropna(subset=['classification'])
        for col in df.columns:
            if col == 'classification':
                continue
            if df[col].dtype == 'object':
                df[col] = df[col].replace('?', pd.NA)
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                except:
                    pass
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        for col in df.columns:
            if col == 'classification':
                continue
            if df[col].dtype in ['float64', 'int64']:
                median = df[col].median()
                df[col] = df[col].fillna(median)
        return df

    elif 'Has_Hypertension' in df.columns:
        # Hypertension dataset
        df['Has_Hypertension'] = df['Has_Hypertension'].replace({'Yes': 1, 'No': 0})
        df['Has_Hypertension'] = pd.to_numeric(df['Has_Hypertension'], errors='coerce')
        df = df.dropna(subset=['Has_Hypertension'])
        for col in df.columns:
            if col == 'Has_Hypertension':
                continue
            if df[col].dtype == 'object':
                df[col] = df[col].replace('?', pd.NA)
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                except:
                    pass
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        for col in df.columns:
            if col == 'Has_Hypertension':
                continue
            if df[col].dtype in ['float64', 'int64']:
                median = df[col].median()
                df[col] = df[col].fillna(median)
        return df
    
    elif 'stroke' in df.columns and 'avg_glucose_level' in df.columns:
        # Stroke dataset Kaggle
        df['gender'] = df['gender'].replace({'Male': 1, 'Female': 0, 'Other': 2})
        cats = ["work_type", "smoking_status", "Residence_type", "ever_married"]
        df = pd.get_dummies(df, columns=cats, drop_first=True)
        if 'bmi' in df.columns:
            median_bmi = df['bmi'].median()
            df['bmi'] = df['bmi'].fillna(median_bmi)
        if 'id' in df.columns:
            df = df.drop(columns=['id'])
        return df

    elif 'Diagnosis' in df.columns and 'HGB' in df.columns:
        # CBC dataset cho Anemia (binary)
        df['target'] = df['Diagnosis'].apply(
            lambda x: 0 if str(x).strip().lower() == 'healthy' else 1
        )
        df = df.drop(columns=['Diagnosis'])
        return df

    elif 'target' in df.columns and 'TSH' in df.columns:
        # Thyroid dataset
        # Drop patient_id và referral_source (không cần thiết)
        df = df.drop(columns=['patient_id', 'referral_source'], errors='ignore')
        
        # Xử lý target: chuyển thành binary (có bệnh vs không bệnh)
        # '-' = negative (healthy), các ký tự khác = positive (có bệnh)
        df['thyroid_disease'] = df['target'].apply(
            lambda x: 0 if str(x).strip() == '-' else 1
        )
        df = df.drop(columns=['target'])
        
        # Xử lý categorical columns (f/t -> 0/1, F/M -> 0/1)
        # Convert f/t columns to 0/1
        bool_cols = ['on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_meds', 
                     'sick', 'pregnant', 'thyroid_surgery', 'I131_treatment',
                     'query_hypothyroid', 'query_hyperthyroid', 'lithium', 'goitre',
                     'tumor', 'hypopituitary', 'psych', 'TSH_measured', 'T3_measured',
                     'TT4_measured', 'T4U_measured', 'FTI_measured', 'TBG_measured']
        
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].map({'f': 0, 't': 1})
        
        # Convert sex to binary
        if 'sex' in df.columns:
            df['sex'] = df['sex'].map({'F': 0, 'M': 1})
        
        # Handle missing values in numeric columns
        numeric_cols = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI', 'TBG']
        for col in numeric_cols:
            if col in df.columns:
                # Replace missing with median
                median_val = df[col].median()
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(median_val)
        
        # Drop rows with too many missing values
        df = df.dropna(thresh=len(df.columns) * 0.5)  # Keep rows with at least 50% non-null
        
        return df

    elif 'Gout' in df.columns and 'Serum_Uric_Acid' in df.columns:
        # Gout dataset (synthetic)
        # Dataset đã clean, chỉ cần ensure correct types
        
        # Ensure numeric columns
        numeric_cols = ['Age', 'BMI', 'Serum_Uric_Acid', 'Creatinine', 'BUN', 'eGFR']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Ensure binary columns are 0/1
        binary_cols = ['Gender', 'Alcohol_Use', 'Red_Meat_Intake', 'Seafood_Diet',
                      'Diuretic_Use', 'Family_History', 'Hypertension', 'Diabetes',
                      'Kidney_Disease', 'Joint_Pain', 'Swelling', 'Redness', 'Gout']
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)
        
        # No missing values (synthetic data is complete)
        return df

    elif 'depression_diagnosis' in df.columns and 'anxiety_diagnosis' in df.columns:
        # Mental Health dataset (PHQ-9 + GAD-7)
        # Dataset has both depression and anxiety labels
        
        # Ensure all question responses are 0-3 scale
        phq9_cols = [f'phq9_q{i}' for i in range(1, 10)]
        gad7_cols = [f'gad7_q{i}' for i in range(1, 8)]
        
        for col in phq9_cols + gad7_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                # Clip to valid range 0-3
                df[col] = df[col].clip(0, 3)
        
        # Calculate total scores if not already present
        if 'phq9_total' not in df.columns:
            df['phq9_total'] = df[phq9_cols].sum(axis=1)
        if 'gad7_total' not in df.columns:
            df['gad7_total'] = df[gad7_cols].sum(axis=1)
        
        # Ensure diagnosis columns are binary
        df['depression_diagnosis'] = df['depression_diagnosis'].astype(int)
        df['anxiety_diagnosis'] = df['anxiety_diagnosis'].astype(int)
        
        # Drop severity columns (they are derived from total scores)
        df = df.drop(columns=['depression_severity', 'anxiety_severity'], errors='ignore')
        
        return df

    elif 'bipolar_diagnosis' in df.columns and 'adhd_diagnosis' in df.columns:
        # Bipolar + ADHD dataset (MDQ + ASRS)
        
        # MDQ: 13 yes/no questions (0-1)
        mdq_cols = [f'mdq_q{i}' for i in range(1, 14)]
        for col in mdq_cols + ['mdq_same_time', 'mdq_problems']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').astype(int)
        
        # ASRS: 18 questions (0-4 scale)
        asrs_cols = [f'asrs_q{i}' for i in range(1, 19)]
        for col in asrs_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].clip(0, 4).astype(int)
        
        # Calculate totals if not present
        if 'mdq_total' not in df.columns:
            df['mdq_total'] = df[mdq_cols].sum(axis=1)
        if 'asrs_total' not in df.columns:
            df['asrs_total'] = df[asrs_cols].sum(axis=1)
        if 'asrs_part_a' not in df.columns:
            df['asrs_part_a'] = df[[f'asrs_q{i}' for i in range(1, 7)]].sum(axis=1)
        
        # Ensure diagnosis columns are binary
        df['bipolar_diagnosis'] = df['bipolar_diagnosis'].astype(int)
        df['adhd_diagnosis'] = df['adhd_diagnosis'].astype(int)
        
        # Drop derived columns
        df = df.drop(columns=['mdq_positive'], errors='ignore')
        
        return df

    else:
        raise ValueError(f"Unrecognized dataset columns: {df.columns.tolist()}")

def get_depression_severity(phq9_score):
    """Calculate depression severity from PHQ-9 total score"""
    if phq9_score <= 4:
        return "None", "Không có triệu chứng trầm cảm"
    elif phq9_score <= 9:
        return "Mild", "Trầm cảm nhẹ"
    elif phq9_score <= 14:
        return "Moderate", "Trầm cảm vừa"
    elif phq9_score <= 19:
        return "Moderately Severe", "Trầm cảm nặng vừa"
    else:
        return "Severe", "Trầm cảm nặng"

def get_anxiety_severity(gad7_score):
    """Calculate anxiety severity from GAD-7 total score"""
    if gad7_score <= 4:
        return "Minimal", "Lo âu tối thiểu"
    elif gad7_score <= 9:
        return "Mild", "Lo âu nhẹ"
    elif gad7_score <= 14:
        return "Moderate", "Lo âu vừa"
    else:
        return "Severe", "Lo âu nặng"

def get_bipolar_screening(mdq_total, mdq_same_time, mdq_problems):
    """
    Calculate Bipolar screening result from MDQ
    Positive if: 7+ YES answers AND same time AND moderate/serious problems
    """
    if mdq_total >= 7 and mdq_same_time == 1 and mdq_problems >= 2:
        return "Positive", "Dương tính - Cần đánh giá thêm"
    else:
        return "Negative", "Âm tính"

def get_adhd_severity(asrs_total, asrs_part_a):
    """
    Calculate ADHD severity from ASRS scores
    Part A (first 6 questions) is most important
    Positive if: Part A has 4+ items scored 3-4 (Often/Very Often)
    """
    # Estimate based on total score
    if asrs_total >= 50:
        return "High", "Nguy cơ cao", "Positive"
    elif asrs_total >= 36:
        return "Moderate", "Nguy cơ vừa", "Borderline"
    elif asrs_total >= 24:
        return "Mild", "Nguy cơ thấp", "Borderline"
    else:
        return "Minimal", "Tối thiểu", "Negative"

def split_and_scale(df, label_col):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Label distribution in y_train:", y_train.value_counts().to_dict(), file=sys.stderr)
    print("Label distribution in y_test:", y_test.value_counts().to_dict(), file=sys.stderr)
    
    scaler = StandardScaler().fit(X_train)
    return (
        scaler.transform(X_train),
        scaler.transform(X_test),
        y_train,
        y_test,
        scaler
    )

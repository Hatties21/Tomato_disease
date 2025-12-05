import os
import sys
import json
import contextlib
import logging

import numpy as np
import pandas as pd
import joblib
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Import config
from config import *

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stderr)
    ]
)
logger = logging.getLogger(__name__)

def load_pretrained_models():
    """
    Load tất cả pretrained models từ disk
    KHÔNG train lại - chỉ load models đã được train bởi train_all_models.py
    
    Returns:
        dict: Dictionary chứa models, scalers, feature_names cho mỗi bệnh
    """
    logger.info("Loading pretrained models from disk...")
    
    models = {}
    
    # Define diseases và paths tương ứng
    diseases = {
        'diabetes': (DIABETES_MODEL, DIABETES_SCALER, DIABETES_FEATURES),
        'heart': (HEART_MODEL, HEART_SCALER, HEART_FEATURES),
        'liver': (LIVER_MODEL, LIVER_SCALER, LIVER_FEATURES),
        'ckd': (CKD_MODEL, CKD_SCALER, CKD_FEATURES),
        'hypertension': (HYPERTENSION_MODEL, HYPERTENSION_SCALER, HYPERTENSION_FEATURES),
        'stroke': (STROKE_MODEL, STROKE_SCALER, STROKE_FEATURES),
        'anemia': (ANEMIA_MODEL, ANEMIA_SCALER, ANEMIA_FEATURES),
        'thyroid': (THYROID_MODEL, THYROID_SCALER, THYROID_FEATURES),
        'gout': (GOUT_MODEL, GOUT_SCALER, GOUT_FEATURES),
        'depression': (DEPRESSION_MODEL, DEPRESSION_SCALER, DEPRESSION_FEATURES),
        'anxiety': (ANXIETY_MODEL, ANXIETY_SCALER, ANXIETY_FEATURES),
        'bipolar': (BIPOLAR_MODEL, BIPOLAR_SCALER, BIPOLAR_FEATURES),
        'adhd': (ADHD_MODEL, ADHD_SCALER, ADHD_FEATURES)
    }
    
    # Load từng disease model
    for disease, (model_path, scaler_path, features_path) in diseases.items():
        try:
            if not model_path.exists():
                logger.warning(f"Model not found for {disease}: {model_path}")
                logger.warning(f"Please run: python train_all_models.py")
                continue
            
            models[disease] = {
                'model': joblib.load(model_path),
                'scaler': joblib.load(scaler_path),
                'features': joblib.load(features_path)
            }
            logger.info(f"✓ Loaded {disease} model")
            
        except Exception as e:
            logger.error(f"Failed to load {disease} model: {str(e)}")
            continue
    
    # Load Lung X-ray CNN model
    try:
        if LUNG_MODEL_TRAINED.exists():
            models['lung'] = {
                'model': load_model(str(LUNG_MODEL_TRAINED)),
                'type': 'cnn'
            }
            logger.info(f"✓ Loaded lung X-ray CNN model")
        else:
            logger.warning(f"Lung model not found: {LUNG_MODEL_TRAINED}")
    except Exception as e:
        logger.error(f"Failed to load lung model: {str(e)}")
    
    logger.info(f"Loaded {len(models)}/{len(diseases)+1} models successfully")
    
    if not models:
        logger.error("No models loaded! Please run: python train_all_models.py")
        raise RuntimeError("No pretrained models found. Run train_all_models.py first.")
    
    return models

# Load models KHI module được import (chỉ 1 lần)
MODELS = None
MODELS_ERROR = None

try:
    MODELS = load_pretrained_models()
    if not MODELS:
        MODELS_ERROR = "No models were loaded successfully"
        logger.error(f"CRITICAL: {MODELS_ERROR}")
except Exception as e:
    logger.error(f"CRITICAL: Models loading failed: {str(e)}")
    MODELS = {}
    MODELS_ERROR = str(e)

def predict(payload):
    """
    Dự đoán các bệnh dựa trên payload input
    Enhanced with better error handling and partial results
    
    Args:
        payload (dict): Dictionary chứa các thông tin bệnh nhân
        
    Returns:
        dict: {
            'probabilities': {...},
            'explanations': {...},
            'partial_errors': {...}  # Optional, only if some predictions failed
        }
    """
    logger.info(f"Prediction request received with keys: {list(payload.keys())}")
    
    # ✅ Better error handling for models not loaded
    if MODELS_ERROR:
        logger.error(f"Models not available: {MODELS_ERROR}")
        return {
            'error': 'Models not available',
            'details': MODELS_ERROR,
            'action': 'Please run: python train_all_models.py to train models first'
        }
    
    if not MODELS:
        logger.error("No models loaded")
        return {
            'error': 'Models not loaded',
            'action': 'Please restart the service or contact administrator'
        }
    
    results = {}
    explanations = {}
    errors = {}  # Track errors per disease for partial results
    
    # Validate required fields
    age_raw = payload.get('Age')
    gender_raw = payload.get('Gender')
    
    if age_raw is None:
        logger.error("Missing required field: Age")
        return {
            'error': 'Missing required field: Age',
            'details': 'Age is required for all predictions'
        }
    
    if gender_raw is None:
        logger.error("Missing required field: Gender")
        return {
            'error': 'Missing required field: Gender',
            'details': 'Gender is required for all predictions'
        }
    
    # Convert to proper types with validation
    try:
        age = float(age_raw)
        gender_val = int(gender_raw)
    except (ValueError, TypeError) as e:
        logger.error(f"Invalid data type: {str(e)}")
        return {
            'error': 'Invalid data type',
            'details': f'Age and Gender must be numeric. Error: {str(e)}'
        }
    
    # Validate ranges
    if age < 0 or age > 150:
        logger.error(f"Age out of range: {age}")
        return {
            'error': 'Invalid Age value',
            'details': f'Age must be between 0-150, got {age}'
        }
    
    if gender_val not in [0, 1]:
        logger.error(f"Invalid Gender value: {gender_val}")
        return {
            'error': 'Invalid Gender value',
            'details': f'Gender must be 0 (Female) or 1 (Male), got {gender_val}'
        }
    
    logger.info(f"✓ Validated: Age={age}, Gender={gender_val}")

    # Check if user wants physical health prediction or mental health prediction
    has_physical_data = payload.get('Glucose') or payload.get('BMI') or payload.get('Cholesterol')
    has_mental_data = (
        payload.get('phq9_q1') is not None or 
        payload.get('gad7_q1') is not None or 
        payload.get('mdq_q1') is not None or 
        payload.get('asrs_q1') is not None
    )
    
    logger.info(f"Prediction type: physical={has_physical_data}, mental={has_mental_data}")

    # ========== DIABETES ==========
    if 'diabetes' in MODELS and has_physical_data:
        try:
            keys_d = MODELS['diabetes']['features']
            input_d = {}
            for k in keys_d:
                if k.lower() == 'age':
                    input_d[k] = age
                else:
                    input_d[k] = float(payload.get(k, np.nan))
            
            df_d = pd.DataFrame([input_d])
            X_d = MODELS['diabetes']['scaler'].transform(df_d)
            prob_d = MODELS['diabetes']['model'].predict_proba(X_d)[0][1] * 100
            results['diabetes'] = round(prob_d, 2)
            logger.info(f"✓ Diabetes: {prob_d:.2f}%")
        except Exception as e:
            logger.error(f"✗ Diabetes prediction error: {str(e)}")
            errors['diabetes'] = str(e)
            results['diabetes'] = None

    # ========== HEART ==========
    if 'heart' in MODELS and has_physical_data:
        try:
            keys_h = MODELS['heart']['features']
            input_h = {}
            for k in keys_h:
                if k.lower() == 'age':
                    input_h[k] = age
                elif k.lower() == 'sex':
                    input_h[k] = gender_val
                else:
                    input_h[k] = float(payload.get(k, np.nan))
            
            df_h = pd.DataFrame([input_h])
            X_h = MODELS['heart']['scaler'].transform(df_h)
            prob_h = MODELS['heart']['model'].predict_proba(X_h)[0][1] * 100
            results['heart'] = round(prob_h, 2)
            logger.info(f"✓ Heart: {prob_h:.2f}%")
        except Exception as e:
            logger.error(f"✗ Heart prediction error: {str(e)}")
            errors['heart'] = str(e)
            results['heart'] = None

    # ========== LIVER ==========
    if 'liver' in MODELS and has_physical_data:
        try:
            keys_l = MODELS['liver']['features']
            input_l = {}
            for k in keys_l:
                if k == 'age':
                    input_l[k] = age
                elif k == 'gender':
                    input_l[k] = gender_val
                else:
                    input_l[k] = float(payload.get(k, np.nan))
            
            df_l = pd.DataFrame([input_l])
            # Liver scaler có cả imputer
            scaler_pipeline = MODELS['liver']['scaler']
            if isinstance(scaler_pipeline, dict):
                X_l_imp = scaler_pipeline['imputer'].transform(df_l)
                X_l = scaler_pipeline['scaler'].transform(X_l_imp)
            else:
                X_l = scaler_pipeline.transform(df_l)
            
            prob_l = MODELS['liver']['model'].predict_proba(X_l)[0][1] * 100
            results['liver'] = round(prob_l, 2)
            logger.info(f"✓ Liver: {prob_l:.2f}%")
        except Exception as e:
            logger.error(f"✗ Liver prediction error: {str(e)}")
            errors['liver'] = str(e)
            results['liver'] = None

    # ========== LUNG (X-ray CNN) ==========
    if 'lung' in MODELS:
        try:
            img_path = payload.get('xray_path') or payload.get('xray_image')
            if img_path and os.path.exists(img_path):
                im = Image.open(img_path).convert('RGB').resize(LUNG_IMG_SIZE)
                arr = img_to_array(im) / 255.0
                preds = MODELS['lung']['model'].predict(np.expand_dims(arr, 0), verbose=0)[0]
                results['lung'] = round(float(np.max(preds)) * 100, 2)
                logger.info(f"Lung prediction: {results['lung']:.2f}%")
            else:
                results['lung'] = None
        except Exception as e:
            logger.error(f"Lung prediction error: {str(e)}")
            results['lung'] = None

    # ========== CKD ==========
    if 'ckd' in MODELS and has_physical_data:
        try:
            keys_ckd = MODELS['ckd']['features']
            input_ckd = {}
            for k in keys_ckd:
                val = payload.get(k, np.nan)
                try:
                    input_ckd[k] = float(val)
                except (ValueError, TypeError):
                    input_ckd[k] = val

            df_ckd = pd.DataFrame([input_ckd])
            df_ckd = pd.get_dummies(df_ckd)
            
            # Ensure all features exist
            for col in keys_ckd:
                if col not in df_ckd.columns:
                    df_ckd[col] = 0
            df_ckd = df_ckd[keys_ckd]
            
            X_ckd = MODELS['ckd']['scaler'].transform(df_ckd)
            prob_ckd = MODELS['ckd']['model'].predict_proba(X_ckd)[0][1] * 100
            results['ckd'] = round(prob_ckd, 2)
            logger.info(f"CKD prediction: {prob_ckd:.2f}%")
        except Exception as e:
            logger.error(f"CKD prediction error: {str(e)}")
            results['ckd'] = None

    # ========== HYPERTENSION ==========
    if 'hypertension' in MODELS and has_physical_data:
        try:
            keys_ht = MODELS['hypertension']['features']
            input_ht = {}
            for k in keys_ht:
                val = payload.get(k, np.nan)
                try:
                    input_ht[k] = float(val)
                except (ValueError, TypeError):
                    input_ht[k] = val

            df_ht = pd.DataFrame([input_ht])
            df_ht = pd.get_dummies(df_ht)
            
            for col in keys_ht:
                if col not in df_ht.columns:
                    df_ht[col] = 0
            df_ht = df_ht[keys_ht]
            
            X_ht = MODELS['hypertension']['scaler'].transform(df_ht)
            prob_ht = MODELS['hypertension']['model'].predict_proba(X_ht)[0][1] * 100
            results['hypertension'] = round(prob_ht, 2)
            logger.info(f"Hypertension prediction: {prob_ht:.2f}%")
        except Exception as e:
            logger.error(f"Hypertension prediction error: {str(e)}")
            results['hypertension'] = None
    
    # ========== STROKE ==========
    if 'stroke' in MODELS and has_physical_data:
        try:
            keys_stroke = MODELS['stroke']['features']
            input_stroke = {}
            for k in keys_stroke:
                val = payload.get(k, np.nan)
                try:
                    input_stroke[k] = float(val)
                except (ValueError, TypeError):
                    input_stroke[k] = val
            
            df_stroke = pd.DataFrame([input_stroke])
            df_stroke = pd.get_dummies(df_stroke)
            
            for col in keys_stroke:
                if col not in df_stroke.columns:
                    df_stroke[col] = 0
            df_stroke = df_stroke[keys_stroke]
            
            X_stroke = MODELS['stroke']['scaler'].transform(df_stroke)
            prob_stroke = MODELS['stroke']['model'].predict_proba(X_stroke)[0][1] * 100
            results['stroke'] = round(prob_stroke, 2)
            logger.info(f"Stroke prediction: {prob_stroke:.2f}%")
        except Exception as e:
            logger.error(f"Stroke prediction error: {str(e)}")
            results['stroke'] = None
    
    # ========== ANEMIA ==========
    if 'anemia' in MODELS and has_physical_data:
        try:
            keys_a = MODELS['anemia']['features']
            input_a = {}
            for k in keys_a:
                val = payload.get(k, np.nan)
                try:
                    input_a[k] = float(val)
                except (ValueError, TypeError):
                    input_a[k] = val
            
            df_a = pd.DataFrame([input_a])
            X_a = MODELS['anemia']['scaler'].transform(df_a)
            prob_a = MODELS['anemia']['model'].predict_proba(X_a)[0][1] * 100
            results['anemia'] = round(prob_a, 2)
            logger.info(f"Anemia prediction: {prob_a:.2f}%")
        except Exception as e:
            logger.error(f"Anemia prediction error: {str(e)}")
            results['anemia'] = None

    # ========== THYROID ==========
    if 'thyroid' in MODELS and has_physical_data:
        try:
            keys_thyroid = MODELS['thyroid']['features']
            input_thyroid = {}
            for k in keys_thyroid:
                if k.lower() == 'age':
                    input_thyroid[k] = age
                elif k.lower() == 'sex':
                    input_thyroid[k] = gender_val
                else:
                    val = payload.get(k, np.nan)
                    try:
                        input_thyroid[k] = float(val)
                    except (ValueError, TypeError):
                        input_thyroid[k] = val
            
            df_thyroid = pd.DataFrame([input_thyroid])
            X_thyroid = MODELS['thyroid']['scaler'].transform(df_thyroid)
            prob_thyroid = MODELS['thyroid']['model'].predict_proba(X_thyroid)[0][1] * 100
            results['thyroid'] = round(prob_thyroid, 2)
            logger.info(f"Thyroid prediction: {prob_thyroid:.2f}%")
        except Exception as e:
            logger.error(f"Thyroid prediction error: {str(e)}")
            results['thyroid'] = None

    # ========== GOUT ==========
    if 'gout' in MODELS and has_physical_data:
        try:
            keys_gout = MODELS['gout']['features']
            input_gout = {}
            for k in keys_gout:
                if k.lower() == 'age':
                    input_gout[k] = age
                elif k.lower() == 'gender':
                    input_gout[k] = gender_val
                else:
                    val = payload.get(k, np.nan)
                    try:
                        input_gout[k] = float(val)
                    except (ValueError, TypeError):
                        input_gout[k] = val
            
            df_gout = pd.DataFrame([input_gout])
            X_gout = MODELS['gout']['scaler'].transform(df_gout)
            prob_gout = MODELS['gout']['model'].predict_proba(X_gout)[0][1] * 100
            results['gout'] = round(prob_gout, 2)
            logger.info(f"Gout prediction: {prob_gout:.2f}%")
        except Exception as e:
            logger.error(f"Gout prediction error: {str(e)}")
            results['gout'] = None

    # ========== DEPRESSION (PHQ-9) ==========
    if 'depression' in MODELS and has_mental_data:
        try:
            from preprocessing import get_depression_severity
            
            # Check if GAD-7 data exists (required for model)
            has_gad7 = any(payload.get(f'gad7_q{i}') is not None for i in range(1, 8))
            if not has_gad7:
                logger.warning("Depression prediction skipped: Missing GAD-7 data (model requires both PHQ-9 and GAD-7)")
                results['depression'] = None
            else:
                keys_dep = MODELS['depression']['features']
                input_dep = {}
                
                # Collect ALL features needed by model (trained with both depression and anxiety columns)
                # PHQ-9 responses (9 questions, 0-3 scale)
                phq9_responses = []
                for i in range(1, 10):
                    q_key = f'phq9_q{i}'
                    val = payload.get(q_key, 0)
                    input_dep[q_key] = int(val)
                    phq9_responses.append(int(val))
                
                # GAD-7 responses (needed because model was trained with full dataset)
                for i in range(1, 8):
                    q_key = f'gad7_q{i}'
                    val = payload.get(q_key, 0)
                    input_dep[q_key] = int(val)
                
                # Calculate total scores
                phq9_total = sum(phq9_responses)
                input_dep['phq9_total'] = phq9_total
                input_dep['gad7_total'] = sum([payload.get(f'gad7_q{i}', 0) for i in range(1, 8)])
                input_dep['anxiety_diagnosis'] = 0  # Placeholder (not used in prediction)
                
                # Get severity level
                severity_en, severity_vi = get_depression_severity(phq9_total)
                
                # Predict using model
                df_dep = pd.DataFrame([input_dep])
                # Reorder columns to match training
                df_dep = df_dep[keys_dep]
                X_dep = MODELS['depression']['scaler'].transform(df_dep)
                prob_dep = MODELS['depression']['model'].predict_proba(X_dep)[0][1] * 100
                
                # ✅ Chuẩn hóa format: chỉ trả probability, details riêng
                results['depression'] = round(prob_dep, 2)
                explanations['depression'] = {
                    'phq9_score': phq9_total,
                    'severity': severity_en,
                    'severity_vi': severity_vi,
                    'max_score': 27
                }
                logger.info(f"Depression prediction: {prob_dep:.2f}%, PHQ-9: {phq9_total}/27 ({severity_en})")
        except Exception as e:
            logger.error(f"Depression prediction error: {str(e)}")
            results['depression'] = None

    # ========== ANXIETY (GAD-7) ==========
    if 'anxiety' in MODELS and has_mental_data:
        try:
            from preprocessing import get_anxiety_severity
            
            # Check if PHQ-9 data exists (required for model)
            has_phq9 = any(payload.get(f'phq9_q{i}') is not None for i in range(1, 10))
            if not has_phq9:
                logger.warning("Anxiety prediction skipped: Missing PHQ-9 data (model requires both PHQ-9 and GAD-7)")
                results['anxiety'] = None
            else:
                keys_anx = MODELS['anxiety']['features']
                input_anx = {}
                
                # Collect ALL features needed by model (trained with both depression and anxiety columns)
                # PHQ-9 responses (needed because model was trained with full dataset)
                for i in range(1, 10):
                    q_key = f'phq9_q{i}'
                    val = payload.get(q_key, 0)
                    input_anx[q_key] = int(val)
                
                # GAD-7 responses (7 questions, 0-3 scale)
                gad7_responses = []
                for i in range(1, 8):
                    q_key = f'gad7_q{i}'
                    val = payload.get(q_key, 0)
                    input_anx[q_key] = int(val)
                    gad7_responses.append(int(val))
                
                # Calculate total scores
                gad7_total = sum(gad7_responses)
                input_anx['phq9_total'] = sum([payload.get(f'phq9_q{i}', 0) for i in range(1, 10)])
                input_anx['gad7_total'] = gad7_total
                input_anx['depression_diagnosis'] = 0  # Placeholder (not used in prediction)
                
                # Get severity level
                severity_en, severity_vi = get_anxiety_severity(gad7_total)
                
                # Predict using model
                df_anx = pd.DataFrame([input_anx])
                # Reorder columns to match training
                df_anx = df_anx[keys_anx]
                X_anx = MODELS['anxiety']['scaler'].transform(df_anx)
                prob_anx = MODELS['anxiety']['model'].predict_proba(X_anx)[0][1] * 100
                
                # ✅ Chuẩn hóa format: chỉ trả probability, details riêng
                results['anxiety'] = round(prob_anx, 2)
                explanations['anxiety'] = {
                    'gad7_score': gad7_total,
                    'severity': severity_en,
                    'severity_vi': severity_vi,
                    'max_score': 21
                }
                logger.info(f"Anxiety prediction: {prob_anx:.2f}%, GAD-7: {gad7_total}/21 ({severity_en})")
        except Exception as e:
            logger.error(f"Anxiety prediction error: {str(e)}")
            results['anxiety'] = None

    # ========== BIPOLAR DISORDER (MDQ) ==========
    if 'bipolar' in MODELS and has_mental_data:
        try:
            from preprocessing import get_bipolar_screening
            
            # Check if ASRS data exists (required for model)
            has_asrs = any(payload.get(f'asrs_q{i}') is not None for i in range(1, 19))
            if not has_asrs:
                logger.warning("Bipolar prediction skipped: Missing ASRS data (model requires both MDQ and ASRS)")
                results['bipolar'] = None
            else:
                keys_bipolar = MODELS['bipolar']['features']
                input_bipolar = {}
                
                # Collect MDQ responses (13 yes/no questions)
                mdq_responses = []
                for i in range(1, 14):
                    q_key = f'mdq_q{i}'
                    val = payload.get(q_key, 0)
                    input_bipolar[q_key] = int(val)
                    mdq_responses.append(int(val))
                
                # Additional MDQ questions
                mdq_same_time = int(payload.get('mdq_same_time', 0))
                mdq_problems = int(payload.get('mdq_problems', 0))
                input_bipolar['mdq_same_time'] = mdq_same_time
                input_bipolar['mdq_problems'] = mdq_problems
                
                # Calculate total score
                mdq_total = sum(mdq_responses)
                input_bipolar['mdq_total'] = mdq_total
                
                # Add ASRS placeholders (needed because model was trained with full dataset)
                for i in range(1, 19):
                    input_bipolar[f'asrs_q{i}'] = int(payload.get(f'asrs_q{i}', 0))
                input_bipolar['asrs_total'] = sum([input_bipolar[f'asrs_q{i}'] for i in range(1, 19)])
                input_bipolar['asrs_part_a'] = sum([input_bipolar[f'asrs_q{i}'] for i in range(1, 7)])
                input_bipolar['adhd_diagnosis'] = 0  # Placeholder
                
                # Get screening result
                screening, screening_vi = get_bipolar_screening(mdq_total, mdq_same_time, mdq_problems)
                
                # Predict using model
                df_bipolar = pd.DataFrame([input_bipolar])
                df_bipolar = df_bipolar[keys_bipolar]
                X_bipolar = MODELS['bipolar']['scaler'].transform(df_bipolar)
                prob_bipolar = MODELS['bipolar']['model'].predict_proba(X_bipolar)[0][1] * 100
                
                # ✅ Chuẩn hóa format: chỉ trả probability, details riêng
                results['bipolar'] = round(prob_bipolar, 2)
                explanations['bipolar'] = {
                    'mdq_score': mdq_total,
                    'mdq_same_time': mdq_same_time,
                    'mdq_problems': mdq_problems,
                    'screening': screening,
                    'screening_vi': screening_vi,
                    'max_score': 13
                }
                logger.info(f"Bipolar prediction: {prob_bipolar:.2f}%, MDQ: {mdq_total}/13 ({screening})")
        except Exception as e:
            logger.error(f"Bipolar prediction error: {str(e)}")
            results['bipolar'] = None

    # ========== ADHD (ASRS) ==========
    if 'adhd' in MODELS and has_mental_data:
        try:
            from preprocessing import get_adhd_severity
            
            # Check if MDQ data exists (required for model)
            has_mdq = any(payload.get(f'mdq_q{i}') is not None for i in range(1, 14))
            if not has_mdq:
                logger.warning("ADHD prediction skipped: Missing MDQ data (model requires both MDQ and ASRS)")
                results['adhd'] = None
            else:
                keys_adhd = MODELS['adhd']['features']
                input_adhd = {}
                
                # Collect ASRS responses (18 questions, 0-4 scale)
                asrs_responses = []
                for i in range(1, 19):
                    q_key = f'asrs_q{i}'
                    val = payload.get(q_key, 0)
                    input_adhd[q_key] = int(val)
                    asrs_responses.append(int(val))
                
                # Calculate scores
                asrs_total = sum(asrs_responses)
                asrs_part_a = sum(asrs_responses[:6])  # First 6 questions
                input_adhd['asrs_total'] = asrs_total
                input_adhd['asrs_part_a'] = asrs_part_a
                
                # Add MDQ placeholders (needed because model was trained with full dataset)
                for i in range(1, 14):
                    input_adhd[f'mdq_q{i}'] = int(payload.get(f'mdq_q{i}', 0))
                input_adhd['mdq_same_time'] = int(payload.get('mdq_same_time', 0))
                input_adhd['mdq_problems'] = int(payload.get('mdq_problems', 0))
                input_adhd['mdq_total'] = sum([input_adhd[f'mdq_q{i}'] for i in range(1, 14)])
                input_adhd['bipolar_diagnosis'] = 0  # Placeholder
                
                # Get severity level
                severity_en, severity_vi, screening = get_adhd_severity(asrs_total, asrs_part_a)
                
                # Predict using model
                df_adhd = pd.DataFrame([input_adhd])
                df_adhd = df_adhd[keys_adhd]
                X_adhd = MODELS['adhd']['scaler'].transform(df_adhd)
                prob_adhd = MODELS['adhd']['model'].predict_proba(X_adhd)[0][1] * 100
                
                # ✅ Chuẩn hóa format: chỉ trả probability, details riêng
                results['adhd'] = round(prob_adhd, 2)
                explanations['adhd'] = {
                    'asrs_total': asrs_total,
                    'asrs_part_a': asrs_part_a,
                    'severity': severity_en,
                    'severity_vi': severity_vi,
                    'screening': screening,
                    'max_score': 72
                }
                logger.info(f"ADHD prediction: {prob_adhd:.2f}%, ASRS: {asrs_total}/72, Part A: {asrs_part_a}/24 ({severity_en})")
        except Exception as e:
            logger.error(f"ADHD prediction error: {str(e)}")
            results['adhd'] = None

    # Check if we got any results
    successful_predictions = [k for k, v in results.items() if v is not None]
    failed_predictions = [k for k, v in results.items() if v is None]
    
    logger.info(f"Prediction completed: {len(successful_predictions)}/{len(results)} successful")
    
    if failed_predictions:
        logger.warning(f"Failed predictions: {', '.join(failed_predictions)}")
    
    # If all predictions failed, return error
    if not successful_predictions and results:
        logger.error("All predictions failed")
        return {
            'error': 'All predictions failed',
            'details': errors,
            'action': 'Please check input data and model availability'
        }
    
    # Generate treatment recommendations
    try:
        treatment_recommendations = generate_treatment_recommendations(results, payload)
        personalized_summary = generate_personalized_summary(results, treatment_recommendations, payload)
    except Exception as e:
        logger.error(f"Error generating treatment recommendations: {str(e)}")
        treatment_recommendations = {}
        personalized_summary = ""
    
    # Return results with optional partial errors
    response = {
        'probabilities': results,
        'explanations': explanations,
        'treatment_recommendations': treatment_recommendations,
        'personalized_summary': personalized_summary
    }
    
    if errors:
        response['partial_errors'] = errors
        logger.info(f"Returning partial results with {len(errors)} errors")
    
    return response

if __name__ == '__main__':
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        sys.stdout.write(json.dumps({'error': 'Invalid JSON'}))
        sys.exit(1)

    with contextlib.redirect_stdout(sys.stderr):
        out = predict(payload)

    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


def generate_treatment_recommendations(results, input_data):
    """
    Generate treatment recommendations based on prediction results
    
    Args:
        results: Dictionary of disease predictions with probabilities
        input_data: Original input data (for personalization)
    
    Returns:
        dict: Treatment recommendations for each disease
    """
    from config import TREATMENT_GUIDELINES, RISK_THRESHOLDS, DRUG_INTERACTIONS
    
    recommendations = {}
    
    # Determine risk level based on probability
    def get_risk_level(probability):
        if probability < RISK_THRESHOLDS['low'][1]:
            return 'low_risk'
        elif probability < RISK_THRESHOLDS['medium'][1]:
            return 'medium_risk'
        else:
            return 'high_risk'
    
    # Process each disease prediction
    for disease, value in results.items():
        # Skip mental health diseases (they have their own explanations)
        if disease in ['depression', 'anxiety', 'bipolar', 'adhd']:
            continue
            
        # Extract probability
        if isinstance(value, dict):
            probability = value.get('probability', 0)
        elif isinstance(value, (int, float)):
            probability = value
        else:
            continue
        
        # Only generate recommendations for diseases with probability > 20%
        if probability < 20:
            continue
        
        # Get risk level
        risk_level = get_risk_level(probability)
        
        # Get treatment guidelines for this disease
        if disease in TREATMENT_GUIDELINES:
            guidelines = TREATMENT_GUIDELINES[disease].get(risk_level, {})
            
            recommendations[disease] = {
                'probability': probability,
                'risk_level': risk_level.replace('_risk', '').capitalize(),
                'lifestyle_changes': guidelines.get('lifestyle', []),
                'monitoring': guidelines.get('monitoring', []),
                'medications': guidelines.get('medications', []),
                'urgency': 'high' if risk_level == 'high_risk' else 'medium' if risk_level == 'medium_risk' else 'low'
            }
            
            # Add drug interaction warnings if medications are recommended
            if guidelines.get('medications'):
                warnings = []
                for med in guidelines.get('medications', []):
                    med_lower = med.lower()
                    for drug, interaction in DRUG_INTERACTIONS.items():
                        if drug in med_lower:
                            warnings.append(interaction['warning'])
                
                if warnings:
                    recommendations[disease]['drug_warnings'] = warnings
    
    # Add mental health recommendations
    for disease in ['depression', 'anxiety']:
        if disease in results and isinstance(results[disease], dict):
            prob = results[disease].get('probability', 0)
            if prob < 20:
                continue
                
            risk_level = get_risk_level(prob)
            
            if disease in TREATMENT_GUIDELINES:
                guidelines = TREATMENT_GUIDELINES[disease].get(risk_level, {})
                
                recommendations[disease] = {
                    'probability': prob,
                    'risk_level': risk_level.replace('_risk', '').capitalize(),
                    'lifestyle_changes': guidelines.get('lifestyle', []),
                    'monitoring': guidelines.get('monitoring', []),
                    'medications': guidelines.get('medications', []),
                    'urgency': 'high' if risk_level == 'high_risk' else 'medium' if risk_level == 'medium_risk' else 'low',
                    'note': 'Tham vấn tâm lý là rất quan trọng. Đừng ngần ngại tìm kiếm sự hỗ trợ chuyên nghiệp.'
                }
    
    return recommendations


def generate_personalized_summary(results, recommendations, input_data):
    """
    Generate a personalized summary based on all results
    
    Args:
        results: Prediction results
        recommendations: Treatment recommendations
        input_data: Original input data
    
    Returns:
        str: Personalized summary text
    """
    high_risk_diseases = []
    medium_risk_diseases = []
    
    for disease, rec in recommendations.items():
        if rec['risk_level'] == 'High':
            high_risk_diseases.append(disease)
        elif rec['risk_level'] == 'Medium':
            medium_risk_diseases.append(disease)
    
    summary = []
    
    if high_risk_diseases:
        summary.append(f"⚠️ CẢNH BÁO: Phát hiện nguy cơ cao cho {', '.join(high_risk_diseases)}. Bạn NÊN gặp bác sĩ chuyên khoa NGAY để được thăm khám và điều trị kịp thời.")
    
    if medium_risk_diseases:
        summary.append(f"⚠️ Phát hiện nguy cơ trung bình cho {', '.join(medium_risk_diseases)}. Bạn nên theo dõi sát và tham khảo ý kiến bác sĩ trong thời gian sớm nhất.")
    
    if not high_risk_diseases and not medium_risk_diseases:
        summary.append("✅ Kết quả chẩn đoán cho thấy nguy cơ thấp. Hãy duy trì lối sống lành mạnh và kiểm tra sức khỏe định kỳ.")
    
    # Add age-specific advice
    age = input_data.get('Age')
    if age:
        if age < 30:
            summary.append("💡 Ở độ tuổi của bạn, việc xây dựng thói quen sống lành mạnh sẽ giúp phòng ngừa bệnh tật trong tương lai.")
        elif age < 50:
            summary.append("💡 Ở độ tuổi trung niên, việc kiểm tra sức khỏe định kỳ và duy trì lối sống lành mạnh là rất quan trọng.")
        else:
            summary.append("💡 Ở độ tuổi của bạn, việc theo dõi sức khỏe thường xuyên và tuân thủ điều trị (nếu có) là rất cần thiết.")
    
    return "\n\n".join(summary)

"""
Configuration file for ML Service
Sử dụng relative paths để portable trên mọi môi trường
"""
import os
from pathlib import Path

# Tự động detect project root
HERE = Path(__file__).resolve().parent  # ml_service/
PROJECT_ROOT = HERE.parent              # Do_An_Tot_Nghiep/
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'    # Thư mục lưu trained models

# Tạo thư mục models nếu chưa có
MODELS_DIR.mkdir(exist_ok=True)

# ===== DATASET PATHS =====
DIABETES_CSV = DATA_DIR / 'diabetes.csv'
HEART_CSV = DATA_DIR / 'heart.csv'
LIVER_CSV = DATA_DIR / 'Indian Liver Patient Dataset (ILPD).csv'
LUNG_MODEL = DATA_DIR / 'lung_model.keras'
CKD_CSV = DATA_DIR / 'kidney_disease.csv'
HYPERTENSION_CSV = DATA_DIR / 'hypertension_dataset.csv'
STROKE_CSV = DATA_DIR / 'healthcare-dataset-stroke-data.csv'
ANEMIA_CSV = DATA_DIR / 'diagnosed_cbc_data_v4.csv'
THYROID_CSV = DATA_DIR / 'thyroidDF.csv'
GOUT_CSV = DATA_DIR / 'gout.csv'
MENTAL_HEALTH_CSV = DATA_DIR / 'mental_health_data.csv'
BIPOLAR_ADHD_CSV = DATA_DIR / 'bipolar_adhd_data.csv'

# ===== TRAINED MODELS PATHS =====
# Models are organized in subfolders after cleanup
DISEASE_MODELS_DIR = MODELS_DIR / 'disease'
CARDIAC_MODELS_DIR = MODELS_DIR / 'cardiac'
XRAY_MODELS_DIR = MODELS_DIR / 'xray'

# Tabular models (in disease/ folder)
DIABETES_MODEL = DISEASE_MODELS_DIR / 'diabetes_model.pkl'
DIABETES_SCALER = DISEASE_MODELS_DIR / 'diabetes_scaler.pkl'
DIABETES_FEATURES = DISEASE_MODELS_DIR / 'diabetes_features.pkl'

HEART_MODEL = CARDIAC_MODELS_DIR / 'heart_model.pkl'
HEART_SCALER = CARDIAC_MODELS_DIR / 'heart_scaler.pkl'
HEART_FEATURES = CARDIAC_MODELS_DIR / 'heart_features.pkl'

LIVER_MODEL = DISEASE_MODELS_DIR / 'liver_model.pkl'
LIVER_SCALER = DISEASE_MODELS_DIR / 'liver_scaler.pkl'
LIVER_FEATURES = DISEASE_MODELS_DIR / 'liver_features.pkl'

CKD_MODEL = DISEASE_MODELS_DIR / 'ckd_model.pkl'
CKD_SCALER = DISEASE_MODELS_DIR / 'ckd_scaler.pkl'
CKD_FEATURES = DISEASE_MODELS_DIR / 'ckd_features.pkl'

HYPERTENSION_MODEL = DISEASE_MODELS_DIR / 'hypertension_model.pkl'
HYPERTENSION_SCALER = DISEASE_MODELS_DIR / 'hypertension_scaler.pkl'
HYPERTENSION_FEATURES = DISEASE_MODELS_DIR / 'hypertension_features.pkl'

STROKE_MODEL = DISEASE_MODELS_DIR / 'stroke_model.pkl'
STROKE_SCALER = DISEASE_MODELS_DIR / 'stroke_scaler.pkl'
STROKE_FEATURES = DISEASE_MODELS_DIR / 'stroke_features.pkl'

ANEMIA_MODEL = DISEASE_MODELS_DIR / 'anemia_model.pkl'
ANEMIA_SCALER = DISEASE_MODELS_DIR / 'anemia_scaler.pkl'
ANEMIA_FEATURES = DISEASE_MODELS_DIR / 'anemia_features.pkl'

THYROID_MODEL = DISEASE_MODELS_DIR / 'thyroid_model.pkl'
THYROID_SCALER = DISEASE_MODELS_DIR / 'thyroid_scaler.pkl'
THYROID_FEATURES = DISEASE_MODELS_DIR / 'thyroid_features.pkl'

GOUT_MODEL = DISEASE_MODELS_DIR / 'gout_model.pkl'
GOUT_SCALER = DISEASE_MODELS_DIR / 'gout_scaler.pkl'
GOUT_FEATURES = DISEASE_MODELS_DIR / 'gout_features.pkl'

DEPRESSION_MODEL = DISEASE_MODELS_DIR / 'depression_model.pkl'
DEPRESSION_SCALER = DISEASE_MODELS_DIR / 'depression_scaler.pkl'
DEPRESSION_FEATURES = DISEASE_MODELS_DIR / 'depression_features.pkl'

ANXIETY_MODEL = DISEASE_MODELS_DIR / 'anxiety_model.pkl'
ANXIETY_SCALER = DISEASE_MODELS_DIR / 'anxiety_scaler.pkl'
ANXIETY_FEATURES = DISEASE_MODELS_DIR / 'anxiety_features.pkl'

BIPOLAR_MODEL = DISEASE_MODELS_DIR / 'bipolar_model.pkl'
BIPOLAR_SCALER = DISEASE_MODELS_DIR / 'bipolar_scaler.pkl'
BIPOLAR_FEATURES = DISEASE_MODELS_DIR / 'bipolar_features.pkl'

ADHD_MODEL = DISEASE_MODELS_DIR / 'adhd_model.pkl'
ADHD_SCALER = DISEASE_MODELS_DIR / 'adhd_scaler.pkl'
ADHD_FEATURES = DISEASE_MODELS_DIR / 'adhd_features.pkl'

# Deep learning model (Lung X-ray) - in xray/ folder
LUNG_MODEL_TRAINED = XRAY_MODELS_DIR / 'lung_model.keras'

# ===== MODEL HYPERPARAMETERS =====
RF_N_ESTIMATORS = 100
RF_RANDOM_STATE = 42
RF_N_JOBS = -1

# ===== IMAGE PROCESSING =====
LUNG_IMG_SIZE = (160, 160)

# ===== PREDICTION SETTINGS =====
HIGH_RISK_THRESHOLD = 50  # % threshold để warning

# ===== DISEASE METADATA =====
DISEASE_INFO = {
    'diabetes': {
        'name_vi': 'Tiểu đường',
        'name_en': 'Diabetes',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Nội tiết'
    },
    'heart': {
        'name_vi': 'Tim mạch',
        'name_en': 'Heart Disease',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Tim mạch'
    },
    'liver': {
        'name_vi': 'Bệnh gan',
        'name_en': 'Liver Disease',
        'model_type': 'tabular',
        'priority': 2,
        'specialty': 'Tiêu hóa'
    },
    'lung': {
        'name_vi': 'Phổi (X-quang)',
        'name_en': 'Lung Disease (X-ray)',
        'model_type': 'image',
        'priority': 2,
        'specialty': 'Hô hấp'
    },
    'ckd': {
        'name_vi': 'Suy thận mãn tính',
        'name_en': 'Chronic Kidney Disease',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Thận'
    },
    'hypertension': {
        'name_vi': 'Tăng huyết áp',
        'name_en': 'Hypertension',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Tim mạch'
    },
    'stroke': {
        'name_vi': 'Đột quỵ',
        'name_en': 'Stroke',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Thần kinh'
    },
    'anemia': {
        'name_vi': 'Thiếu máu',
        'name_en': 'Anemia',
        'model_type': 'tabular',
        'priority': 2,
        'specialty': 'Huyết học'
    },
    'thyroid': {
        'name_vi': 'Bệnh tuyến giáp',
        'name_en': 'Thyroid Disease',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Nội tiết'
    },
    'gout': {
        'name_vi': 'Bệnh gút',
        'name_en': 'Gout',
        'model_type': 'tabular',
        'priority': 1,
        'specialty': 'Cơ xương khớp'
    },
    'depression': {
        'name_vi': 'Trầm cảm',
        'name_en': 'Depression',
        'model_type': 'mental_health',
        'priority': 1,
        'specialty': 'Tâm lý',
        'questionnaire': 'PHQ-9',
        'score_range': '0-27',
        'severity_levels': {
            'none': '0-4',
            'mild': '5-9',
            'moderate': '10-14',
            'moderately_severe': '15-19',
            'severe': '20-27'
        }
    },
    'anxiety': {
        'name_vi': 'Rối loạn lo âu',
        'name_en': 'Anxiety Disorder',
        'model_type': 'mental_health',
        'priority': 1,
        'specialty': 'Tâm lý',
        'questionnaire': 'GAD-7',
        'score_range': '0-21',
        'severity_levels': {
            'minimal': '0-4',
            'mild': '5-9',
            'moderate': '10-14',
            'severe': '15-21'
        }
    },
    'bipolar': {
        'name_vi': 'Rối loạn lưỡng cực',
        'name_en': 'Bipolar Disorder',
        'model_type': 'mental_health',
        'priority': 1,
        'specialty': 'Tâm lý',
        'questionnaire': 'MDQ',
        'score_range': '0-13',
        'criteria': 'Positive if: 7+ YES answers + same time + moderate/serious problems'
    },
    'adhd': {
        'name_vi': 'Rối loạn tăng động giảm chú ý',
        'name_en': 'ADHD',
        'model_type': 'mental_health',
        'priority': 1,
        'specialty': 'Tâm lý',
        'questionnaire': 'ASRS',
        'score_range': '0-72',
        'part_a_range': '0-24',
        'criteria': 'Positive if: Part A has 4+ marked Often/Very Often (score 3-4)'
    }
}

# ===== MLFLOW CONFIGURATION =====
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
MLFLOW_EXPERIMENT_NAME = 'cardiopulmonary-diagnosis'

# ===== DVC CONFIGURATION =====
DVC_REMOTE = 'storage'

# ===== ARTIFACTS DIRECTORY =====
ARTIFACTS_DIR = PROJECT_ROOT / 'Artifacts'
ARTIFACTS_DIR.mkdir(exist_ok=True)

# ===== LOGGING =====
LOG_FILE = PROJECT_ROOT / 'logs' / 'ml_service.log'
LOG_FILE.parent.mkdir(exist_ok=True)

# ===== TREATMENT RECOMMENDATIONS =====
# Evidence-based treatment protocols following current clinical guidelines
TREATMENT_GUIDELINES = {
    # ===== ACUTE CORONARY SYNDROME (ACS) =====
    'stemi': {
        'urgency': 'immediate',
        'door_to_balloon_time': '< 90 minutes',
        'immediate_actions': [
            'Activate cardiac catheterization lab immediately',
            'Aspirin 162-325mg chewed (if not contraindicated)',
            'P2Y12 inhibitor loading dose (Clopidogrel 600mg or Ticagrelor 180mg)',
            'Anticoagulation (Heparin or Enoxaparin)',
            'Oxygen if SpO2 < 90%',
            'Morphine for pain relief if needed'
        ],
        'reperfusion_strategy': {
            'primary_pci': 'Preferred if available within 90 minutes',
            'fibrinolysis': 'If PCI not available within 120 minutes and no contraindications',
            'transfer_for_pci': 'If presenting to non-PCI capable hospital'
        },
        'post_pci_medications': [
            'Dual antiplatelet therapy (DAPT): Aspirin + P2Y12 inhibitor for 12 months',
            'High-intensity statin (Atorvastatin 80mg or Rosuvastatin 40mg)',
            'Beta-blocker (Metoprolol or Carvedilol)',
            'ACE inhibitor or ARB (especially if EF < 40%)',
            'Aldosterone antagonist if EF < 40% and no contraindications'
        ],
        'guidelines_reference': 'ACC/AHA 2021 STEMI Guidelines',
        'contraindications': {
            'aspirin': ['Active bleeding', 'Severe aspirin allergy'],
            'fibrinolysis': ['Recent surgery', 'Active bleeding', 'History of hemorrhagic stroke']
        }
    },
    'nstemi': {
        'urgency': 'urgent',
        'risk_stratification': 'Use GRACE or TIMI score',
        'immediate_actions': [
            'Aspirin 162-325mg',
            'P2Y12 inhibitor',
            'Anticoagulation',
            'Beta-blocker',
            'Statin',
            'Oxygen if needed'
        ],
        'invasive_strategy': {
            'immediate': 'If hemodynamically unstable, ongoing chest pain, or life-threatening arrhythmias',
            'early_invasive': 'Within 24 hours if GRACE > 140 or high-risk features',
            'ischemia_guided': 'If low-risk (GRACE < 108) and no high-risk features'
        },
        'medications': [
            'DAPT for 12 months',
            'High-intensity statin',
            'Beta-blocker',
            'ACE inhibitor/ARB',
            'Consider aldosterone antagonist if EF < 40%'
        ],
        'guidelines_reference': 'ACC/AHA 2021 ACS Guidelines'
    },
    'unstable_angina': {
        'urgency': 'urgent',
        'immediate_actions': [
            'Aspirin',
            'Nitroglycerin sublingual',
            'Beta-blocker',
            'Consider P2Y12 inhibitor'
        ],
        'risk_assessment': 'TIMI or GRACE score',
        'management': 'Similar to NSTEMI based on risk stratification'
    },
    
    # ===== HEART FAILURE =====
    'heart_failure_hfref': {
        'urgency': 'varies',
        'ejection_fraction': '< 40%',
        'gdmt_medications': {
            'first_line': [
                'ACE inhibitor (e.g., Lisinopril 10-40mg daily) OR ARB if ACE-I not tolerated',
                'OR ARNI (Sacubitril/Valsartan) if symptomatic despite ACE-I/ARB',
                'Beta-blocker (Carvedilol, Metoprolol succinate, or Bisoprolol)',
                'Mineralocorticoid receptor antagonist (Spironolactone 25-50mg or Eplerenone)',
                'SGLT2 inhibitor (Dapagliflozin 10mg or Empagliflozin 10mg)'
            ],
            'diuretics': 'Loop diuretic (Furosemide) for volume overload',
            'additional': [
                'Hydralazine + Isosorbide dinitrate for African Americans or if ACE-I/ARB/ARNI not tolerated',
                'Ivabradine if HR > 70 despite beta-blocker',
                'Digoxin for symptom control in selected patients'
            ]
        },
        'device_therapy': {
            'icd': 'If EF ≤ 35% despite 3 months of GDMT',
            'crt': 'If EF ≤ 35%, LBBB, QRS ≥ 150ms, and NYHA class II-IV'
        },
        'lifestyle': [
            'Sodium restriction < 2-3g/day',
            'Fluid restriction if severe (1.5-2L/day)',
            'Daily weight monitoring',
            'Cardiac rehabilitation'
        ],
        'guidelines_reference': 'ACC/AHA/HFSA 2022 Heart Failure Guidelines'
    },
    'heart_failure_hfpef': {
        'urgency': 'varies',
        'ejection_fraction': '≥ 50%',
        'medications': [
            'SGLT2 inhibitor (Dapagliflozin or Empagliflozin) - proven benefit',
            'Diuretics for volume overload',
            'Treat comorbidities: hypertension, diabetes, atrial fibrillation, coronary disease'
        ],
        'lifestyle': [
            'Sodium restriction',
            'Weight management',
            'Exercise training'
        ],
        'guidelines_reference': 'ACC/AHA/HFSA 2022 Heart Failure Guidelines'
    },
    'acute_decompensated_hf': {
        'urgency': 'immediate',
        'immediate_actions': [
            'Oxygen to maintain SpO2 > 90%',
            'IV loop diuretic (Furosemide 40-80mg IV bolus)',
            'Nitroglycerin if hypertensive',
            'Consider non-invasive ventilation if respiratory distress'
        ],
        'monitoring': [
            'Daily weights',
            'Strict I/O monitoring',
            'Electrolytes (especially potassium)',
            'Renal function'
        ]
    },
    
    # ===== PNEUMONIA =====
    'pneumonia_outpatient': {
        'severity': 'CURB-65 0-1',
        'setting': 'Outpatient',
        'antibiotics': {
            'previously_healthy_no_abx_3mo': [
                'Amoxicillin 1g TID for 5-7 days',
                'OR Doxycycline 100mg BID for 5-7 days',
                'OR Macrolide (Azithromycin 500mg day 1, then 250mg days 2-5) if local resistance < 25%'
            ],
            'comorbidities_or_recent_abx': [
                'Amoxicillin-clavulanate 875/125mg BID + Macrolide',
                'OR Respiratory fluoroquinolone (Levofloxacin 750mg daily or Moxifloxacin 400mg daily)'
            ]
        },
        'duration': '5-7 days (minimum 5 days)',
        'follow_up': 'Clinical reassessment in 48-72 hours',
        'guidelines_reference': 'IDSA/ATS 2019 CAP Guidelines'
    },
    'pneumonia_inpatient_non_icu': {
        'severity': 'CURB-65 2',
        'setting': 'Hospital ward',
        'antibiotics': [
            'Beta-lactam (Ceftriaxone 1-2g IV daily or Ampicillin-sulbactam 1.5-3g IV q6h)',
            'PLUS Macrolide (Azithromycin 500mg IV/PO daily)',
            'OR Respiratory fluoroquinolone monotherapy (Levofloxacin 750mg IV/PO daily)'
        ],
        'duration': 'Minimum 5 days, can extend based on clinical stability',
        'switch_to_po': 'When clinically stable, afebrile, able to take PO',
        'guidelines_reference': 'IDSA/ATS 2019 CAP Guidelines'
    },
    'pneumonia_icu': {
        'severity': 'CURB-65 ≥ 3 or PSI class IV-V',
        'setting': 'ICU',
        'antibiotics': {
            'standard': [
                'Beta-lactam (Ceftriaxone 2g IV daily or Cefotaxime 1-2g IV q8h)',
                'PLUS Macrolide (Azithromycin 500mg IV daily)',
                'OR Beta-lactam PLUS Respiratory fluoroquinolone'
            ],
            'pseudomonas_risk': [
                'Anti-pseudomonal beta-lactam (Piperacillin-tazobactam 4.5g IV q6h or Cefepime 2g IV q8h)',
                'PLUS Fluoroquinolone (Levofloxacin or Ciprofloxacin)',
                'OR PLUS Aminoglycoside + Macrolide'
            ],
            'mrsa_risk': [
                'Add Vancomycin 15-20mg/kg IV q8-12h (target trough 15-20)',
                'OR Linezolid 600mg IV q12h'
            ]
        },
        'supportive_care': [
            'Oxygen/mechanical ventilation as needed',
            'Fluid resuscitation',
            'Vasopressors if septic shock',
            'Corticosteroids if refractory shock'
        ],
        'guidelines_reference': 'IDSA/ATS 2019 CAP Guidelines, Surviving Sepsis Campaign 2021'
    },
    
    # ===== COPD EXACERBATION =====
    'copd_exacerbation_mild': {
        'severity': 'Mild (increased symptoms, no respiratory failure)',
        'setting': 'Outpatient',
        'bronchodilators': [
            'Increase frequency of short-acting bronchodilators',
            'SABA (Albuterol) 2-4 puffs q4-6h PRN',
            'Consider adding SAMA (Ipratropium) if not already on LAMA'
        ],
        'corticosteroids': 'Prednisone 40mg PO daily for 5 days',
        'antibiotics': {
            'indications': 'If increased sputum purulence + increased dyspnea or sputum volume',
            'choices': [
                'Amoxicillin-clavulanate 875/125mg BID for 5-7 days',
                'OR Doxycycline 100mg BID for 5-7 days',
                'OR Azithromycin 500mg day 1, then 250mg days 2-5',
                'OR Respiratory fluoroquinolone if risk factors for Pseudomonas'
            ]
        },
        'follow_up': '48-72 hours',
        'guidelines_reference': 'GOLD 2023 COPD Guidelines'
    },
    'copd_exacerbation_moderate_severe': {
        'severity': 'Moderate to severe (respiratory failure)',
        'setting': 'Hospital/ICU',
        'oxygen': 'Target SpO2 88-92%',
        'bronchodilators': [
            'SABA + SAMA nebulized q4-6h',
            'Consider IV aminophylline if inadequate response'
        ],
        'corticosteroids': 'Prednisone 40mg PO daily OR Methylprednisolone 125mg IV q6h for 5 days',
        'antibiotics': 'Same as mild, but consider IV if severe or unable to take PO',
        'ventilatory_support': {
            'niv': 'Non-invasive ventilation (BiPAP) if pH 7.25-7.35, PaCO2 > 45mmHg',
            'invasive': 'Intubation if NIV fails or contraindicated'
        },
        'guidelines_reference': 'GOLD 2023 COPD Guidelines'
    },
    
    # ===== EXISTING DISEASES (ENHANCED) =====
    'diabetes': {
        'low_risk': {
            'lifestyle': [
                'Duy trì chế độ ăn uống lành mạnh, giảm đường và tinh bột',
                'Tập thể dục đều đặn ít nhất 30 phút/ngày, 5 ngày/tuần',
                'Kiểm soát cân nặng, duy trì BMI trong khoảng 18.5-24.9',
                'Kiểm tra đường huyết định kỳ 6 tháng/lần'
            ],
            'monitoring': ['Theo dõi glucose máu lúc đói', 'Kiểm tra HbA1c mỗi 6 tháng'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': [
                'Chế độ ăn kiêng nghiêm ngặt, hạn chế carbohydrate',
                'Tập thể dục cường độ vừa phải 45 phút/ngày',
                'Giảm cân nếu thừa cân/béo phì'
            ],
            'monitoring': ['Đo glucose máu hàng ngày', 'Kiểm tra HbA1c mỗi 3 tháng'],
            'medications': ['Metformin (nếu bác sĩ chỉ định)', 'Tham khảo bác sĩ nội tiết']
        },
        'high_risk': {
            'lifestyle': [
                'Chế độ ăn kiêng chuyên sâu dưới sự giám sát của chuyên gia dinh dưỡng',
                'Tập luyện có giám sát y tế'
            ],
            'monitoring': ['Đo glucose máu nhiều lần/ngày', 'Kiểm tra HbA1c mỗi 2-3 tháng', 'Theo dõi biến chứng'],
            'medications': ['Metformin + thuốc hạ đường huyết khác', 'Có thể cần insulin', 'BẮT BUỘC gặp bác sĩ nội tiết ngay']
        }
    },
    'heart': {
        'low_risk': {
            'lifestyle': [
                'Chế độ ăn ít muối, ít chất béo bão hòa',
                'Tập thể dục aerobic đều đặn',
                'Không hút thuốc, hạn chế rượu bia'
            ],
            'monitoring': ['Kiểm tra huyết áp định kỳ', 'Xét nghiệm lipid máu hàng năm'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': [
                'Chế độ ăn DASH (Dietary Approaches to Stop Hypertension)',
                'Giảm stress, ngủ đủ giấc',
                'Kiểm soát cân nặng'
            ],
            'monitoring': ['Đo huyết áp hàng ngày', 'ECG định kỳ', 'Xét nghiệm lipid 6 tháng/lần'],
            'medications': ['Statin (nếu cholesterol cao)', 'Aspirin liều thấp (tham khảo bác sĩ)']
        },
        'high_risk': {
            'lifestyle': ['Nghỉ ngơi, tránh gắng sức', 'Chế độ ăn nghiêm ngặt'],
            'monitoring': ['Theo dõi liên tục tại bệnh viện', 'ECG, Echo tim định kỳ'],
            'medications': ['Beta-blockers', 'ACE inhibitors', 'Statin liều cao', 'BẮT BUỘC gặp bác sĩ tim mạch NGAY']
        }
    },
    'liver': {
        'low_risk': {
            'lifestyle': [
                'Hạn chế rượu bia hoàn toàn',
                'Chế độ ăn giàu rau xanh, trái cây',
                'Tránh thực phẩm nhiều dầu mỡ'
            ],
            'monitoring': ['Xét nghiệm chức năng gan hàng năm'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': ['Kiêng rượu bia tuyệt đối', 'Chế độ ăn ít protein động vật'],
            'monitoring': ['Xét nghiệm gan 3-6 tháng/lần', 'Siêu âm gan định kỳ'],
            'medications': ['Thuốc bảo vệ gan (silymarin)', 'Vitamin E (tham khảo bác sĩ)']
        },
        'high_risk': {
            'lifestyle': ['Nghỉ ngơi tuyệt đối', 'Chế độ ăn đặc biệt'],
            'monitoring': ['Xét nghiệm gan thường xuyên', 'Theo dõi biến chứng xơ gan'],
            'medications': ['Điều trị nguyên nhân (viêm gan B/C, gan nhiễm mỡ)', 'BẮT BUỘC gặp bác sĩ tiêu hóa - gan mật']
        }
    },
    'hypertension': {
        'low_risk': {
            'lifestyle': [
                'Giảm muối xuống <5g/ngày',
                'Tập thể dục đều đặn',
                'Kiểm soát stress'
            ],
            'monitoring': ['Đo huyết áp tại nhà hàng tuần'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': ['Chế độ ăn DASH', 'Giảm cân nếu thừa cân', 'Hạn chế caffeine'],
            'monitoring': ['Đo huyết áp hàng ngày', 'Kiểm tra tại phòng khám mỗi tháng'],
            'medications': ['Thuốc hạ huyết áp (ACE inhibitors hoặc ARBs)', 'Tham khảo bác sĩ tim mạch']
        },
        'high_risk': {
            'lifestyle': ['Nghỉ ngơi, tránh gắng sức'],
            'monitoring': ['Theo dõi huyết áp liên tục', 'Kiểm tra biến chứng (mắt, thận, tim)'],
            'medications': ['Phối hợp nhiều thuốc hạ huyết áp', 'BẮT BUỘC gặp bác sĩ tim mạch NGAY']
        }
    },
    'ckd': {
        'low_risk': {
            'lifestyle': [
                'Uống đủ nước (2-3 lít/ngày)',
                'Hạn chế muối và protein',
                'Kiểm soát huyết áp'
            ],
            'monitoring': ['Xét nghiệm chức năng thận hàng năm'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': ['Chế độ ăn ít protein (0.8g/kg/ngày)', 'Kiểm soát đường huyết nếu có tiểu đường'],
            'monitoring': ['Xét nghiệm thận 3-6 tháng/lần', 'Đo huyết áp thường xuyên'],
            'medications': ['Thuốc kiểm soát huyết áp', 'Thuốc bảo vệ thận (tham khảo bác sĩ)']
        },
        'high_risk': {
            'lifestyle': ['Chế độ ăn đặc biệt dưới sự giám sát', 'Hạn chế kali, phospho'],
            'monitoring': ['Xét nghiệm thận thường xuyên', 'Chuẩn bị cho lọc máu nếu cần'],
            'medications': ['Điều trị nguyên nhân', 'Có thể cần lọc máu', 'BẮT BUỘC gặp bác sĩ thận NGAY']
        }
    },
    'stroke': {
        'low_risk': {
            'lifestyle': [
                'Kiểm soát huyết áp',
                'Chế độ ăn lành mạnh',
                'Tập thể dục đều đặn'
            ],
            'monitoring': ['Kiểm tra huyết áp định kỳ', 'Xét nghiệm lipid máu'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': ['Kiểm soát các yếu tố nguy cơ (huyết áp, đường huyết, cholesterol)'],
            'monitoring': ['Theo dõi sát các yếu tố nguy cơ'],
            'medications': ['Aspirin liều thấp', 'Statin (nếu cholesterol cao)', 'Tham khảo bác sĩ thần kinh']
        },
        'high_risk': {
            'lifestyle': ['Nghỉ ngơi tuyệt đối', 'Tránh stress'],
            'monitoring': ['Theo dõi liên tục', 'MRI/CT não định kỳ'],
            'medications': ['Thuốc chống đông máu', 'Kiểm soát huyết áp chặt chẽ', 'BẮT BUỘC gặp bác sĩ thần kinh NGAY']
        }
    },
    'depression': {
        'low_risk': {
            'lifestyle': [
                'Tập thể dục đều đặn',
                'Duy trì lịch ngủ đều đặn',
                'Tham gia hoạt động xã hội',
                'Kỹ thuật thư giãn, thiền'
            ],
            'monitoring': ['Tự theo dõi tâm trạng hàng ngày'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': ['Tập thể dục, ánh sáng mặt trời', 'Kết nối với người thân'],
            'monitoring': ['Đánh giá PHQ-9 định kỳ'],
            'medications': ['Tham vấn tâm lý (CBT)', 'Có thể cần thuốc chống trầm cảm (SSRI)', 'Tham khảo bác sĩ tâm thần']
        },
        'high_risk': {
            'lifestyle': ['Tránh cô lập', 'Có người thân theo dõi'],
            'monitoring': ['Theo dõi sát nguy cơ tự tử', 'Đánh giá tâm thần thường xuyên'],
            'medications': ['Thuốc chống trầm cảm', 'Tâm lý trị liệu chuyên sâu', 'BẮT BUỘC gặp bác sĩ tâm thần NGAY']
        }
    },
    'anxiety': {
        'low_risk': {
            'lifestyle': [
                'Kỹ thuật thở sâu, thiền',
                'Tập yoga, thể dục nhẹ nhàng',
                'Hạn chế caffeine',
                'Ngủ đủ giấc'
            ],
            'monitoring': ['Tự theo dõi triệu chứng'],
            'medications': []
        },
        'medium_risk': {
            'lifestyle': ['Kỹ thuật quản lý stress', 'Tránh các yếu tố kích thích lo âu'],
            'monitoring': ['Đánh giá GAD-7 định kỳ'],
            'medications': ['Tham vấn tâm lý (CBT)', 'Có thể cần thuốc chống lo âu', 'Tham khảo bác sĩ tâm thần']
        },
        'high_risk': {
            'lifestyle': ['Tránh stress, môi trường kích thích'],
            'monitoring': ['Theo dõi triệu chứng panic, lo âu cấp'],
            'medications': ['Thuốc chống lo âu (benzodiazepines ngắn hạn)', 'SSRI/SNRI', 'BẮT BUỘC gặp bác sĩ tâm thần']
        }
    }
}

# Drug interactions and contraindications database
DRUG_INTERACTIONS = {
    # ===== CARDIOVASCULAR MEDICATIONS =====
    'aspirin': {
        'avoid_with': ['warfarin', 'other_nsaids', 'alcohol', 'clopidogrel_high_dose'],
        'warning': 'Không dùng chung với thuốc chống đông máu khác. Tránh rượu bia. Nguy cơ chảy máu tăng.',
        'contraindications': ['Active bleeding', 'Severe aspirin allergy', 'Hemophilia'],
        'alternatives': ['Clopidogrel', 'Ticagrelor']
    },
    'clopidogrel': {
        'avoid_with': ['omeprazole', 'esomeprazole', 'warfarin'],
        'warning': 'Tránh thuốc ức chế bơm proton (PPI) như omeprazole. Nguy cơ chảy máu khi dùng chung với chống đông.',
        'contraindications': ['Active bleeding', 'Severe hepatic impairment'],
        'alternatives': ['Ticagrelor', 'Prasugrel']
    },
    'ticagrelor': {
        'avoid_with': ['strong_cyp3a4_inhibitors', 'simvastatin_high_dose'],
        'warning': 'Tránh thuốc ức chế CYP3A4 mạnh. Hạn chế Simvastatin ≤ 40mg/day.',
        'contraindications': ['Active bleeding', 'History of intracranial hemorrhage'],
        'alternatives': ['Clopidogrel', 'Prasugrel']
    },
    'warfarin': {
        'avoid_with': ['aspirin', 'nsaids', 'many_antibiotics', 'vitamin_k_rich_foods'],
        'warning': 'Tương tác với nhiều thuốc và thực phẩm. Cần theo dõi INR thường xuyên. Tránh rau xanh nhiều vitamin K.',
        'contraindications': ['Pregnancy', 'Active bleeding', 'Severe hepatic disease'],
        'alternatives': ['DOACs (Apixaban, Rivaroxaban, Dabigatran)']
    },
    'statin': {
        'avoid_with': ['grapefruit', 'certain_antibiotics', 'azole_antifungals', 'cyclosporine'],
        'warning': 'Tránh ăn bưởi khi dùng statin. Thông báo bác sĩ nếu dùng kháng sinh. Nguy cơ tổn thương cơ (rhabdomyolysis).',
        'contraindications': ['Active liver disease', 'Pregnancy', 'Breastfeeding'],
        'monitoring': 'Liver enzymes, CK if muscle symptoms',
        'alternatives': ['Ezetimibe', 'PCSK9 inhibitors']
    },
    'ace_inhibitors': {
        'avoid_with': ['potassium_supplements', 'nsaids', 'arbs', 'aliskiren_in_diabetes'],
        'warning': 'Hạn chế thực phẩm giàu kali. Tránh thuốc giảm đau NSAID. Nguy cơ tăng kali máu và suy thận.',
        'contraindications': ['Pregnancy', 'Bilateral renal artery stenosis', 'History of angioedema'],
        'monitoring': 'Renal function, potassium',
        'alternatives': ['ARBs', 'Calcium channel blockers']
    },
    'arbs': {
        'avoid_with': ['potassium_supplements', 'nsaids', 'ace_inhibitors'],
        'warning': 'Tương tự ACE inhibitors. Tránh dùng chung với ACE-I.',
        'contraindications': ['Pregnancy', 'Bilateral renal artery stenosis'],
        'monitoring': 'Renal function, potassium',
        'alternatives': ['ACE inhibitors', 'Calcium channel blockers']
    },
    'beta_blockers': {
        'avoid_with': ['verapamil', 'diltiazem', 'clonidine'],
        'warning': 'Không ngừng đột ngột (nguy cơ rebound hypertension). Tránh dùng chung với calcium channel blockers non-dihydropyridine.',
        'contraindications': ['Severe bradycardia', 'Heart block', 'Decompensated heart failure', 'Severe asthma'],
        'monitoring': 'Heart rate, blood pressure',
        'alternatives': ['Calcium channel blockers', 'Other antihypertensives']
    },
    'digoxin': {
        'avoid_with': ['amiodarone', 'verapamil', 'quinidine', 'macrolides'],
        'warning': 'Nhiều tương tác thuốc. Cần theo dõi nồng độ digoxin trong máu. Nguy cơ độc tính cao.',
        'contraindications': ['Ventricular fibrillation', 'Heart block'],
        'monitoring': 'Digoxin level, potassium, renal function',
        'alternatives': ['Beta-blockers', 'Calcium channel blockers']
    },
    'amiodarone': {
        'avoid_with': ['warfarin', 'digoxin', 'statins', 'many_drugs'],
        'warning': 'Tương tác với rất nhiều thuốc. Độc tính gan, phổi, tuyến giáp. Cần theo dõi sát.',
        'contraindications': ['Severe sinus node dysfunction', 'Heart block', 'Thyroid disease'],
        'monitoring': 'Thyroid function, liver enzymes, pulmonary function, ECG',
        'alternatives': ['Sotalol', 'Dronedarone', 'Catheter ablation']
    },
    
    # ===== ANTIBIOTICS =====
    'fluoroquinolones': {
        'avoid_with': ['nsaids', 'corticosteroids', 'antacids', 'dairy_products'],
        'warning': 'Nguy cơ gân đứt, neuropathy ngoại biên. Tránh dùng với sữa, thuốc kháng acid. Tăng nguy cơ QT prolongation.',
        'contraindications': ['Myasthenia gravis', 'Tendon disorders', 'QT prolongation'],
        'monitoring': 'Tendon pain, neuropathy symptoms',
        'alternatives': ['Beta-lactams', 'Macrolides']
    },
    'macrolides': {
        'avoid_with': ['statins', 'warfarin', 'digoxin', 'drugs_prolonging_qt'],
        'warning': 'Nguy cơ QT prolongation, tương tác với nhiều thuốc qua CYP3A4.',
        'contraindications': ['QT prolongation', 'Severe hepatic impairment'],
        'monitoring': 'ECG if risk factors for QT prolongation',
        'alternatives': ['Doxycycline', 'Fluoroquinolones']
    },
    
    # ===== DIABETES MEDICATIONS =====
    'metformin': {
        'avoid_with': ['alcohol', 'iodinated_contrast'],
        'warning': 'Tránh uống rượu khi dùng Metformin. Ngừng trước khi chụp CT có thuốc cản quang. Nguy cơ lactic acidosis.',
        'contraindications': ['Severe renal impairment (eGFR < 30)', 'Metabolic acidosis', 'Severe hepatic disease'],
        'monitoring': 'Renal function, vitamin B12',
        'alternatives': ['SGLT2 inhibitors', 'DPP-4 inhibitors']
    },
    'sglt2_inhibitors': {
        'avoid_with': ['loop_diuretics_high_dose'],
        'warning': 'Nguy cơ nhiễm trùng đường tiết niệu, nhiễm nấm sinh dục. Nguy cơ ketoacidosis. Tăng nguy cơ mất nước.',
        'contraindications': ['Type 1 diabetes', 'Severe renal impairment', 'Recurrent UTIs'],
        'monitoring': 'Renal function, volume status, ketones if sick',
        'alternatives': ['GLP-1 agonists', 'DPP-4 inhibitors']
    },
    'insulin': {
        'avoid_with': ['alcohol', 'beta_blockers_mask_hypoglycemia'],
        'warning': 'Nguy cơ hạ đường huyết. Beta-blockers có thể che giấu triệu chứng hạ đường huyết.',
        'contraindications': ['Hypoglycemia'],
        'monitoring': 'Blood glucose frequently',
        'alternatives': ['Oral antidiabetics depending on type']
    },
    
    # ===== MENTAL HEALTH MEDICATIONS =====
    'ssri': {
        'avoid_with': ['maoi', 'tramadol', 'alcohol', 'nsaids', 'anticoagulants'],
        'warning': 'Không dùng chung với MAOI (cách nhau ít nhất 2 tuần). Tránh rượu bia. Nguy cơ chảy máu khi dùng với NSAID/anticoagulants. Nguy cơ serotonin syndrome.',
        'contraindications': ['MAOI use within 14 days', 'Uncontrolled epilepsy'],
        'monitoring': 'Mood, suicidal ideation (especially first weeks)',
        'alternatives': ['SNRIs', 'Bupropion', 'Mirtazapine']
    },
    'snri': {
        'avoid_with': ['maoi', 'tramadol', 'alcohol'],
        'warning': 'Tương tự SSRI. Có thể tăng huyết áp. Nguy cơ serotonin syndrome.',
        'contraindications': ['MAOI use within 14 days', 'Uncontrolled hypertension'],
        'monitoring': 'Blood pressure, mood, suicidal ideation',
        'alternatives': ['SSRIs', 'Bupropion', 'Mirtazapine']
    },
    'benzodiazepines': {
        'avoid_with': ['alcohol', 'opioids', 'other_cns_depressants'],
        'warning': 'Nguy cơ nghiện cao. Không dùng chung với rượu, opioids. Nguy cơ ức chế hô hấp. Không ngừng đột ngột.',
        'contraindications': ['Severe respiratory disease', 'Sleep apnea', 'Myasthenia gravis'],
        'monitoring': 'Dependence, respiratory depression',
        'alternatives': ['SSRIs', 'Buspirone', 'CBT']
    },
    
    # ===== CORTICOSTEROIDS =====
    'corticosteroids': {
        'avoid_with': ['nsaids', 'live_vaccines', 'fluoroquinolones'],
        'warning': 'Nguy cơ loét dạ dày khi dùng với NSAID. Tăng đường huyết. Ức chế miễn dịch. Không ngừng đột ngột nếu dùng dài ngày.',
        'contraindications': ['Systemic fungal infections', 'Live vaccines'],
        'monitoring': 'Blood glucose, blood pressure, bone density if long-term',
        'alternatives': ['Inhaled corticosteroids for respiratory', 'Immunosuppressants for autoimmune']
    }
}

# Allergy cross-reactivity database
ALLERGY_CROSS_REACTIVITY = {
    'penicillin': ['amoxicillin', 'ampicillin', 'piperacillin', 'cephalosporins_low_risk'],
    'sulfa': ['sulfamethoxazole', 'sulfasalazine', 'furosemide', 'thiazides'],
    'aspirin': ['nsaids', 'salicylates'],
    'codeine': ['morphine', 'hydrocodone', 'oxycodone']
}

# Risk level thresholds
RISK_THRESHOLDS = {
    'low': (0, 30),
    'medium': (30, 70),
    'high': (70, 100)
}

# ===== DRUG CONTRAINDICATION CHECKING =====

def check_drug_contraindications(recommended_medications, patient_data):
    """
    Check for drug contraindications based on patient allergies and comorbidities
    
    Args:
        recommended_medications: List of recommended medication names
        patient_data: Dictionary containing patient information including:
            - allergies: List of known allergies
            - comorbidities: List of existing conditions
            - current_medications: List of current medications
            
    Returns:
        dict: {
            'safe_medications': List of medications without contraindications,
            'contraindicated_medications': List of medications with contraindications,
            'warnings': List of warning messages,
            'alternatives': Dict mapping contraindicated drugs to alternatives
        }
    """
    safe_medications = []
    contraindicated_medications = []
    warnings = []
    alternatives = {}
    
    # Get patient data
    patient_allergies = patient_data.get('allergies', [])
    patient_comorbidities = patient_data.get('comorbidities', [])
    current_medications = patient_data.get('current_medications', [])
    
    # Normalize to lowercase for comparison
    patient_allergies_lower = [a.lower() for a in patient_allergies]
    current_medications_lower = [m.lower() for m in current_medications]
    
    for medication in recommended_medications:
        medication_lower = medication.lower().replace(' ', '_').replace('-', '_')
        medication_for_display = medication  # Keep original for display
        is_contraindicated = False
        medication_warnings = []
        
        # Check each drug class in DRUG_INTERACTIONS
        for drug_class, interaction_data in DRUG_INTERACTIONS.items():
            # Normalize drug class for comparison (handle spaces, hyphens, and plurals)
            drug_class_normalized = drug_class.replace('_', ' ').replace('-', ' ')
            
            # Check if medication matches drug class (handle singular/plural)
            matches = False
            if drug_class in medication_lower or drug_class_normalized in medication.lower():
                matches = True
            # Also check if medication is a substring of drug class (e.g., "ace inhibitor" matches "ace_inhibitors")
            elif medication_lower in drug_class or medication.lower() in drug_class_normalized:
                matches = True
            # Check if drug class (without 's') matches medication
            elif drug_class.rstrip('s') in medication_lower or drug_class_normalized.rstrip('s') in medication.lower():
                matches = True
            
            if matches:
                # Check for allergy cross-reactivity
                for allergy in patient_allergies_lower:
                    for allergy_class, cross_reactive_drugs in ALLERGY_CROSS_REACTIVITY.items():
                        if allergy_class in allergy:
                            if drug_class in cross_reactive_drugs or any(cr in medication_lower for cr in cross_reactive_drugs):
                                is_contraindicated = True
                                medication_warnings.append(
                                    f"⚠️ CONTRAINDICATED: Patient has {allergy} allergy. {medication_for_display} may cause cross-reaction."
                                )
                                if interaction_data.get('alternatives'):
                                    alternatives[medication_for_display] = interaction_data['alternatives']
                
                # Check for drug-drug interactions with current medications
                avoid_with = interaction_data.get('avoid_with', [])
                for current_med in current_medications_lower:
                    for avoid_drug in avoid_with:
                        if avoid_drug in current_med:
                            medication_warnings.append(
                                f"⚠️ WARNING: {medication_for_display} interacts with current medication {current_med}. {interaction_data.get('warning', '')}"
                            )
                
                # Check for contraindications based on comorbidities
                contraindications = interaction_data.get('contraindications', [])
                for comorbidity in patient_comorbidities:
                    comorbidity_lower = comorbidity.lower()
                    for contraindication in contraindications:
                        if contraindication.lower() in comorbidity_lower:
                            is_contraindicated = True
                            medication_warnings.append(
                                f"⚠️ CONTRAINDICATED: Patient has {comorbidity}. {medication_for_display} is contraindicated."
                            )
                            if interaction_data.get('alternatives'):
                                alternatives[medication_for_display] = interaction_data['alternatives']
                
                # Add general warning if exists
                if interaction_data.get('warning') and not is_contraindicated:
                    medication_warnings.append(f"ℹ️ {interaction_data['warning']}")
                
                # Add monitoring requirements
                if interaction_data.get('monitoring'):
                    medication_warnings.append(f"📊 Monitoring required: {interaction_data['monitoring']}")
        
        # Categorize medication
        if is_contraindicated:
            contraindicated_medications.append(medication_for_display)
        else:
            safe_medications.append(medication_for_display)
        
        # Add warnings
        if medication_warnings:
            warnings.extend(medication_warnings)
    
    return {
        'safe_medications': safe_medications,
        'contraindicated_medications': contraindicated_medications,
        'warnings': warnings,
        'alternatives': alternatives
    }


def get_alternative_medications(contraindicated_drug):
    """
    Get alternative medications for a contraindicated drug
    
    Args:
        contraindicated_drug: Name of the contraindicated medication
        
    Returns:
        list: List of alternative medications
    """
    contraindicated_drug_lower = contraindicated_drug.lower().replace(' ', '_').replace('-', '_')
    
    for drug_class, interaction_data in DRUG_INTERACTIONS.items():
        # Normalize drug class for comparison
        drug_class_normalized = drug_class.replace('_', ' ').replace('-', ' ')
        
        # Check if medication matches drug class (handle singular/plural)
        matches = False
        if drug_class in contraindicated_drug_lower or drug_class_normalized in contraindicated_drug.lower():
            matches = True
        elif contraindicated_drug_lower in drug_class or contraindicated_drug.lower() in drug_class_normalized:
            matches = True
        elif drug_class.rstrip('s') in contraindicated_drug_lower or drug_class_normalized.rstrip('s') in contraindicated_drug.lower():
            matches = True
        
        if matches:
            return interaction_data.get('alternatives', [])
    
    return []


def check_allergy_cross_reactivity(patient_allergies):
    """
    Check for potential cross-reactive allergies
    
    Args:
        patient_allergies: List of known patient allergies
        
    Returns:
        dict: Mapping of allergies to cross-reactive drugs to avoid
    """
    cross_reactive_warnings = {}
    
    for allergy in patient_allergies:
        allergy_lower = allergy.lower()
        for allergy_class, cross_reactive_drugs in ALLERGY_CROSS_REACTIVITY.items():
            if allergy_class in allergy_lower:
                cross_reactive_warnings[allergy] = cross_reactive_drugs
    
    return cross_reactive_warnings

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
# Tabular models
DIABETES_MODEL = MODELS_DIR / 'diabetes_model.pkl'
DIABETES_SCALER = MODELS_DIR / 'diabetes_scaler.pkl'
DIABETES_FEATURES = MODELS_DIR / 'diabetes_features.pkl'

HEART_MODEL = MODELS_DIR / 'heart_model.pkl'
HEART_SCALER = MODELS_DIR / 'heart_scaler.pkl'
HEART_FEATURES = MODELS_DIR / 'heart_features.pkl'

LIVER_MODEL = MODELS_DIR / 'liver_model.pkl'
LIVER_SCALER = MODELS_DIR / 'liver_scaler.pkl'
LIVER_FEATURES = MODELS_DIR / 'liver_features.pkl'

CKD_MODEL = MODELS_DIR / 'ckd_model.pkl'
CKD_SCALER = MODELS_DIR / 'ckd_scaler.pkl'
CKD_FEATURES = MODELS_DIR / 'ckd_features.pkl'

HYPERTENSION_MODEL = MODELS_DIR / 'hypertension_model.pkl'
HYPERTENSION_SCALER = MODELS_DIR / 'hypertension_scaler.pkl'
HYPERTENSION_FEATURES = MODELS_DIR / 'hypertension_features.pkl'

STROKE_MODEL = MODELS_DIR / 'stroke_model.pkl'
STROKE_SCALER = MODELS_DIR / 'stroke_scaler.pkl'
STROKE_FEATURES = MODELS_DIR / 'stroke_features.pkl'

ANEMIA_MODEL = MODELS_DIR / 'anemia_model.pkl'
ANEMIA_SCALER = MODELS_DIR / 'anemia_scaler.pkl'
ANEMIA_FEATURES = MODELS_DIR / 'anemia_features.pkl'

THYROID_MODEL = MODELS_DIR / 'thyroid_model.pkl'
THYROID_SCALER = MODELS_DIR / 'thyroid_scaler.pkl'
THYROID_FEATURES = MODELS_DIR / 'thyroid_features.pkl'

GOUT_MODEL = MODELS_DIR / 'gout_model.pkl'
GOUT_SCALER = MODELS_DIR / 'gout_scaler.pkl'
GOUT_FEATURES = MODELS_DIR / 'gout_features.pkl'

DEPRESSION_MODEL = MODELS_DIR / 'depression_model.pkl'
DEPRESSION_SCALER = MODELS_DIR / 'depression_scaler.pkl'
DEPRESSION_FEATURES = MODELS_DIR / 'depression_features.pkl'

ANXIETY_MODEL = MODELS_DIR / 'anxiety_model.pkl'
ANXIETY_SCALER = MODELS_DIR / 'anxiety_scaler.pkl'
ANXIETY_FEATURES = MODELS_DIR / 'anxiety_features.pkl'

BIPOLAR_MODEL = MODELS_DIR / 'bipolar_model.pkl'
BIPOLAR_SCALER = MODELS_DIR / 'bipolar_scaler.pkl'
BIPOLAR_FEATURES = MODELS_DIR / 'bipolar_features.pkl'

ADHD_MODEL = MODELS_DIR / 'adhd_model.pkl'
ADHD_SCALER = MODELS_DIR / 'adhd_scaler.pkl'
ADHD_FEATURES = MODELS_DIR / 'adhd_features.pkl'

# Deep learning model (Lung X-ray)
LUNG_MODEL_TRAINED = MODELS_DIR / 'lung_model.keras'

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

# ===== LOGGING =====
LOG_FILE = PROJECT_ROOT / 'logs' / 'ml_service.log'
LOG_FILE.parent.mkdir(exist_ok=True)

# ===== TREATMENT RECOMMENDATIONS =====
TREATMENT_GUIDELINES = {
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

# Drug interactions warnings
DRUG_INTERACTIONS = {
    'metformin': {
        'avoid_with': ['alcohol', 'iodinated contrast'],
        'warning': 'Tránh uống rượu khi dùng Metformin. Thông báo bác sĩ trước khi chụp CT có thuốc cản quang.'
    },
    'aspirin': {
        'avoid_with': ['warfarin', 'other_nsaids', 'alcohol'],
        'warning': 'Không dùng chung với thuốc chống đông máu khác. Tránh rượu bia.'
    },
    'statin': {
        'avoid_with': ['grapefruit', 'certain_antibiotics'],
        'warning': 'Tránh ăn bưởi khi dùng statin. Thông báo bác sĩ nếu dùng kháng sinh.'
    },
    'ace_inhibitors': {
        'avoid_with': ['potassium_supplements', 'nsaids'],
        'warning': 'Hạn chế thực phẩm giàu kali. Tránh thuốc giảm đau NSAID.'
    },
    'ssri': {
        'avoid_with': ['maoi', 'tramadol', 'alcohol'],
        'warning': 'Không dùng chung với MAOI. Tránh rượu bia. Thông báo bác sĩ về tất cả thuốc đang dùng.'
    }
}

# Risk level thresholds
RISK_THRESHOLDS = {
    'low': (0, 30),
    'medium': (30, 70),
    'high': (70, 100)
}

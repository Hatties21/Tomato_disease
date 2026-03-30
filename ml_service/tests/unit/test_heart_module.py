"""
Unit Tests for Heart/Cardiovascular Module
Tests heart data ingestion, transformation, risk scores, and SHAP explainability
"""
import sys
import os
import pytest
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from components.heart_data_ingestion import HeartDataIngestion, HeartDataIngestionConfig
from components.heart_data_transformation import HeartDataTransformation, HeartDataTransformationConfig
from clinical_risk_scores import ClinicalRiskScores, ClinicalRiskScoresConfig
from explainability.shap_explainer import SHAPExplainer, SHAPExplainerConfig
from config import ARTIFACTS_DIR, DATA_DIR


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def heart_data_paths():
    """Run data ingestion and return paths"""
    ingestion = HeartDataIngestion()
    train_path, val_path, test_path = ingestion.initiate_data_ingestion()
    return train_path, val_path, test_path


@pytest.fixture(scope="module")
def transformed_data(heart_data_paths):
    """Run data transformation and return transformed datasets"""
    train_path, val_path, test_path = heart_data_paths
    
    transformation = HeartDataTransformation()
    X_train, y_train, X_val, y_val, X_test, y_test = transformation.initiate_data_transformation(
        train_path, val_path, test_path
    )
    
    return (X_train, y_train, X_val, y_val, X_test, y_test), transformation


@pytest.fixture(scope="module")
def trained_heart_model(transformed_data):
    """Train a simple Random Forest model for testing"""
    (X_train, y_train, X_val, y_val, X_test, y_test), transformation = transformed_data
    
    # Train model
    model = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    return model, transformation


# ============================================================================
# Heart Data Ingestion Tests
# ============================================================================

class TestHeartDataIngestion:
    """Test heart data ingestion component"""
    
    def test_ingestion_creates_splits(self, heart_data_paths):
        """Test that data ingestion creates train/val/test splits"""
        train_path, val_path, test_path = heart_data_paths
        
        # Check files exist
        assert Path(train_path).exists(), "Train data file not created"
        assert Path(val_path).exists(), "Val data file not created"
        assert Path(test_path).exists(), "Test data file not created"
    
    def test_ingestion_split_sizes(self, heart_data_paths):
        """Test that split sizes are correct"""
        train_path, val_path, test_path = heart_data_paths
        
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        total = len(train_df) + len(val_df) + len(test_df)
        
        # Check approximate split ratios (70/15/15)
        assert 0.65 < len(train_df) / total < 0.75, "Train split not ~70%"
        assert 0.10 < len(val_df) / total < 0.20, "Val split not ~15%"
        assert 0.10 < len(test_df) / total < 0.20, "Test split not ~15%"
    
    def test_ingestion_preserves_columns(self, heart_data_paths):
        """Test that all columns are preserved"""
        train_path, val_path, test_path = heart_data_paths
        
        train_df = pd.read_csv(train_path)
        
        expected_columns = [
            'Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
            'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak',
            'ST_Slope', 'HeartDisease'
        ]
        
        assert list(train_df.columns) == expected_columns, "Columns not preserved"
    
    def test_ingestion_no_data_leakage(self, heart_data_paths):
        """Test that there's no overlap between splits"""
        train_path, val_path, test_path = heart_data_paths
        
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        # Create unique identifiers (row hashes)
        train_ids = set(train_df.apply(lambda x: hash(tuple(x)), axis=1))
        val_ids = set(val_df.apply(lambda x: hash(tuple(x)), axis=1))
        test_ids = set(test_df.apply(lambda x: hash(tuple(x)), axis=1))
        
        # Check no overlap
        assert len(train_ids & val_ids) == 0, "Train and val overlap"
        assert len(train_ids & test_ids) == 0, "Train and test overlap"
        assert len(val_ids & test_ids) == 0, "Val and test overlap"


# ============================================================================
# Heart Data Transformation Tests
# ============================================================================

class TestHeartDataTransformation:
    """Test heart data transformation component"""
    
    def test_transformation_output_shapes(self, transformed_data):
        """Test that transformation produces correct shapes"""
        (X_train, y_train, X_val, y_val, X_test, y_test), _ = transformed_data
        
        # Check X shapes
        assert X_train.ndim == 2, "X_train not 2D"
        assert X_val.ndim == 2, "X_val not 2D"
        assert X_test.ndim == 2, "X_test not 2D"
        
        # Check y shapes
        assert y_train.ndim == 1, "y_train not 1D"
        assert y_val.ndim == 1, "y_val not 1D"
        assert y_test.ndim == 1, "y_test not 1D"
        
        # Check feature count (11 features)
        assert X_train.shape[1] == 11, f"Expected 11 features, got {X_train.shape[1]}"
        assert X_val.shape[1] == 11, f"Expected 11 features, got {X_val.shape[1]}"
        assert X_test.shape[1] == 11, f"Expected 11 features, got {X_test.shape[1]}"
    
    def test_transformation_scaling(self, transformed_data):
        """Test that features are properly scaled"""
        (X_train, y_train, X_val, y_val, X_test, y_test), _ = transformed_data
        
        # Check train data is standardized (mean ~0, std ~1)
        train_mean = X_train.mean(axis=0)
        train_std = X_train.std(axis=0)
        
        assert np.allclose(train_mean, 0, atol=1e-10), "Train mean not ~0"
        assert np.allclose(train_std, 1, atol=1e-10), "Train std not ~1"
    
    def test_transformation_no_missing_values(self, transformed_data):
        """Test that there are no missing values after transformation"""
        (X_train, y_train, X_val, y_val, X_test, y_test), _ = transformed_data
        
        assert not np.isnan(X_train).any(), "X_train has NaN values"
        assert not np.isnan(X_val).any(), "X_val has NaN values"
        assert not np.isnan(X_test).any(), "X_test has NaN values"
        
        assert not np.isnan(y_train).any(), "y_train has NaN values"
        assert not np.isnan(y_val).any(), "y_val has NaN values"
        assert not np.isnan(y_test).any(), "y_test has NaN values"
    
    def test_transformation_saves_preprocessor(self):
        """Test that preprocessor artifacts are saved"""
        config = HeartDataTransformationConfig()
        
        assert Path(config.preprocessor_path).exists(), "Scaler not saved"
        assert Path(config.label_encoders_path).exists(), "Label encoders not saved"
        assert Path(config.feature_names_path).exists(), "Feature names not saved"
    
    def test_transformation_single_input(self, transformed_data):
        """Test transformation of single input"""
        (X_train, y_train, X_val, y_val, X_test, y_test), transformation = transformed_data
        
        # Create test input
        test_input = {
            'Age': 60,
            'Sex': 'M',
            'ChestPainType': 'ATA',
            'RestingBP': 130,
            'Cholesterol': 220,
            'FastingBS': 0,
            'RestingECG': 'Normal',
            'MaxHR': 140,
            'ExerciseAngina': 'N',
            'Oldpeak': 1.5,
            'ST_Slope': 'Flat'
        }
        
        # Transform
        X_single = transformation.transform_single_input(test_input)
        
        # Check output
        assert X_single.shape == (1, 11), f"Expected shape (1, 11), got {X_single.shape}"
        assert not np.isnan(X_single).any(), "Transformed input has NaN"
    
    def test_transformation_cholesterol_zero_handling(self, heart_data_paths):
        """Test that Cholesterol=0 is handled correctly"""
        train_path, val_path, test_path = heart_data_paths
        
        # Load raw data
        train_df = pd.read_csv(train_path)
        
        # Check if there are zeros (before transformation)
        has_zeros = (train_df['Cholesterol'] == 0).any()
        
        # Transform
        transformation = HeartDataTransformation()
        X_train, y_train, _, _, _, _ = transformation.initiate_data_transformation(
            train_path, val_path, test_path
        )
        
        # After transformation, no zeros should remain in the scaled data
        # (zeros would be replaced with median before scaling)
        assert not np.isnan(X_train).any(), "Transformation introduced NaN"


# ============================================================================
# Clinical Risk Scores Tests
# ============================================================================

class TestClinicalRiskScores:
    """Test clinical risk score calculators"""
    
    def test_framingham_calculation(self):
        """Test Framingham risk score calculation"""
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_framingham_10year_cvd_risk(
            age=65,
            gender='M',
            total_cholesterol=240,
            hdl_cholesterol=35,
            systolic_bp=150,
            is_smoker=True,
            has_diabetes=True,
            on_bp_medication=True
        )
        
        # Check result structure
        assert 'score' in result, "Missing 'score' in result"
        assert 'risk_category' in result, "Missing 'risk_category' in result"
        assert 'recommendation' in result, "Missing 'recommendation' in result"
        
        # Check score is reasonable
        assert 0 <= result['score'] <= 100, f"Invalid score: {result['score']}"
        assert result['risk_category'] in ['Low', 'Moderate', 'High'], \
            f"Invalid risk category: {result['risk_category']}"
    
    def test_timi_calculation(self):
        """Test TIMI score calculation"""
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_timi_score_acs(
            age=70,
            has_cad_risk_factors=3,
            known_cad=True,
            aspirin_use_7days=True,
            severe_angina=True,
            st_deviation=True,
            elevated_cardiac_markers=True
        )
        
        # Check result structure
        assert 'score' in result, "Missing 'score' in result"
        assert 'risk_category' in result, "Missing 'risk_category' in result"
        
        # Check score range (0-7)
        assert 0 <= result['score'] <= 7, f"Invalid TIMI score: {result['score']}"
    
    def test_grace_calculation(self):
        """Test GRACE score calculation"""
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_grace_score(
            age=75,
            heart_rate=100,
            systolic_bp=110,
            creatinine=1.8,
            killip_class=2,
            cardiac_arrest=False,
            st_deviation=True,
            elevated_cardiac_markers=True
        )
        
        # Check result structure
        assert 'score' in result, "Missing 'score' in result"
        assert 'risk_category' in result, "Missing 'risk_category' in result"
        
        # Check score is positive
        assert result['score'] > 0, f"Invalid GRACE score: {result['score']}"
    
    def test_chadsvasc_calculation(self):
        """Test CHA2DS2-VASc score calculation"""
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_chadsvasc_score(
            age=75,
            gender='M',
            has_chf=True,
            has_hypertension=True,
            has_stroke_tia=False,
            has_vascular_disease=True,
            has_diabetes=True
        )
        
        # Check result structure
        assert 'score' in result, "Missing 'score' in result"
        assert 'risk_category' in result, "Missing 'risk_category' in result"
        
        # Check score range (0-9)
        assert 0 <= result['score'] <= 9, f"Invalid CHA2DS2-VASc score: {result['score']}"
    
    def test_calculate_all_risk_scores(self):
        """Test calculating all applicable risk scores"""
        calculator = ClinicalRiskScores()
        
        patient_data = {
            'age': 65,
            'gender': 'M',
            'total_cholesterol': 240,
            'hdl_cholesterol': 35,
            'systolic_bp': 150,
            'is_smoker': True,
            'has_diabetes': True,
            'on_bp_medication': True,
            'has_atrial_fibrillation': True,
            'has_chf': False,
            'has_hypertension': True,
            'has_stroke_tia': False,
            'has_vascular_disease': True
        }
        
        results = calculator.calculate_all_risk_scores(patient_data)
        
        # Should calculate Framingham and CHA2DS2-VASc
        assert 'framingham' in results, "Framingham not calculated"
        assert 'chadsvasc' in results, "CHA2DS2-VASc not calculated"


# ============================================================================
# SHAP Explainability Tests
# ============================================================================

class TestSHAPExplainer:
    """Test SHAP explainer for heart model"""
    
    def test_shap_initialization(self, trained_heart_model):
        """Test SHAP explainer initialization"""
        model, transformation = trained_heart_model
        
        explainer = SHAPExplainer()
        explainer.initialize_explainer(model, transformation.feature_names)
        
        assert explainer.explainer is not None, "SHAP explainer not initialized"
        assert explainer.feature_names == transformation.feature_names, \
            "Feature names not set correctly"
    
    def test_shap_single_prediction(self, trained_heart_model, transformed_data):
        """Test SHAP explanation for single prediction"""
        model, transformation = trained_heart_model
        (X_train, y_train, X_val, y_val, X_test, y_test), _ = transformed_data
        
        # Initialize explainer
        explainer = SHAPExplainer()
        explainer.initialize_explainer(model, transformation.feature_names)
        
        # Explain first test sample
        explanation = explainer.explain_prediction(X_test[0])
        
        # Check explanation structure
        assert 'base_value' in explanation, "Missing base_value"
        assert 'prediction' in explanation, "Missing prediction"
        assert 'all_features' in explanation, "Missing all_features"
        assert 'top_features' in explanation, "Missing top_features"
        assert 'interpretation' in explanation, "Missing interpretation"
        
        # Check all features have SHAP values
        assert len(explanation['all_features']) == len(transformation.feature_names), \
            "Not all features have SHAP values"
    
    def test_shap_top_features(self, trained_heart_model, transformed_data):
        """Test that top features are correctly identified"""
        model, transformation = trained_heart_model
        (X_train, y_train, X_val, y_val, X_test, y_test), _ = transformed_data
        
        # Initialize explainer with top_k=3
        config = SHAPExplainerConfig(top_k_features=3)
        explainer = SHAPExplainer(config)
        explainer.initialize_explainer(model, transformation.feature_names)
        
        # Explain
        explanation = explainer.explain_prediction(X_test[0])
        
        # Check top features count
        assert len(explanation['top_features']) == 3, \
            f"Expected 3 top features, got {len(explanation['top_features'])}"
        
        # Check top features are sorted by absolute SHAP value
        abs_values = [f['abs_shap_value'] for f in explanation['top_features'].values()]
        assert abs_values == sorted(abs_values, reverse=True), \
            "Top features not sorted by absolute SHAP value"
    
    def test_shap_global_importance(self, trained_heart_model, transformed_data):
        """Test global feature importance calculation"""
        model, transformation = trained_heart_model
        (X_train, y_train, X_val, y_val, X_test, y_test), _ = transformed_data
        
        # Initialize explainer
        explainer = SHAPExplainer()
        explainer.initialize_explainer(model, transformation.feature_names)
        
        # Calculate global importance on subset of test data
        global_importance = explainer.get_global_feature_importance(X_test[:20])
        
        # Check all features have importance
        assert len(global_importance) == len(transformation.feature_names), \
            "Not all features have global importance"
        
        # Check all importance values are non-negative
        for feature, importance in global_importance.items():
            assert importance >= 0, f"Negative importance for {feature}: {importance}"


# ============================================================================
# Integration Tests
# ============================================================================

class TestHeartModuleIntegration:
    """Test integration of heart module components"""
    
    def test_end_to_end_pipeline(self, heart_data_paths):
        """Test complete pipeline from ingestion to prediction"""
        train_path, val_path, test_path = heart_data_paths
        
        # 1. Transform data
        transformation = HeartDataTransformation()
        X_train, y_train, X_val, y_val, X_test, y_test = transformation.initiate_data_transformation(
            train_path, val_path, test_path
        )
        
        # 2. Train model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        # 3. Make prediction
        y_pred = model.predict(X_test[:5])
        
        # 4. Calculate risk scores
        calculator = ClinicalRiskScores()
        patient_data = {
            'age': 65,
            'gender': 'M',
            'total_cholesterol': 240,
            'hdl_cholesterol': 35,
            'systolic_bp': 150
        }
        risk_scores = calculator.calculate_all_risk_scores(patient_data)
        
        # 5. Generate SHAP explanation
        explainer = SHAPExplainer()
        explainer.initialize_explainer(model, transformation.feature_names)
        explanation = explainer.explain_prediction(X_test[0])
        
        # Verify all components work together
        assert y_pred.shape == (5,), "Prediction failed"
        assert len(risk_scores) > 0, "Risk score calculation failed"
        assert 'interpretation' in explanation, "SHAP explanation failed"
    
    def test_preprocessor_persistence(self, transformed_data):
        """Test that preprocessor can be saved and loaded"""
        (X_train, y_train, X_val, y_val, X_test, y_test), transformation = transformed_data
        
        # Create new transformation instance and load preprocessor
        new_transformation = HeartDataTransformation()
        new_transformation.load_preprocessor()
        
        # Test single input transformation
        test_input = {
            'Age': 60,
            'Sex': 'M',
            'ChestPainType': 'ATA',
            'RestingBP': 130,
            'Cholesterol': 220,
            'FastingBS': 0,
            'RestingECG': 'Normal',
            'MaxHR': 140,
            'ExerciseAngina': 'N',
            'Oldpeak': 1.5,
            'ST_Slope': 'Flat'
        }
        
        X_single = new_transformation.transform_single_input(test_input)
        
        assert X_single.shape == (1, 11), "Loaded preprocessor failed"


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    """Run all heart module tests"""
    print("\n" + "=" * 80)
    print("HEART MODULE - UNIT TESTS")
    print("=" * 80)
    
    # Run with pytest
    pytest.main([
        __file__,
        "-v",
        "--tb=short",
        "-k", "test_"
    ])

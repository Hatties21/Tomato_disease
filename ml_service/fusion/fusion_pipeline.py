"""
Fusion Pipeline Integration

This module provides a high-level interface for integrating multi-modal fusion
with the existing prediction pipeline.

Author: Advanced Cardiopulmonary Diagnosis System
Date: January 27, 2026
"""

from typing import Dict, List, Optional
import numpy as np

from ml_service.fusion.multimodal_fusion import MultiModalFusion, create_fusion_model
from ml_service.fusion.pathophysiology_rules import PathophysiologyRules
from ml_service.fusion.urgency_classifier import UrgencyClassifier
from ml_service.logger import logging
from ml_service.exceptions import FusionException
import sys


class FusionPipeline:
    """
    High-level fusion pipeline that integrates:
    1. Multi-modal fusion model
    2. Pathophysiology-based comorbidity detection
    3. Clinical urgency prioritization
    """
    
    def __init__(
        self,
        fusion_model_path: Optional[str] = None,
        use_fusion_model: bool = False
    ):
        """
        Initialize fusion pipeline
        
        Args:
            fusion_model_path: Path to trained fusion model (optional)
            use_fusion_model: Whether to use fusion model or just rules
        """
        self.use_fusion_model = use_fusion_model
        
        # Initialize components
        if use_fusion_model:
            self.fusion_model = create_fusion_model(fusion_model_path)
            logging.info("Fusion model initialized")
        else:
            self.fusion_model = None
            logging.info("Fusion model disabled - using rule-based fusion only")
        
        self.pathophysiology_rules = PathophysiologyRules()
        self.urgency_classifier = UrgencyClassifier()
        
        logging.info("Fusion pipeline initialized")
    
    def predict(
        self,
        lung_predictions: Optional[Dict] = None,
        cardiac_predictions: Optional[Dict] = None,
        lab_results: Optional[Dict] = None,
        symptoms: Optional[Dict] = None,
        clinical_measurements: Optional[Dict] = None
    ) -> Dict:
        """
        Run complete fusion pipeline
        
        Args:
            lung_predictions: Lung disease predictions
            cardiac_predictions: Cardiac disease predictions
            lab_results: Laboratory test results
            symptoms: Clinical symptoms
            clinical_measurements: Clinical measurements (CTR, effusion, etc.)
            
        Returns:
            Integrated prediction with comorbidities and urgency
        """
        try:
            result = {
                'fusion_used': self.use_fusion_model,
                'lung_findings': [],
                'cardiac_findings': [],
                'integrated_findings': [],
                'comorbidities': [],
                'urgency_assessment': {},
                'primary_diagnosis': None,
                'modality_contributions': []
            }
            
            # Extract findings from predictions
            lung_findings = self._extract_findings(lung_predictions, 'lung')
            cardiac_findings = self._extract_findings(cardiac_predictions, 'cardiac')
            
            result['lung_findings'] = lung_findings
            result['cardiac_findings'] = cardiac_findings
            
            # Multi-modal fusion (if enabled)
            if self.use_fusion_model and self.fusion_model:
                fusion_result = self._run_fusion_model(
                    lung_predictions, cardiac_predictions, lab_results, symptoms
                )
                result['integrated_findings'] = fusion_result['detected_diseases']
                result['modality_contributions'] = fusion_result['modality_contributions']
                result['primary_diagnosis'] = fusion_result['primary_diagnosis']
            else:
                # Simple rule-based fusion (combine lung + cardiac)
                all_findings = lung_findings + cardiac_findings
                all_findings.sort(key=lambda x: x['probability'], reverse=True)
                result['integrated_findings'] = all_findings
                result['primary_diagnosis'] = all_findings[0]['disease'] if all_findings else 'No Disease Detected'
            
            # Pathophysiology-based comorbidity detection
            comorbidities = self._detect_comorbidities(
                lung_predictions, cardiac_predictions, clinical_measurements, lab_results
            )
            result['comorbidities'] = comorbidities
            
            # Clinical urgency prioritization
            urgency_assessment = self._prioritize_urgency(
                result['integrated_findings']
            )
            result['urgency_assessment'] = urgency_assessment
            
            logging.info(f"Fusion pipeline completed: {len(result['integrated_findings'])} findings, "
                        f"{len(comorbidities)} comorbidities, "
                        f"urgency level: {urgency_assessment.get('summary', 'N/A')}")
            
            return result
            
        except Exception as e:
            raise FusionException(e, sys)
    
    def _extract_findings(
        self,
        predictions: Optional[Dict],
        modality: str
    ) -> List[Dict]:
        """Extract findings from prediction dictionary"""
        if not predictions:
            return []
        
        findings = []
        
        # Handle different prediction formats
        if 'predictions' in predictions:
            # Format: {'predictions': [{'disease': 'X', 'probability': 0.8}]}
            findings = predictions['predictions']
        elif 'detected_diseases' in predictions:
            # Format: {'detected_diseases': [{'disease': 'X', 'probability': 0.8}]}
            findings = predictions['detected_diseases']
        elif isinstance(predictions, dict):
            # Format: {'Disease1': 0.8, 'Disease2': 0.6}
            findings = [
                {'disease': disease, 'probability': prob, 'modality': modality}
                for disease, prob in predictions.items()
                if isinstance(prob, (int, float)) and prob > 0.3
            ]
        
        return findings
    
    def _run_fusion_model(
        self,
        lung_predictions: Optional[Dict],
        cardiac_predictions: Optional[Dict],
        lab_results: Optional[Dict],
        symptoms: Optional[Dict]
    ) -> Dict:
        """Run multi-modal fusion model"""
        
        # Prepare inputs
        lung_data = self._prepare_lung_data(lung_predictions)
        cardiac_data = self._prepare_cardiac_data(cardiac_predictions)
        lab_data = self._prepare_lab_data(lab_results)
        symptom_data = self._prepare_symptom_data(symptoms)
        
        # Run fusion model
        result = self.fusion_model.predict(
            lung_data=lung_data,
            cardiac_data=cardiac_data,
            lab_data=lab_data,
            symptom_data=symptom_data
        )
        
        return result
    
    def _prepare_lung_data(self, lung_predictions: Optional[Dict]) -> Optional[np.ndarray]:
        """Prepare lung data for fusion model (14 disease probabilities)"""
        if not lung_predictions:
            return None
        
        # Extract 14 lung disease probabilities
        lung_diseases = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Effusion', 'Emphysema', 'Fibrosis', 'Hernia',
            'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening',
            'Pneumonia', 'Pneumothorax'
        ]
        
        lung_data = np.zeros(14)
        
        if 'predictions' in lung_predictions:
            for pred in lung_predictions['predictions']:
                disease = pred['disease']
                prob = pred['probability']
                if disease in lung_diseases:
                    idx = lung_diseases.index(disease)
                    lung_data[idx] = prob
        elif isinstance(lung_predictions, dict):
            for i, disease in enumerate(lung_diseases):
                lung_data[i] = lung_predictions.get(disease, 0.0)
        
        return lung_data
    
    def _prepare_cardiac_data(self, cardiac_predictions: Optional[Dict]) -> Optional[np.ndarray]:
        """Prepare cardiac data for fusion model (10 features)"""
        if not cardiac_predictions:
            return None
        
        # Extract cardiac features (simplified - 10 features)
        cardiac_data = np.zeros(10)
        
        # Feature 0-5: Disease probabilities
        cardiac_diseases = ['Heart_Disease', 'Heart_Failure', 'Arrhythmia', 
                           'Coronary_Artery_Disease', 'Valvular_Disease', 'Myocardial_Infarction']
        
        for i, disease in enumerate(cardiac_diseases):
            if i < 6:
                cardiac_data[i] = cardiac_predictions.get(disease, 0.0)
        
        # Feature 6-9: Risk scores (normalized 0-1)
        if 'risk_scores' in cardiac_predictions:
            risk_scores = cardiac_predictions['risk_scores']
            cardiac_data[6] = risk_scores.get('framingham_risk', 0.0) / 100.0  # Normalize
            cardiac_data[7] = risk_scores.get('timi_score', 0.0) / 7.0  # Normalize
            cardiac_data[8] = risk_scores.get('grace_score', 0.0) / 300.0  # Normalize
            cardiac_data[9] = risk_scores.get('chadsvasc_score', 0.0) / 9.0  # Normalize
        
        return cardiac_data
    
    def _prepare_lab_data(self, lab_results: Optional[Dict]) -> Optional[np.ndarray]:
        """Prepare lab data for fusion model (8 features)"""
        if not lab_results:
            return None
        
        # Extract lab values (normalized)
        lab_data = np.zeros(8)
        
        # Common lab tests
        lab_data[0] = lab_results.get('troponin', 0.0) / 10.0  # Normalize
        lab_data[1] = lab_results.get('bnp', 0.0) / 1000.0  # Normalize
        lab_data[2] = lab_results.get('creatinine', 0.0) / 5.0  # Normalize
        lab_data[3] = lab_results.get('wbc', 0.0) / 20.0  # Normalize
        lab_data[4] = lab_results.get('hemoglobin', 0.0) / 20.0  # Normalize
        lab_data[5] = lab_results.get('platelets', 0.0) / 500.0  # Normalize
        lab_data[6] = lab_results.get('sodium', 0.0) / 150.0  # Normalize
        lab_data[7] = lab_results.get('potassium', 0.0) / 7.0  # Normalize
        
        return lab_data
    
    def _prepare_symptom_data(self, symptoms: Optional[Dict]) -> Optional[np.ndarray]:
        """Prepare symptom data for fusion model (12 features)"""
        if not symptoms:
            return None
        
        # Extract symptoms (binary 0/1)
        symptom_data = np.zeros(12)
        
        # Common symptoms
        symptom_list = [
            'chest_pain', 'dyspnea', 'cough', 'fever',
            'fatigue', 'palpitations', 'syncope', 'edema',
            'orthopnea', 'paroxysmal_nocturnal_dyspnea', 'hemoptysis', 'wheezing'
        ]
        
        for i, symptom in enumerate(symptom_list):
            if i < 12:
                symptom_data[i] = 1.0 if symptoms.get(symptom, False) else 0.0
        
        return symptom_data
    
    def _detect_comorbidities(
        self,
        lung_predictions: Optional[Dict],
        cardiac_predictions: Optional[Dict],
        clinical_measurements: Optional[Dict],
        lab_results: Optional[Dict]
    ) -> List[Dict]:
        """Detect comorbidities using pathophysiology rules"""
        
        # Convert predictions to probability dictionaries
        lung_probs = {}
        if lung_predictions:
            if 'predictions' in lung_predictions:
                lung_probs = {p['disease']: p['probability'] for p in lung_predictions['predictions']}
            elif isinstance(lung_predictions, dict):
                lung_probs = {k: v for k, v in lung_predictions.items() if isinstance(v, (int, float))}
        
        cardiac_probs = {}
        if cardiac_predictions:
            if 'predictions' in cardiac_predictions:
                cardiac_probs = {p['disease']: p['probability'] for p in cardiac_predictions['predictions']}
            elif isinstance(cardiac_predictions, dict):
                cardiac_probs = {k: v for k, v in cardiac_predictions.items() if isinstance(v, (int, float))}
        
        # Detect comorbidities
        comorbidities = self.pathophysiology_rules.detect_comorbidities(
            lung_probs, cardiac_probs, clinical_measurements, lab_results
        )
        
        # Generate report
        report = self.pathophysiology_rules.generate_comorbidity_report(comorbidities)
        
        return report.get('comorbidities', [])
    
    def _prioritize_urgency(
        self,
        findings: List[Dict]
    ) -> Dict:
        """Prioritize findings by clinical urgency"""
        
        # Classify urgency
        classifications = self.urgency_classifier.classify_findings(findings)
        
        # Generate report
        report = self.urgency_classifier.generate_urgency_report(classifications)
        
        return report


if __name__ == "__main__":
    # Test fusion pipeline
    print("Testing Fusion Pipeline Integration...")
    
    # Create pipeline (without fusion model for now)
    pipeline = FusionPipeline(use_fusion_model=False)
    print("✓ Pipeline initialized")
    
    # Test case: Lung + Cardiac predictions
    print("\n" + "="*80)
    print("Test Case: Integrated Prediction")
    print("="*80)
    
    lung_preds = {
        'predictions': [
            {'disease': 'Pneumonia', 'probability': 0.85},
            {'disease': 'Edema', 'probability': 0.65},
            {'disease': 'Cardiomegaly', 'probability': 0.55}
        ]
    }
    
    cardiac_preds = {
        'Heart_Failure': 0.75,
        'Heart_Disease': 0.60,
        'risk_scores': {
            'framingham_risk': 25.0,
            'timi_score': 4,
            'grace_score': 150,
            'chadsvasc_score': 3
        }
    }
    
    clinical_measurements = {
        'ctr': 0.58,
        'effusion_volume': 500
    }
    
    # Run pipeline
    result = pipeline.predict(
        lung_predictions=lung_preds,
        cardiac_predictions=cardiac_preds,
        clinical_measurements=clinical_measurements
    )
    
    print(f"\nIntegrated Findings: {len(result['integrated_findings'])}")
    print(f"Primary Diagnosis: {result['primary_diagnosis']}")
    print(f"Comorbidities Detected: {len(result['comorbidities'])}")
    print(f"Urgency: {result['urgency_assessment']['summary']}")
    
    print("\n✓ Fusion Pipeline test passed!")

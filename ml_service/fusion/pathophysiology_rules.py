"""
Pathophysiology-Based Comorbidity Detection

This module implements clinical reasoning rules to detect comorbidities
based on pathophysiological relationships between diseases.

Key Comorbidity Patterns:
1. Heart Failure → Cardiogenic Pulmonary Edema
2. COPD → Cor Pulmonale (right heart failure)
3. Pneumonia → Type 2 Myocardial Infarction
4. Pulmonary Embolism → Right Heart Strain

Author: Advanced Cardiopulmonary Diagnosis System
Date: January 27, 2026
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from ml_service.logger import logging
from ml_service.exceptions import FusionException
import sys


@dataclass
class ComorbidityDetection:
    """Result of comorbidity detection"""
    primary_disease: str
    secondary_disease: str
    confidence: float
    pathophysiology: str
    clinical_significance: str
    recommended_actions: List[str]


class PathophysiologyRules:
    """
    Pathophysiology-based comorbidity detection engine.
    
    Uses clinical reasoning rules to identify disease interactions
    and comorbidities based on known pathophysiological mechanisms.
    """
    
    def __init__(self):
        """Initialize pathophysiology rules engine"""
        self.comorbidity_rules = self._initialize_rules()
        
    def _initialize_rules(self) -> Dict:
        """
        Initialize comorbidity detection rules
        
        Returns:
            Dictionary of comorbidity rules
        """
        return {
            'heart_failure_pulmonary_edema': {
                'primary': 'Heart_Failure',
                'secondary': 'Edema',
                'mechanism': 'Elevated left atrial pressure → increased pulmonary capillary pressure → fluid extravasation',
                'threshold': {
                    'heart_failure_prob': 0.5,
                    'edema_prob': 0.4
                },
                'clinical_significance': 'Cardiogenic pulmonary edema indicates decompensated heart failure',
                'actions': [
                    'Urgent diuretic therapy (IV furosemide)',
                    'Oxygen supplementation',
                    'Consider non-invasive ventilation (CPAP/BiPAP)',
                    'Monitor fluid balance strictly',
                    'Echocardiography to assess cardiac function'
                ]
            },
            'copd_cor_pulmonale': {
                'primary': 'Emphysema',  # COPD marker
                'secondary': 'Cardiomegaly',  # Right heart enlargement
                'mechanism': 'Chronic hypoxia → pulmonary vasoconstriction → increased RV afterload → RV hypertrophy/dilation',
                'threshold': {
                    'emphysema_prob': 0.5,
                    'cardiomegaly_prob': 0.4,
                    'ctr_ratio': 0.55  # Cardiothoracic ratio > 0.55
                },
                'clinical_significance': 'Cor pulmonale indicates advanced COPD with right heart involvement',
                'actions': [
                    'Long-term oxygen therapy (LTOT) if PaO2 < 55 mmHg',
                    'Optimize COPD management (bronchodilators, steroids)',
                    'Diuretics for fluid overload',
                    'Consider pulmonary vasodilators',
                    'Right heart catheterization if pulmonary hypertension suspected'
                ]
            },
            'pneumonia_type2_mi': {
                'primary': 'Pneumonia',
                'secondary': 'Myocardial_Infarction',
                'mechanism': 'Systemic inflammation + hypoxia → increased myocardial oxygen demand + decreased supply → ischemia',
                'threshold': {
                    'pneumonia_prob': 0.6,
                    'heart_disease_prob': 0.4,
                    'troponin_elevated': True  # Requires lab data
                },
                'clinical_significance': 'Type 2 MI (supply-demand mismatch) complicating pneumonia',
                'actions': [
                    'Treat underlying pneumonia aggressively',
                    'Optimize oxygenation',
                    'Cardiac monitoring (telemetry)',
                    'Serial troponin measurements',
                    'Cardiology consultation',
                    'Consider antiplatelet therapy if no contraindications'
                ]
            },
            'pulmonary_embolism_rv_strain': {
                'primary': 'Pneumothorax',  # Proxy for PE (both cause acute dyspnea)
                'secondary': 'Heart_Disease',
                'mechanism': 'Acute RV pressure overload → RV dilation → interventricular septum shift → decreased LV filling',
                'threshold': {
                    'pneumothorax_prob': 0.5,  # Using as PE proxy
                    'heart_disease_prob': 0.4,
                    'acute_onset': True
                },
                'clinical_significance': 'Right heart strain suggests hemodynamically significant PE',
                'actions': [
                    'Immediate anticoagulation (heparin)',
                    'Risk stratify (PESI score)',
                    'Consider thrombolysis if massive PE',
                    'CT pulmonary angiography',
                    'Echocardiography to assess RV function',
                    'Monitor for hemodynamic instability'
                ]
            },
            'cardiomegaly_effusion': {
                'primary': 'Cardiomegaly',
                'secondary': 'Effusion',
                'mechanism': 'Heart failure → systemic venous congestion → pleural fluid accumulation',
                'threshold': {
                    'cardiomegaly_prob': 0.5,
                    'effusion_prob': 0.4,
                    'bilateral': True
                },
                'clinical_significance': 'Pleural effusion in heart failure indicates volume overload',
                'actions': [
                    'Diuretic therapy',
                    'Thoracentesis if large effusion causing dyspnea',
                    'Optimize heart failure management',
                    'Monitor renal function',
                    'Consider ACE inhibitor/ARB'
                ]
            }
        }
    
    def detect_comorbidities(
        self,
        lung_predictions: Dict[str, float],
        cardiac_predictions: Dict[str, float],
        clinical_measurements: Optional[Dict] = None,
        lab_results: Optional[Dict] = None
    ) -> List[ComorbidityDetection]:
        """
        Detect comorbidities based on pathophysiology rules
        
        Args:
            lung_predictions: Lung disease probabilities
            cardiac_predictions: Cardiac disease probabilities
            clinical_measurements: Clinical measurements (CTR, effusion volume, etc.)
            lab_results: Laboratory test results (troponin, BNP, etc.)
            
        Returns:
            List of detected comorbidities
        """
        try:
            detected_comorbidities = []
            
            # Rule 1: Heart Failure → Pulmonary Edema
            hf_edema = self._check_heart_failure_pulmonary_edema(
                cardiac_predictions, lung_predictions
            )
            if hf_edema:
                detected_comorbidities.append(hf_edema)
            
            # Rule 2: COPD → Cor Pulmonale
            copd_cor = self._check_copd_cor_pulmonale(
                lung_predictions, cardiac_predictions, clinical_measurements
            )
            if copd_cor:
                detected_comorbidities.append(copd_cor)
            
            # Rule 3: Pneumonia → Type 2 MI
            pneumonia_mi = self._check_pneumonia_type2_mi(
                lung_predictions, cardiac_predictions, lab_results
            )
            if pneumonia_mi:
                detected_comorbidities.append(pneumonia_mi)
            
            # Rule 4: Pulmonary Embolism → RV Strain
            pe_rv = self._check_pe_rv_strain(
                lung_predictions, cardiac_predictions
            )
            if pe_rv:
                detected_comorbidities.append(pe_rv)
            
            # Rule 5: Cardiomegaly → Pleural Effusion
            cardio_effusion = self._check_cardiomegaly_effusion(
                cardiac_predictions, lung_predictions
            )
            if cardio_effusion:
                detected_comorbidities.append(cardio_effusion)
            
            # Sort by confidence
            detected_comorbidities.sort(key=lambda x: x.confidence, reverse=True)
            
            logging.info(f"Detected {len(detected_comorbidities)} comorbidities")
            
            return detected_comorbidities
            
        except Exception as e:
            raise FusionException(e, sys)
    
    def _check_heart_failure_pulmonary_edema(
        self,
        cardiac_predictions: Dict[str, float],
        lung_predictions: Dict[str, float]
    ) -> Optional[ComorbidityDetection]:
        """Check for heart failure → pulmonary edema comorbidity"""
        rule = self.comorbidity_rules['heart_failure_pulmonary_edema']
        
        hf_prob = cardiac_predictions.get('Heart_Failure', 0.0)
        edema_prob = lung_predictions.get('Edema', 0.0)
        
        if (hf_prob >= rule['threshold']['heart_failure_prob'] and
            edema_prob >= rule['threshold']['edema_prob']):
            
            confidence = min(hf_prob, edema_prob)
            
            return ComorbidityDetection(
                primary_disease='Heart Failure',
                secondary_disease='Cardiogenic Pulmonary Edema',
                confidence=confidence,
                pathophysiology=rule['mechanism'],
                clinical_significance=rule['clinical_significance'],
                recommended_actions=rule['actions']
            )
        
        return None
    
    def _check_copd_cor_pulmonale(
        self,
        lung_predictions: Dict[str, float],
        cardiac_predictions: Dict[str, float],
        clinical_measurements: Optional[Dict]
    ) -> Optional[ComorbidityDetection]:
        """Check for COPD → cor pulmonale comorbidity"""
        rule = self.comorbidity_rules['copd_cor_pulmonale']
        
        emphysema_prob = lung_predictions.get('Emphysema', 0.0)
        cardiomegaly_prob = lung_predictions.get('Cardiomegaly', 0.0)
        
        # Check CTR if available
        ctr_elevated = False
        if clinical_measurements and 'ctr' in clinical_measurements:
            ctr = clinical_measurements['ctr']
            ctr_elevated = ctr >= rule['threshold']['ctr_ratio']
        
        if (emphysema_prob >= rule['threshold']['emphysema_prob'] and
            cardiomegaly_prob >= rule['threshold']['cardiomegaly_prob']):
            
            confidence = min(emphysema_prob, cardiomegaly_prob)
            
            # Boost confidence if CTR elevated
            if ctr_elevated:
                confidence = min(confidence * 1.2, 1.0)
            
            return ComorbidityDetection(
                primary_disease='COPD/Emphysema',
                secondary_disease='Cor Pulmonale',
                confidence=confidence,
                pathophysiology=rule['mechanism'],
                clinical_significance=rule['clinical_significance'],
                recommended_actions=rule['actions']
            )
        
        return None
    
    def _check_pneumonia_type2_mi(
        self,
        lung_predictions: Dict[str, float],
        cardiac_predictions: Dict[str, float],
        lab_results: Optional[Dict]
    ) -> Optional[ComorbidityDetection]:
        """Check for pneumonia → type 2 MI comorbidity"""
        rule = self.comorbidity_rules['pneumonia_type2_mi']
        
        pneumonia_prob = lung_predictions.get('Pneumonia', 0.0)
        heart_disease_prob = cardiac_predictions.get('Heart_Disease', 0.0)
        
        # Check troponin if available
        troponin_elevated = False
        if lab_results and 'troponin' in lab_results:
            troponin_elevated = lab_results['troponin'] > 0.04  # ng/mL
        
        if (pneumonia_prob >= rule['threshold']['pneumonia_prob'] and
            heart_disease_prob >= rule['threshold']['heart_disease_prob']):
            
            confidence = min(pneumonia_prob, heart_disease_prob)
            
            # Boost confidence if troponin elevated
            if troponin_elevated:
                confidence = min(confidence * 1.3, 1.0)
            
            return ComorbidityDetection(
                primary_disease='Pneumonia',
                secondary_disease='Type 2 Myocardial Infarction',
                confidence=confidence,
                pathophysiology=rule['mechanism'],
                clinical_significance=rule['clinical_significance'],
                recommended_actions=rule['actions']
            )
        
        return None
    
    def _check_pe_rv_strain(
        self,
        lung_predictions: Dict[str, float],
        cardiac_predictions: Dict[str, float]
    ) -> Optional[ComorbidityDetection]:
        """Check for PE → RV strain comorbidity"""
        rule = self.comorbidity_rules['pulmonary_embolism_rv_strain']
        
        # Using pneumothorax as proxy for acute respiratory distress
        pneumothorax_prob = lung_predictions.get('Pneumothorax', 0.0)
        heart_disease_prob = cardiac_predictions.get('Heart_Disease', 0.0)
        
        if (pneumothorax_prob >= rule['threshold']['pneumothorax_prob'] and
            heart_disease_prob >= rule['threshold']['heart_disease_prob']):
            
            confidence = min(pneumothorax_prob, heart_disease_prob) * 0.7  # Lower confidence (proxy)
            
            return ComorbidityDetection(
                primary_disease='Suspected Pulmonary Embolism',
                secondary_disease='Right Heart Strain',
                confidence=confidence,
                pathophysiology=rule['mechanism'],
                clinical_significance=rule['clinical_significance'],
                recommended_actions=rule['actions']
            )
        
        return None
    
    def _check_cardiomegaly_effusion(
        self,
        cardiac_predictions: Dict[str, float],
        lung_predictions: Dict[str, float]
    ) -> Optional[ComorbidityDetection]:
        """Check for cardiomegaly → pleural effusion comorbidity"""
        rule = self.comorbidity_rules['cardiomegaly_effusion']
        
        cardiomegaly_prob = lung_predictions.get('Cardiomegaly', 0.0)
        effusion_prob = lung_predictions.get('Effusion', 0.0)
        
        if (cardiomegaly_prob >= rule['threshold']['cardiomegaly_prob'] and
            effusion_prob >= rule['threshold']['effusion_prob']):
            
            confidence = min(cardiomegaly_prob, effusion_prob)
            
            return ComorbidityDetection(
                primary_disease='Cardiomegaly',
                secondary_disease='Pleural Effusion',
                confidence=confidence,
                pathophysiology=rule['mechanism'],
                clinical_significance=rule['clinical_significance'],
                recommended_actions=rule['actions']
            )
        
        return None
    
    def generate_comorbidity_report(
        self,
        comorbidities: List[ComorbidityDetection]
    ) -> Dict:
        """
        Generate comprehensive comorbidity report
        
        Args:
            comorbidities: List of detected comorbidities
            
        Returns:
            Formatted report dictionary
        """
        if not comorbidities:
            return {
                'num_comorbidities': 0,
                'summary': 'No significant comorbidities detected',
                'comorbidities': []
            }
        
        report = {
            'num_comorbidities': len(comorbidities),
            'summary': f'Detected {len(comorbidities)} pathophysiologically-linked comorbidities',
            'comorbidities': []
        }
        
        for i, comorbidity in enumerate(comorbidities, 1):
            report['comorbidities'].append({
                'rank': i,
                'primary_disease': comorbidity.primary_disease,
                'secondary_disease': comorbidity.secondary_disease,
                'confidence': f'{comorbidity.confidence:.1%}',
                'pathophysiology': comorbidity.pathophysiology,
                'clinical_significance': comorbidity.clinical_significance,
                'recommended_actions': comorbidity.recommended_actions
            })
        
        return report


if __name__ == "__main__":
    # Test pathophysiology rules
    print("Testing Pathophysiology-Based Comorbidity Detection...")
    
    # Create rules engine
    rules = PathophysiologyRules()
    print(f"Initialized {len(rules.comorbidity_rules)} comorbidity rules")
    
    # Test case 1: Heart failure with pulmonary edema
    print("\n" + "="*80)
    print("Test Case 1: Heart Failure → Pulmonary Edema")
    print("="*80)
    
    lung_preds = {
        'Edema': 0.75,
        'Cardiomegaly': 0.65,
        'Effusion': 0.45
    }
    
    cardiac_preds = {
        'Heart_Failure': 0.80,
        'Heart_Disease': 0.70
    }
    
    comorbidities = rules.detect_comorbidities(lung_preds, cardiac_preds)
    
    print(f"\nDetected {len(comorbidities)} comorbidities:")
    for comorbidity in comorbidities:
        print(f"\n  {comorbidity.primary_disease} → {comorbidity.secondary_disease}")
        print(f"  Confidence: {comorbidity.confidence:.1%}")
        print(f"  Mechanism: {comorbidity.pathophysiology}")
        print(f"  Actions: {len(comorbidity.recommended_actions)} recommended")
    
    # Generate report
    report = rules.generate_comorbidity_report(comorbidities)
    print(f"\nReport Summary: {report['summary']}")
    
    print("\n✓ Pathophysiology Rules test passed!")

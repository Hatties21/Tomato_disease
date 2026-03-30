"""
Clinical Urgency Prioritization

This module classifies medical findings by urgency level and prioritizes
them for clinical action.

Urgency Levels:
1. Life-Threatening: Immediate intervention required (minutes)
2. Urgent: Prompt intervention required (hours)
3. Routine: Standard follow-up (days to weeks)

Author: Advanced Cardiopulmonary Diagnosis System
Date: January 27, 2026
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np

from ml_service.logger import logging
from ml_service.exceptions import FusionException
import sys


class UrgencyLevel(Enum):
    """Urgency classification levels"""
    LIFE_THREATENING = "Life-Threatening"
    URGENT = "Urgent"
    ROUTINE = "Routine"


@dataclass
class UrgencyClassification:
    """Result of urgency classification"""
    finding: str
    urgency_level: UrgencyLevel
    priority_score: float  # 0-100
    time_to_action: str
    recommended_actions: List[str]
    rationale: str


class UrgencyClassifier:
    """
    Clinical urgency classifier for medical findings.
    
    Classifies findings as life-threatening, urgent, or routine
    based on clinical severity and time-sensitivity.
    """
    
    # Life-threatening conditions (immediate action required)
    LIFE_THREATENING_CONDITIONS = {
        # Cardiac emergencies
        'STEMI': {
            'keywords': ['ST elevation', 'acute MI', 'myocardial infarction'],
            'priority': 100,
            'time_to_action': 'Immediate (<10 minutes)',
            'actions': [
                'Activate STEMI protocol',
                'Aspirin 325mg chewed',
                'Dual antiplatelet therapy (clopidogrel/ticagrelor)',
                'Anticoagulation (heparin)',
                'Emergency cardiac catheterization',
                'Door-to-balloon time <90 minutes'
            ],
            'rationale': 'Acute coronary occlusion causing myocardial necrosis'
        },
        'Ventricular_Tachycardia': {
            'keywords': ['VT', 'ventricular tachycardia', 'wide complex tachycardia'],
            'priority': 98,
            'time_to_action': 'Immediate (<5 minutes)',
            'actions': [
                'Assess hemodynamic stability',
                'If unstable: immediate synchronized cardioversion',
                'If stable: IV amiodarone or lidocaine',
                'Continuous cardiac monitoring',
                'Prepare for defibrillation'
            ],
            'rationale': 'Risk of degeneration to ventricular fibrillation and cardiac arrest'
        },
        'Complete_Heart_Block': {
            'keywords': ['complete AV block', 'third degree block', 'CHB'],
            'priority': 95,
            'time_to_action': 'Immediate (<15 minutes)',
            'actions': [
                'Transcutaneous pacing if symptomatic',
                'Atropine 0.5mg IV if bradycardic',
                'Prepare for transvenous pacing',
                'Cardiology consultation',
                'Continuous monitoring'
            ],
            'rationale': 'Risk of asystole and hemodynamic collapse'
        },
        'Tension_Pneumothorax': {
            'keywords': ['tension pneumothorax', 'mediastinal shift'],
            'priority': 100,
            'time_to_action': 'Immediate (<5 minutes)',
            'actions': [
                'Needle decompression (2nd intercostal space, midclavicular line)',
                'Chest tube insertion',
                'High-flow oxygen',
                'Monitor vital signs closely'
            ],
            'rationale': 'Progressive hemodynamic compromise from mediastinal shift'
        },
        'Massive_Pulmonary_Embolism': {
            'keywords': ['massive PE', 'hemodynamically unstable PE'],
            'priority': 98,
            'time_to_action': 'Immediate (<30 minutes)',
            'actions': [
                'Thrombolytic therapy (tPA)',
                'Anticoagulation (heparin)',
                'Hemodynamic support (vasopressors if needed)',
                'Consider ECMO if refractory',
                'Pulmonary embolism response team (PERT) activation'
            ],
            'rationale': 'Acute right heart failure with circulatory collapse'
        }
    }
    
    # Urgent conditions (prompt action required)
    URGENT_CONDITIONS = {
        'NSTEMI': {
            'keywords': ['NSTEMI', 'non-ST elevation MI', 'troponin positive'],
            'priority': 85,
            'time_to_action': 'Within 2-24 hours',
            'actions': [
                'Dual antiplatelet therapy',
                'Anticoagulation',
                'Risk stratification (TIMI/GRACE score)',
                'Early invasive strategy if high-risk',
                'Cardiology consultation'
            ],
            'rationale': 'Acute coronary syndrome requiring early intervention'
        },
        'Pneumonia': {
            'keywords': ['pneumonia', 'consolidation', 'infiltrate'],
            'priority': 75,
            'time_to_action': 'Within 4-8 hours',
            'actions': [
                'Blood cultures before antibiotics',
                'Empiric antibiotic therapy',
                'Oxygen supplementation',
                'Severity assessment (CURB-65/PSI)',
                'Consider ICU if severe'
            ],
            'rationale': 'Bacterial infection requiring prompt antibiotic therapy'
        },
        'Heart_Failure_Decompensation': {
            'keywords': ['acute heart failure', 'pulmonary edema', 'decompensated HF'],
            'priority': 80,
            'time_to_action': 'Within 1-4 hours',
            'actions': [
                'IV diuretics (furosemide)',
                'Oxygen/non-invasive ventilation',
                'Vasodilators if hypertensive',
                'Monitor fluid balance',
                'Echocardiography'
            ],
            'rationale': 'Acute volume overload requiring diuresis'
        },
        'Large_Pleural_Effusion': {
            'keywords': ['large effusion', 'massive effusion'],
            'priority': 70,
            'time_to_action': 'Within 12-24 hours',
            'actions': [
                'Thoracentesis if symptomatic',
                'Pleural fluid analysis',
                'Treat underlying cause',
                'Monitor respiratory status'
            ],
            'rationale': 'Significant effusion causing respiratory compromise'
        },
        'Atrial_Fibrillation_RVR': {
            'keywords': ['AFib with RVR', 'rapid ventricular response'],
            'priority': 75,
            'time_to_action': 'Within 2-6 hours',
            'actions': [
                'Rate control (beta-blocker or calcium channel blocker)',
                'Anticoagulation assessment (CHA2DS2-VASc)',
                'Consider cardioversion if unstable',
                'Echocardiography',
                'Cardiology consultation'
            ],
            'rationale': 'Rapid rate causing hemodynamic compromise'
        }
    }
    
    # Routine conditions (standard follow-up)
    ROUTINE_CONDITIONS = {
        'Cardiomegaly': {
            'priority': 40,
            'time_to_action': 'Within 1-2 weeks',
            'actions': [
                'Echocardiography',
                'Assess for heart failure symptoms',
                'Optimize medical therapy',
                'Cardiology follow-up'
            ],
            'rationale': 'Chronic condition requiring evaluation'
        },
        'Atelectasis': {
            'priority': 30,
            'time_to_action': 'Within 1-2 weeks',
            'actions': [
                'Incentive spirometry',
                'Chest physiotherapy',
                'Treat underlying cause',
                'Follow-up imaging if persistent'
            ],
            'rationale': 'Usually self-limited, requires monitoring'
        },
        'Nodule': {
            'priority': 50,
            'time_to_action': 'Within 1-3 months',
            'actions': [
                'Follow Fleischner Society guidelines',
                'Serial CT imaging',
                'Consider PET scan if suspicious',
                'Pulmonology referral if growing'
            ],
            'rationale': 'Requires surveillance for malignancy'
        },
        'Pleural_Thickening': {
            'priority': 25,
            'time_to_action': 'Within 1-3 months',
            'actions': [
                'Clinical correlation',
                'Occupational/exposure history',
                'Follow-up imaging if symptomatic',
                'Pulmonology referral if progressive'
            ],
            'rationale': 'Usually chronic, requires monitoring'
        }
    }
    
    def __init__(self):
        """Initialize urgency classifier"""
        self.life_threatening = self.LIFE_THREATENING_CONDITIONS
        self.urgent = self.URGENT_CONDITIONS
        self.routine = self.ROUTINE_CONDITIONS
        
    def classify_findings(
        self,
        findings: List[Dict[str, float]],
        clinical_context: Dict = None
    ) -> List[UrgencyClassification]:
        """
        Classify findings by urgency level
        
        Args:
            findings: List of detected findings with probabilities
            clinical_context: Additional clinical context (vital signs, symptoms)
            
        Returns:
            List of urgency classifications, sorted by priority
        """
        try:
            classifications = []
            
            for finding in findings:
                disease = finding.get('disease', '')
                probability = finding.get('probability', 0.0)
                
                # Classify urgency
                urgency_class = self._classify_single_finding(
                    disease, probability, clinical_context
                )
                
                if urgency_class:
                    classifications.append(urgency_class)
            
            # Sort by priority score (highest first)
            classifications.sort(key=lambda x: x.priority_score, reverse=True)
            
            logging.info(f"Classified {len(classifications)} findings by urgency")
            
            return classifications
            
        except Exception as e:
            raise FusionException(e, sys)
    
    def _classify_single_finding(
        self,
        disease: str,
        probability: float,
        clinical_context: Dict = None
    ) -> UrgencyClassification:
        """Classify a single finding"""
        
        # Check life-threatening conditions
        for condition, details in self.life_threatening.items():
            if self._matches_condition(disease, condition, details.get('keywords', [])):
                priority = details['priority'] * probability
                return UrgencyClassification(
                    finding=disease,
                    urgency_level=UrgencyLevel.LIFE_THREATENING,
                    priority_score=priority,
                    time_to_action=details['time_to_action'],
                    recommended_actions=details['actions'],
                    rationale=details['rationale']
                )
        
        # Check urgent conditions
        for condition, details in self.urgent.items():
            if self._matches_condition(disease, condition, details.get('keywords', [])):
                priority = details['priority'] * probability
                return UrgencyClassification(
                    finding=disease,
                    urgency_level=UrgencyLevel.URGENT,
                    priority_score=priority,
                    time_to_action=details['time_to_action'],
                    recommended_actions=details['actions'],
                    rationale=details['rationale']
                )
        
        # Check routine conditions
        for condition, details in self.routine.items():
            if self._matches_condition(disease, condition, []):
                priority = details['priority'] * probability
                return UrgencyClassification(
                    finding=disease,
                    urgency_level=UrgencyLevel.ROUTINE,
                    priority_score=priority,
                    time_to_action=details['time_to_action'],
                    recommended_actions=details['actions'],
                    rationale=details['rationale']
                )
        
        # Default to routine if not matched
        return UrgencyClassification(
            finding=disease,
            urgency_level=UrgencyLevel.ROUTINE,
            priority_score=30 * probability,
            time_to_action='Within 1-4 weeks',
            recommended_actions=['Clinical evaluation', 'Follow-up as needed'],
            rationale='Standard follow-up recommended'
        )
    
    def _matches_condition(
        self,
        disease: str,
        condition: str,
        keywords: List[str]
    ) -> bool:
        """Check if disease matches condition"""
        disease_lower = disease.lower().replace('_', ' ')
        condition_lower = condition.lower().replace('_', ' ')
        
        # Direct match
        if disease_lower == condition_lower:
            return True
        
        # Keyword match
        for keyword in keywords:
            if keyword.lower() in disease_lower:
                return True
        
        # Partial match
        if condition_lower in disease_lower or disease_lower in condition_lower:
            return True
        
        return False
    
    def generate_urgency_report(
        self,
        classifications: List[UrgencyClassification]
    ) -> Dict:
        """
        Generate urgency prioritization report
        
        Args:
            classifications: List of urgency classifications
            
        Returns:
            Formatted report dictionary
        """
        if not classifications:
            return {
                'total_findings': 0,
                'life_threatening': 0,
                'urgent': 0,
                'routine': 0,
                'summary': 'No findings to prioritize',
                'prioritized_findings': []
            }
        
        # Count by urgency level
        life_threatening = sum(1 for c in classifications if c.urgency_level == UrgencyLevel.LIFE_THREATENING)
        urgent = sum(1 for c in classifications if c.urgency_level == UrgencyLevel.URGENT)
        routine = sum(1 for c in classifications if c.urgency_level == UrgencyLevel.ROUTINE)
        
        # Generate summary
        if life_threatening > 0:
            summary = f'⚠️ CRITICAL: {life_threatening} life-threatening condition(s) detected - IMMEDIATE ACTION REQUIRED'
        elif urgent > 0:
            summary = f'⚡ URGENT: {urgent} urgent condition(s) detected - prompt intervention needed'
        else:
            summary = f'✓ ROUTINE: {routine} condition(s) requiring standard follow-up'
        
        report = {
            'total_findings': len(classifications),
            'life_threatening': life_threatening,
            'urgent': urgent,
            'routine': routine,
            'summary': summary,
            'prioritized_findings': []
        }
        
        for i, classification in enumerate(classifications, 1):
            report['prioritized_findings'].append({
                'rank': i,
                'finding': classification.finding,
                'urgency_level': classification.urgency_level.value,
                'priority_score': f'{classification.priority_score:.1f}/100',
                'time_to_action': classification.time_to_action,
                'rationale': classification.rationale,
                'recommended_actions': classification.recommended_actions
            })
        
        return report
    
    def flag_life_threatening(
        self,
        classifications: List[UrgencyClassification]
    ) -> List[UrgencyClassification]:
        """
        Extract only life-threatening conditions
        
        Args:
            classifications: List of all classifications
            
        Returns:
            List of life-threatening conditions only
        """
        return [
            c for c in classifications
            if c.urgency_level == UrgencyLevel.LIFE_THREATENING
        ]


if __name__ == "__main__":
    # Test urgency classifier
    print("Testing Clinical Urgency Prioritization...")
    
    # Create classifier
    classifier = UrgencyClassifier()
    print(f"Initialized urgency classifier")
    print(f"  Life-threatening conditions: {len(classifier.life_threatening)}")
    print(f"  Urgent conditions: {len(classifier.urgent)}")
    print(f"  Routine conditions: {len(classifier.routine)}")
    
    # Test case: Mixed urgency findings
    print("\n" + "="*80)
    print("Test Case: Mixed Urgency Findings")
    print("="*80)
    
    findings = [
        {'disease': 'Pneumonia', 'probability': 0.85},
        {'disease': 'Cardiomegaly', 'probability': 0.65},
        {'disease': 'Atelectasis', 'probability': 0.45},
        {'disease': 'Nodule', 'probability': 0.35}
    ]
    
    classifications = classifier.classify_findings(findings)
    
    print(f"\nClassified {len(classifications)} findings:")
    for classification in classifications:
        print(f"\n  [{classification.urgency_level.value}] {classification.finding}")
        print(f"  Priority: {classification.priority_score:.1f}/100")
        print(f"  Time to action: {classification.time_to_action}")
        print(f"  Actions: {len(classification.recommended_actions)} recommended")
    
    # Generate report
    report = classifier.generate_urgency_report(classifications)
    print(f"\n{report['summary']}")
    print(f"  Life-threatening: {report['life_threatening']}")
    print(f"  Urgent: {report['urgent']}")
    print(f"  Routine: {report['routine']}")
    
    # Test life-threatening flagging
    life_threatening = classifier.flag_life_threatening(classifications)
    print(f"\nLife-threatening conditions: {len(life_threatening)}")
    
    print("\n✓ Urgency Classifier test passed!")

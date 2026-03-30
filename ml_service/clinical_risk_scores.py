"""
Clinical Risk Score Calculators for Cardiovascular Disease
Implements evidence-based risk stratification tools
"""
import sys
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from logger import logger
from exceptions import MLServiceException


@dataclass
class ClinicalRiskScoresConfig:
    """Configuration for clinical risk scores"""
    # Framingham thresholds
    framingham_low_risk: float = 10.0  # <10% 10-year risk
    framingham_moderate_risk: float = 20.0  # 10-20% 10-year risk
    # High risk: >20%
    
    # TIMI thresholds (0-7 points)
    timi_low_risk: int = 2  # 0-2 points
    timi_moderate_risk: int = 4  # 3-4 points
    # High risk: 5-7 points
    
    # GRACE thresholds
    grace_low_risk: float = 108.0  # <108
    grace_moderate_risk: float = 140.0  # 108-140
    # High risk: >140
    
    # CHA2DS2-VASc thresholds
    chadsvasc_low_risk: int = 1  # 0-1 points (male), 0-2 (female)
    chadsvasc_moderate_risk: int = 2  # 2 points (male), 3 (female)
    # High risk: ≥3 (male), ≥4 (female)


class ClinicalRiskScores:
    """
    Clinical risk score calculators for cardiovascular disease
    Implements Framingham, TIMI, GRACE, and CHA2DS2-VASc scores
    """
    
    def __init__(self, config: Optional[ClinicalRiskScoresConfig] = None):
        """
        Initialize clinical risk scores calculator
        
        Args:
            config: Configuration (uses defaults if None)
        """
        self.config = config or ClinicalRiskScoresConfig()
        logger.info("Initialized Clinical Risk Scores Calculator")
    
    def calculate_framingham_10year_cvd_risk(
        self,
        age: int,
        gender: str,  # 'M' or 'F'
        total_cholesterol: float,  # mg/dL
        hdl_cholesterol: float,  # mg/dL
        systolic_bp: float,  # mmHg
        is_smoker: bool = False,
        has_diabetes: bool = False,
        on_bp_medication: bool = False
    ) -> Dict[str, Any]:
        """
        Calculate Framingham 10-year CVD risk score
        
        Based on: D'Agostino et al. (2008) General Cardiovascular Risk Profile
        
        Args:
            age: Age in years (30-74)
            gender: 'M' or 'F'
            total_cholesterol: Total cholesterol in mg/dL
            hdl_cholesterol: HDL cholesterol in mg/dL
            systolic_bp: Systolic blood pressure in mmHg
            is_smoker: Current smoker status
            has_diabetes: Diabetes status
            on_bp_medication: On blood pressure medication
            
        Returns:
            Dictionary with risk score and interpretation
        """
        try:
            logger.info("Calculating Framingham 10-year CVD risk...")
            
            # Validate inputs
            if age < 30 or age > 74:
                logger.warning(f"Age {age} outside Framingham range (30-74)")
            
            gender = gender.upper()
            if gender not in ['M', 'F']:
                raise ValueError(f"Invalid gender: {gender}. Must be 'M' or 'F'")
            
            # Simplified Framingham calculation (point-based system)
            # Note: This is a simplified version. Full calculation uses log-linear models
            
            points = 0
            
            # Age points
            if gender == 'M':
                if age >= 70: points += 10
                elif age >= 60: points += 8
                elif age >= 50: points += 6
                elif age >= 40: points += 4
                else: points += 2
            else:  # Female
                if age >= 70: points += 12
                elif age >= 60: points += 9
                elif age >= 50: points += 6
                elif age >= 40: points += 3
                else: points += 0
            
            # Total cholesterol points
            if total_cholesterol >= 280: points += 3
            elif total_cholesterol >= 240: points += 2
            elif total_cholesterol >= 200: points += 1
            
            # HDL cholesterol points (protective)
            if hdl_cholesterol >= 60: points -= 1
            elif hdl_cholesterol < 40: points += 2
            
            # Blood pressure points
            if systolic_bp >= 160:
                points += 3 if on_bp_medication else 2
            elif systolic_bp >= 140:
                points += 2 if on_bp_medication else 1
            elif systolic_bp >= 120:
                points += 1 if on_bp_medication else 0
            
            # Smoking points
            if is_smoker:
                points += 4 if gender == 'M' else 3
            
            # Diabetes points
            if has_diabetes:
                points += 3 if gender == 'M' else 4
            
            # Convert points to approximate 10-year risk percentage
            # This is a simplified mapping
            if points <= 0:
                risk_percent = 1.0
            elif points <= 5:
                risk_percent = 3.0
            elif points <= 10:
                risk_percent = 8.0
            elif points <= 15:
                risk_percent = 15.0
            elif points <= 20:
                risk_percent = 25.0
            else:
                risk_percent = 35.0
            
            # Risk stratification
            if risk_percent < self.config.framingham_low_risk:
                risk_category = "Low"
                recommendation = "Continue healthy lifestyle, routine follow-up"
            elif risk_percent < self.config.framingham_moderate_risk:
                risk_category = "Moderate"
                recommendation = "Consider statin therapy, lifestyle modification, closer monitoring"
            else:
                risk_category = "High"
                recommendation = "Statin therapy recommended, aggressive risk factor modification, cardiology referral"
            
            result = {
                'score': risk_percent,
                'points': points,
                'risk_category': risk_category,
                'recommendation': recommendation,
                'interpretation': f"{risk_percent:.1f}% 10-year risk of CVD event"
            }
            
            logger.info(f"Framingham risk: {risk_percent:.1f}% ({risk_category})")
            return result
        
        except Exception as e:
            logger.error(f"Framingham calculation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def calculate_timi_score_acs(
        self,
        age: int,
        has_cad_risk_factors: int,  # ≥3 CAD risk factors (0 or 1)
        known_cad: bool,  # Known CAD (stenosis ≥50%)
        aspirin_use_7days: bool,  # Aspirin use in last 7 days
        severe_angina: bool,  # ≥2 angina events in 24h
        st_deviation: bool,  # ST deviation ≥0.5mm
        elevated_cardiac_markers: bool  # Elevated troponin/CK-MB
    ) -> Dict[str, Any]:
        """
        Calculate TIMI score for Acute Coronary Syndrome (ACS)
        
        Based on: Antman et al. (2000) TIMI Risk Score for UA/NSTEMI
        Score range: 0-7 points
        
        Args:
            age: Age in years
            has_cad_risk_factors: ≥3 CAD risk factors (HTN, DM, smoking, FHx, hyperlipidemia)
            known_cad: Known coronary artery disease
            aspirin_use_7days: Aspirin use in last 7 days
            severe_angina: ≥2 angina episodes in 24 hours
            st_deviation: ST segment deviation ≥0.5mm
            elevated_cardiac_markers: Elevated troponin or CK-MB
            
        Returns:
            Dictionary with TIMI score and risk stratification
        """
        try:
            logger.info("Calculating TIMI score for ACS...")
            
            score = 0
            
            # Age ≥65 years (1 point)
            if age >= 65:
                score += 1
            
            # ≥3 CAD risk factors (1 point)
            if has_cad_risk_factors >= 3:
                score += 1
            
            # Known CAD (1 point)
            if known_cad:
                score += 1
            
            # Aspirin use in last 7 days (1 point)
            if aspirin_use_7days:
                score += 1
            
            # Severe angina (1 point)
            if severe_angina:
                score += 1
            
            # ST deviation (1 point)
            if st_deviation:
                score += 1
            
            # Elevated cardiac markers (1 point)
            if elevated_cardiac_markers:
                score += 1
            
            # Risk stratification
            if score <= self.config.timi_low_risk:
                risk_category = "Low"
                mortality_risk = "4.7%"
                recommendation = "Consider early discharge, outpatient management possible"
            elif score <= self.config.timi_moderate_risk:
                risk_category = "Moderate"
                mortality_risk = "13.2%"
                recommendation = "Hospital admission, early invasive strategy within 24-48h"
            else:
                risk_category = "High"
                mortality_risk = "26.2%"
                recommendation = "Urgent invasive strategy within 24h, intensive care monitoring"
            
            result = {
                'score': score,
                'risk_category': risk_category,
                'mortality_risk': mortality_risk,
                'recommendation': recommendation,
                'interpretation': f"TIMI score {score}/7 - {risk_category} risk"
            }
            
            logger.info(f"TIMI score: {score}/7 ({risk_category} risk)")
            return result
        
        except Exception as e:
            logger.error(f"TIMI calculation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def calculate_grace_score(
        self,
        age: int,
        heart_rate: float,  # bpm
        systolic_bp: float,  # mmHg
        creatinine: float,  # mg/dL
        killip_class: int,  # 1-4
        cardiac_arrest: bool,
        st_deviation: bool,
        elevated_cardiac_markers: bool
    ) -> Dict[str, Any]:
        """
        Calculate GRACE score for ACS
        
        Based on: Fox et al. (2006) GRACE Risk Score
        
        Args:
            age: Age in years
            heart_rate: Heart rate in bpm
            systolic_bp: Systolic BP in mmHg
            creatinine: Serum creatinine in mg/dL
            killip_class: Killip class (1-4)
            cardiac_arrest: Cardiac arrest at admission
            st_deviation: ST segment deviation
            elevated_cardiac_markers: Elevated cardiac markers
            
        Returns:
            Dictionary with GRACE score and risk stratification
        """
        try:
            logger.info("Calculating GRACE score...")
            
            # GRACE score calculation (simplified point system)
            points = 0
            
            # Age points
            if age >= 80: points += 100
            elif age >= 70: points += 91
            elif age >= 60: points += 75
            elif age >= 50: points += 58
            else: points += 0
            
            # Heart rate points
            if heart_rate >= 110: points += 46
            elif heart_rate >= 90: points += 38
            elif heart_rate >= 70: points += 23
            else: points += 0
            
            # Systolic BP points (inverse relationship)
            if systolic_bp < 80: points += 63
            elif systolic_bp < 100: points += 58
            elif systolic_bp < 120: points += 47
            elif systolic_bp < 140: points += 37
            elif systolic_bp < 160: points += 26
            else: points += 0
            
            # Creatinine points
            if creatinine >= 4.0: points += 39
            elif creatinine >= 2.0: points += 28
            elif creatinine >= 1.5: points += 15
            else: points += 0
            
            # Killip class points
            if killip_class == 4: points += 59
            elif killip_class == 3: points += 39
            elif killip_class == 2: points += 20
            else: points += 0
            
            # Cardiac arrest (39 points)
            if cardiac_arrest:
                points += 39
            
            # ST deviation (28 points)
            if st_deviation:
                points += 28
            
            # Elevated cardiac markers (14 points)
            if elevated_cardiac_markers:
                points += 14
            
            # Risk stratification
            if points < self.config.grace_low_risk:
                risk_category = "Low"
                mortality_risk = "<1%"
                recommendation = "Conservative management, consider early discharge"
            elif points < self.config.grace_moderate_risk:
                risk_category = "Moderate"
                mortality_risk = "1-3%"
                recommendation = "Hospital admission, invasive strategy within 72h"
            else:
                risk_category = "High"
                mortality_risk = ">3%"
                recommendation = "Urgent invasive strategy, intensive monitoring, consider transfer to tertiary center"
            
            result = {
                'score': points,
                'risk_category': risk_category,
                'mortality_risk': mortality_risk,
                'recommendation': recommendation,
                'interpretation': f"GRACE score {points} - {risk_category} risk"
            }
            
            logger.info(f"GRACE score: {points} ({risk_category} risk)")
            return result
        
        except Exception as e:
            logger.error(f"GRACE calculation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def calculate_chadsvasc_score(
        self,
        age: int,
        gender: str,  # 'M' or 'F'
        has_chf: bool,  # Congestive heart failure
        has_hypertension: bool,
        has_stroke_tia: bool,  # Stroke/TIA/thromboembolism
        has_vascular_disease: bool,  # Vascular disease (MI, PAD, aortic plaque)
        has_diabetes: bool
    ) -> Dict[str, Any]:
        """
        Calculate CHA2DS2-VASc score for stroke risk in atrial fibrillation
        
        Based on: Lip et al. (2010) CHA2DS2-VASc Score
        Score range: 0-9 points
        
        Args:
            age: Age in years
            gender: 'M' or 'F'
            has_chf: Congestive heart failure
            has_hypertension: Hypertension
            has_stroke_tia: Prior stroke/TIA/thromboembolism
            has_vascular_disease: Vascular disease
            has_diabetes: Diabetes mellitus
            
        Returns:
            Dictionary with CHA2DS2-VASc score and anticoagulation recommendation
        """
        try:
            logger.info("Calculating CHA2DS2-VASc score...")
            
            gender = gender.upper()
            if gender not in ['M', 'F']:
                raise ValueError(f"Invalid gender: {gender}")
            
            score = 0
            
            # C - Congestive heart failure (1 point)
            if has_chf:
                score += 1
            
            # H - Hypertension (1 point)
            if has_hypertension:
                score += 1
            
            # A2 - Age ≥75 (2 points)
            if age >= 75:
                score += 2
            # A - Age 65-74 (1 point)
            elif age >= 65:
                score += 1
            
            # D - Diabetes (1 point)
            if has_diabetes:
                score += 1
            
            # S2 - Prior stroke/TIA/thromboembolism (2 points)
            if has_stroke_tia:
                score += 2
            
            # V - Vascular disease (1 point)
            if has_vascular_disease:
                score += 1
            
            # Sc - Sex category (female) (1 point)
            if gender == 'F':
                score += 1
            
            # Risk stratification and anticoagulation recommendation
            if score == 0:
                risk_category = "Low"
                stroke_risk = "0%"
                recommendation = "No anticoagulation recommended (or aspirin)"
            elif score == 1:
                if gender == 'M':
                    risk_category = "Low"
                    stroke_risk = "1.3%"
                    recommendation = "Consider anticoagulation (oral anticoagulant preferred over aspirin)"
                else:
                    risk_category = "Low"
                    stroke_risk = "0%"
                    recommendation = "No anticoagulation recommended (female gender alone)"
            elif score == 2:
                risk_category = "Moderate"
                stroke_risk = "2.2%"
                recommendation = "Oral anticoagulation recommended (DOAC or warfarin)"
            else:
                risk_category = "High"
                stroke_risk = f"{min(score * 2, 15)}%"
                recommendation = "Oral anticoagulation strongly recommended (DOAC preferred)"
            
            result = {
                'score': score,
                'risk_category': risk_category,
                'stroke_risk': stroke_risk,
                'recommendation': recommendation,
                'interpretation': f"CHA2DS2-VASc score {score}/9 - {risk_category} risk"
            }
            
            logger.info(f"CHA2DS2-VASc score: {score}/9 ({risk_category} risk)")
            return result
        
        except Exception as e:
            logger.error(f"CHA2DS2-VASc calculation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def calculate_all_risk_scores(
        self,
        patient_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculate all applicable risk scores based on available data
        
        Args:
            patient_data: Dictionary with patient information
            
        Returns:
            Dictionary with all calculated risk scores
        """
        logger.info("=" * 80)
        logger.info("CALCULATING CLINICAL RISK SCORES")
        logger.info("=" * 80)
        
        results = {}
        
        # Framingham (if sufficient data)
        try:
            if all(k in patient_data for k in ['age', 'gender', 'total_cholesterol', 'hdl_cholesterol', 'systolic_bp']):
                results['framingham'] = self.calculate_framingham_10year_cvd_risk(
                    age=patient_data['age'],
                    gender=patient_data['gender'],
                    total_cholesterol=patient_data['total_cholesterol'],
                    hdl_cholesterol=patient_data['hdl_cholesterol'],
                    systolic_bp=patient_data['systolic_bp'],
                    is_smoker=patient_data.get('is_smoker', False),
                    has_diabetes=patient_data.get('has_diabetes', False),
                    on_bp_medication=patient_data.get('on_bp_medication', False)
                )
        except Exception as e:
            logger.warning(f"Could not calculate Framingham score: {str(e)}")
        
        # TIMI (if ACS suspected)
        try:
            if 'timi_data' in patient_data:
                timi_data = patient_data['timi_data']
                results['timi'] = self.calculate_timi_score_acs(**timi_data)
        except Exception as e:
            logger.warning(f"Could not calculate TIMI score: {str(e)}")
        
        # GRACE (if ACS suspected)
        try:
            if 'grace_data' in patient_data:
                grace_data = patient_data['grace_data']
                results['grace'] = self.calculate_grace_score(**grace_data)
        except Exception as e:
            logger.warning(f"Could not calculate GRACE score: {str(e)}")
        
        # CHA2DS2-VASc (if AFib present)
        try:
            if patient_data.get('has_atrial_fibrillation', False):
                results['chadsvasc'] = self.calculate_chadsvasc_score(
                    age=patient_data['age'],
                    gender=patient_data['gender'],
                    has_chf=patient_data.get('has_chf', False),
                    has_hypertension=patient_data.get('has_hypertension', False),
                    has_stroke_tia=patient_data.get('has_stroke_tia', False),
                    has_vascular_disease=patient_data.get('has_vascular_disease', False),
                    has_diabetes=patient_data.get('has_diabetes', False)
                )
        except Exception as e:
            logger.warning(f"Could not calculate CHA2DS2-VASc score: {str(e)}")
        
        logger.info("=" * 80)
        logger.info(f"CALCULATED {len(results)} RISK SCORES")
        logger.info("=" * 80)
        
        return results


def main():
    """Test clinical risk scores"""
    print("\n" + "=" * 80)
    print("CLINICAL RISK SCORES - TEST")
    print("=" * 80)
    
    calculator = ClinicalRiskScores()
    
    # Test patient data
    patient = {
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
    
    # Calculate all scores
    results = calculator.calculate_all_risk_scores(patient)
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    for score_name, score_data in results.items():
        print(f"\n{score_name.upper()}:")
        print(f"  Score: {score_data['score']}")
        print(f"  Risk Category: {score_data['risk_category']}")
        print(f"  Interpretation: {score_data['interpretation']}")
        print(f"  Recommendation: {score_data['recommendation']}")
    
    print("\n" + "=" * 80)
    print("✅ Test completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()

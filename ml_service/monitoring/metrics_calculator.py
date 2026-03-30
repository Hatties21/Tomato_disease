"""
Performance Metrics Calculator

Calculates daily performance metrics by comparing AI predictions
with clinician final diagnoses.

Requirements: 8.2, 8.4, 8.6
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from exceptions import MLServiceException

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculate performance metrics from prediction logs
    
    Compares AI predictions with clinician final diagnoses to compute:
    - Accuracy
    - Sensitivity (Recall)
    - Specificity
    - Precision (PPV)
    - F1 Score
    - AUC-ROC
    - False Positive Rate
    - False Negative Rate
    """
    
    def __init__(self):
        """Initialize metrics calculator"""
        self.logger = logging.getLogger(__name__)
    
    def calculate_daily_metrics(
        self, 
        predictions: List[Dict],
        date: Optional[datetime] = None
    ) -> Dict:
        """
        Calculate performance metrics for a specific day
        
        Args:
            predictions: List of prediction records with AI and clinician diagnoses
            date: Date to calculate metrics for (default: today)
            
        Returns:
            Dict with metrics:
            {
                'date': '2026-01-27',
                'total_predictions': 150,
                'reviewed_predictions': 120,
                'overall_metrics': {...},
                'per_disease_metrics': {...},
                'false_positives': [...],
                'false_negatives': [...]
            }
        """
        try:
            if date is None:
                date = datetime.now()
            
            date_str = date.strftime('%Y-%m-%d')
            self.logger.info(f"Calculating metrics for {date_str}")
            
            # Filter predictions for the specified date
            daily_predictions = self._filter_by_date(predictions, date)
            
            # Filter only reviewed predictions (have finalDiagnosis)
            reviewed = [p for p in daily_predictions if self._has_final_diagnosis(p)]
            
            if not reviewed:
                self.logger.warning(f"No reviewed predictions found for {date_str}")
                return {
                    'date': date_str,
                    'total_predictions': len(daily_predictions),
                    'reviewed_predictions': 0,
                    'error': 'No reviewed predictions available'
                }
            
            # Calculate overall metrics
            overall_metrics = self._calculate_overall_metrics(reviewed)
            
            # Calculate per-disease metrics
            per_disease_metrics = self._calculate_per_disease_metrics(reviewed)
            
            # Identify false positives and false negatives
            false_positives = self._identify_false_positives(reviewed)
            false_negatives = self._identify_false_negatives(reviewed)
            
            metrics = {
                'date': date_str,
                'total_predictions': len(daily_predictions),
                'reviewed_predictions': len(reviewed),
                'overall_metrics': overall_metrics,
                'per_disease_metrics': per_disease_metrics,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(
                f"Metrics calculated: {len(reviewed)} reviewed predictions, "
                f"Accuracy: {overall_metrics.get('accuracy', 0):.2%}"
            )
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculating daily metrics: {str(e)}")
            raise MLServiceException(f"Metrics calculation failed: {str(e)}")
    
    def _filter_by_date(self, predictions: List[Dict], date: datetime) -> List[Dict]:
        """Filter predictions by date"""
        start_of_day = date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)
        
        filtered = []
        for pred in predictions:
            pred_time = pred.get('timestamp')
            if isinstance(pred_time, str):
                pred_time = datetime.fromisoformat(pred_time.replace('Z', '+00:00'))
            
            if start_of_day <= pred_time < end_of_day:
                filtered.append(pred)
        
        return filtered
    
    def _has_final_diagnosis(self, prediction: Dict) -> bool:
        """Check if prediction has been reviewed by clinician"""
        return (
            prediction.get('finalDiagnosis') is not None and
            prediction.get('reviewedBy') is not None
        )
    
    def _calculate_overall_metrics(self, predictions: List[Dict]) -> Dict:
        """
        Calculate overall performance metrics across all diseases
        
        Uses binary classification: AI prediction vs final diagnosis match
        """
        try:
            # Extract AI predictions and final diagnoses
            ai_correct = []
            
            for pred in predictions:
                ai_results = pred.get('results', {})
                final_diagnosis = pred.get('finalDiagnosis', {})
                
                # Check if AI prediction matches final diagnosis
                # Consider it correct if primary diagnosis matches
                ai_primary = self._get_primary_diagnosis(ai_results)
                final_primary = self._get_primary_diagnosis(final_diagnosis)
                
                ai_correct.append(ai_primary == final_primary)
            
            # Calculate metrics
            accuracy = sum(ai_correct) / len(ai_correct) if ai_correct else 0
            
            # For binary metrics, we need y_true and y_pred
            # 1 = correct, 0 = incorrect
            y_true = [1] * len(ai_correct)  # All should be correct
            y_pred = [1 if correct else 0 for correct in ai_correct]
            
            # Calculate confusion matrix
            tn, fp, fn, tp = 0, 0, 0, 0
            for correct in ai_correct:
                if correct:
                    tp += 1
                else:
                    fn += 1
            
            # Calculate metrics
            total = len(ai_correct)
            sensitivity = tp / total if total > 0 else 0
            specificity = 1.0  # Not applicable for this binary case
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
            
            return {
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'precision': precision,
                'f1_score': f1,
                'true_positives': tp,
                'false_positives': fp,
                'false_negatives': fn,
                'true_negatives': tn,
                'total_cases': total
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating overall metrics: {str(e)}")
            return {
                'error': str(e),
                'accuracy': 0,
                'sensitivity': 0,
                'specificity': 0
            }
    
    def _calculate_per_disease_metrics(self, predictions: List[Dict]) -> Dict:
        """
        Calculate metrics for each disease category
        
        Returns metrics per disease:
        {
            'diabetes': {'accuracy': 0.92, 'sensitivity': 0.88, ...},
            'heart': {'accuracy': 0.95, 'sensitivity': 0.91, ...},
            ...
        }
        """
        disease_metrics = {}
        
        # Group predictions by disease
        disease_predictions = {}
        
        for pred in predictions:
            ai_results = pred.get('results', {})
            final_diagnosis = pred.get('finalDiagnosis', {})
            
            # Get all diseases mentioned in either AI or final diagnosis
            diseases = set()
            if isinstance(ai_results, dict):
                diseases.update(ai_results.keys())
            if isinstance(final_diagnosis, dict):
                diseases.update(final_diagnosis.keys())
            
            for disease in diseases:
                if disease not in disease_predictions:
                    disease_predictions[disease] = []
                
                ai_value = ai_results.get(disease, 0) if isinstance(ai_results, dict) else 0
                final_value = final_diagnosis.get(disease, 0) if isinstance(final_diagnosis, dict) else 0
                
                disease_predictions[disease].append({
                    'ai': ai_value,
                    'final': final_value
                })
        
        # Calculate metrics for each disease
        for disease, preds in disease_predictions.items():
            if len(preds) < 5:  # Skip diseases with too few samples
                continue
            
            try:
                # Convert to binary classification (threshold at 0.5)
                y_true = [1 if p['final'] > 0.5 else 0 for p in preds]
                y_pred = [1 if p['ai'] > 0.5 else 0 for p in preds]
                
                # Calculate confusion matrix
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
                
                # Calculate metrics
                accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
                
                disease_metrics[disease] = {
                    'accuracy': accuracy,
                    'sensitivity': sensitivity,
                    'specificity': specificity,
                    'precision': precision,
                    'f1_score': f1,
                    'true_positives': int(tp),
                    'false_positives': int(fp),
                    'false_negatives': int(fn),
                    'true_negatives': int(tn),
                    'sample_size': len(preds)
                }
                
            except Exception as e:
                self.logger.error(f"Error calculating metrics for {disease}: {str(e)}")
                continue
        
        return disease_metrics
    
    def _identify_false_positives(self, predictions: List[Dict]) -> List[Dict]:
        """
        Identify cases where AI predicted disease but clinician did not confirm
        
        Returns list of false positive cases with details
        """
        false_positives = []
        
        for pred in predictions:
            ai_results = pred.get('results', {})
            final_diagnosis = pred.get('finalDiagnosis', {})
            
            # Find diseases AI predicted but clinician rejected
            if isinstance(ai_results, dict) and isinstance(final_diagnosis, dict):
                for disease, ai_prob in ai_results.items():
                    if ai_prob > 0.5:  # AI predicted positive
                        final_prob = final_diagnosis.get(disease, 0)
                        if final_prob < 0.5:  # Clinician rejected
                            false_positives.append({
                                'prediction_id': str(pred.get('_id', '')),
                                'disease': disease,
                                'ai_probability': ai_prob,
                                'final_probability': final_prob,
                                'timestamp': pred.get('timestamp'),
                                'patient_id': str(pred.get('patient', ''))
                            })
        
        return false_positives
    
    def _identify_false_negatives(self, predictions: List[Dict]) -> List[Dict]:
        """
        Identify cases where AI missed disease that clinician diagnosed
        
        Returns list of false negative cases with details
        """
        false_negatives = []
        
        for pred in predictions:
            ai_results = pred.get('results', {})
            final_diagnosis = pred.get('finalDiagnosis', {})
            
            # Find diseases clinician diagnosed but AI missed
            if isinstance(ai_results, dict) and isinstance(final_diagnosis, dict):
                for disease, final_prob in final_diagnosis.items():
                    if final_prob > 0.5:  # Clinician diagnosed
                        ai_prob = ai_results.get(disease, 0)
                        if ai_prob < 0.5:  # AI missed
                            false_negatives.append({
                                'prediction_id': str(pred.get('_id', '')),
                                'disease': disease,
                                'ai_probability': ai_prob,
                                'final_probability': final_prob,
                                'timestamp': pred.get('timestamp'),
                                'patient_id': str(pred.get('patient', ''))
                            })
        
        return false_negatives
    
    def _get_primary_diagnosis(self, diagnosis: Dict) -> Optional[str]:
        """
        Extract primary diagnosis from results
        
        Returns the disease with highest probability
        """
        if not isinstance(diagnosis, dict):
            return None
        
        if not diagnosis:
            return None
        
        # Find disease with highest probability
        primary = max(diagnosis.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0)
        return primary[0] if primary[1] > 0.5 else None
    
    def calculate_trend_metrics(
        self, 
        predictions: List[Dict],
        days: int = 7
    ) -> Dict:
        """
        Calculate performance trends over multiple days
        
        Args:
            predictions: All prediction records
            days: Number of days to analyze (default: 7)
            
        Returns:
            Dict with daily metrics and trends
        """
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            daily_metrics = []
            
            for i in range(days):
                date = start_date + timedelta(days=i)
                metrics = self.calculate_daily_metrics(predictions, date)
                daily_metrics.append(metrics)
            
            # Calculate trends
            accuracies = [
                m['overall_metrics'].get('accuracy', 0) 
                for m in daily_metrics 
                if 'overall_metrics' in m
            ]
            
            trend = {
                'period': f'{days} days',
                'start_date': start_date.strftime('%Y-%m-%d'),
                'end_date': end_date.strftime('%Y-%m-%d'),
                'daily_metrics': daily_metrics,
                'average_accuracy': np.mean(accuracies) if accuracies else 0,
                'min_accuracy': min(accuracies) if accuracies else 0,
                'max_accuracy': max(accuracies) if accuracies else 0,
                'accuracy_trend': 'improving' if len(accuracies) >= 2 and accuracies[-1] > accuracies[0] else 'declining'
            }
            
            return trend
            
        except Exception as e:
            self.logger.error(f"Error calculating trend metrics: {str(e)}")
            raise MLServiceException(f"Trend calculation failed: {str(e)}")

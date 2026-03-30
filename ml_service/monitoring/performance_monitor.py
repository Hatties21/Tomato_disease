"""
Performance Monitor and Alerting System

Monitors model performance and sends alerts when degradation is detected.

Requirements: 8.3, 8.7
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
from scipy import stats

from exceptions import MLServiceException
from .metrics_calculator import MetricsCalculator

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """
    Monitor model performance and detect degradation
    
    Features:
    - Performance threshold monitoring
    - Data distribution shift detection
    - Automated alerting
    - Performance degradation detection
    """
    
    # Performance thresholds
    ACCURACY_THRESHOLD = 0.85
    SENSITIVITY_THRESHOLD = 0.85
    SPECIFICITY_THRESHOLD = 0.90
    
    # Alert severity levels
    SEVERITY_INFO = 'info'
    SEVERITY_WARNING = 'warning'
    SEVERITY_CRITICAL = 'critical'
    
    def __init__(self, metrics_calculator: Optional[MetricsCalculator] = None):
        """
        Initialize performance monitor
        
        Args:
            metrics_calculator: MetricsCalculator instance (creates new if None)
        """
        self.logger = logging.getLogger(__name__)
        self.metrics_calculator = metrics_calculator or MetricsCalculator()
        self.alerts = []
    
    def check_performance(
        self, 
        predictions: List[Dict],
        date: Optional[datetime] = None
    ) -> Dict:
        """
        Check performance metrics and generate alerts if needed
        
        Args:
            predictions: List of prediction records
            date: Date to check (default: today)
            
        Returns:
            Dict with performance status and alerts:
            {
                'status': 'healthy' | 'warning' | 'critical',
                'metrics': {...},
                'alerts': [...],
                'recommendations': [...]
            }
        """
        try:
            if date is None:
                date = datetime.now()
            
            self.logger.info(f"Checking performance for {date.strftime('%Y-%m-%d')}")
            
            # Calculate metrics
            metrics = self.metrics_calculator.calculate_daily_metrics(predictions, date)
            
            if 'error' in metrics:
                return {
                    'status': 'unknown',
                    'error': metrics['error'],
                    'date': date.strftime('%Y-%m-%d')
                }
            
            # Check thresholds and generate alerts
            alerts = []
            overall_metrics = metrics.get('overall_metrics', {})
            
            # Check accuracy
            accuracy = overall_metrics.get('accuracy', 0)
            if accuracy < self.ACCURACY_THRESHOLD:
                alerts.append(self._create_alert(
                    severity=self.SEVERITY_CRITICAL,
                    metric='accuracy',
                    value=accuracy,
                    threshold=self.ACCURACY_THRESHOLD,
                    message=f"Accuracy dropped below threshold: {accuracy:.2%} < {self.ACCURACY_THRESHOLD:.2%}"
                ))
            
            # Check sensitivity
            sensitivity = overall_metrics.get('sensitivity', 0)
            if sensitivity < self.SENSITIVITY_THRESHOLD:
                alerts.append(self._create_alert(
                    severity=self.SEVERITY_CRITICAL,
                    metric='sensitivity',
                    value=sensitivity,
                    threshold=self.SENSITIVITY_THRESHOLD,
                    message=f"Sensitivity dropped below threshold: {sensitivity:.2%} < {self.SENSITIVITY_THRESHOLD:.2%}"
                ))
            
            # Check specificity
            specificity = overall_metrics.get('specificity', 0)
            if specificity < self.SPECIFICITY_THRESHOLD:
                alerts.append(self._create_alert(
                    severity=self.SEVERITY_WARNING,
                    metric='specificity',
                    value=specificity,
                    threshold=self.SPECIFICITY_THRESHOLD,
                    message=f"Specificity dropped below threshold: {specificity:.2%} < {self.SPECIFICITY_THRESHOLD:.2%}"
                ))
            
            # Check per-disease metrics
            per_disease = metrics.get('per_disease_metrics', {})
            for disease, disease_metrics in per_disease.items():
                disease_accuracy = disease_metrics.get('accuracy', 0)
                if disease_accuracy < self.ACCURACY_THRESHOLD:
                    alerts.append(self._create_alert(
                        severity=self.SEVERITY_WARNING,
                        metric=f'{disease}_accuracy',
                        value=disease_accuracy,
                        threshold=self.ACCURACY_THRESHOLD,
                        message=f"{disease} accuracy below threshold: {disease_accuracy:.2%}"
                    ))
            
            # Check false negatives (critical for patient safety)
            false_negatives = metrics.get('false_negatives', [])
            if len(false_negatives) > 0:
                alerts.append(self._create_alert(
                    severity=self.SEVERITY_CRITICAL,
                    metric='false_negatives',
                    value=len(false_negatives),
                    threshold=0,
                    message=f"Detected {len(false_negatives)} false negative cases (missed diagnoses)"
                ))
            
            # Determine overall status
            status = self._determine_status(alerts)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(alerts, metrics)
            
            # Store alerts
            self.alerts.extend(alerts)
            
            result = {
                'status': status,
                'date': date.strftime('%Y-%m-%d'),
                'metrics': metrics,
                'alerts': alerts,
                'recommendations': recommendations,
                'timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(
                f"Performance check complete: Status={status}, "
                f"Alerts={len(alerts)}, Accuracy={accuracy:.2%}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error checking performance: {str(e)}")
            raise MLServiceException(f"Performance check failed: {str(e)}")
    
    def detect_distribution_shift(
        self,
        recent_predictions: List[Dict],
        baseline_predictions: List[Dict],
        significance_level: float = 0.05
    ) -> Dict:
        """
        Detect data distribution shift using statistical tests
        
        Uses Kolmogorov-Smirnov test to compare recent data distribution
        with baseline distribution.
        
        Args:
            recent_predictions: Recent prediction records (e.g., last 7 days)
            baseline_predictions: Baseline prediction records (e.g., training period)
            significance_level: P-value threshold for detecting shift (default: 0.05)
            
        Returns:
            Dict with shift detection results:
            {
                'shift_detected': bool,
                'p_value': float,
                'affected_features': [...],
                'severity': 'none' | 'mild' | 'moderate' | 'severe'
            }
        """
        try:
            self.logger.info("Detecting data distribution shift...")
            
            # Extract feature distributions
            recent_features = self._extract_feature_distributions(recent_predictions)
            baseline_features = self._extract_feature_distributions(baseline_predictions)
            
            if not recent_features or not baseline_features:
                return {
                    'shift_detected': False,
                    'error': 'Insufficient data for distribution comparison'
                }
            
            # Perform KS test for each feature
            shift_results = {}
            affected_features = []
            
            for feature in recent_features.keys():
                if feature not in baseline_features:
                    continue
                
                recent_values = recent_features[feature]
                baseline_values = baseline_features[feature]
                
                # Kolmogorov-Smirnov test
                statistic, p_value = stats.ks_2samp(recent_values, baseline_values)
                
                shift_results[feature] = {
                    'statistic': statistic,
                    'p_value': p_value,
                    'shift_detected': p_value < significance_level
                }
                
                if p_value < significance_level:
                    affected_features.append(feature)
            
            # Determine severity
            shift_percentage = len(affected_features) / len(shift_results) if shift_results else 0
            
            if shift_percentage == 0:
                severity = 'none'
            elif shift_percentage < 0.2:
                severity = 'mild'
            elif shift_percentage < 0.5:
                severity = 'moderate'
            else:
                severity = 'severe'
            
            result = {
                'shift_detected': len(affected_features) > 0,
                'affected_features': affected_features,
                'total_features_tested': len(shift_results),
                'shift_percentage': shift_percentage,
                'severity': severity,
                'feature_details': shift_results,
                'timestamp': datetime.now().isoformat()
            }
            
            if result['shift_detected']:
                self.logger.warning(
                    f"Distribution shift detected: {len(affected_features)} features affected "
                    f"({shift_percentage:.1%}), Severity: {severity}"
                )
            else:
                self.logger.info("No significant distribution shift detected")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error detecting distribution shift: {str(e)}")
            raise MLServiceException(f"Distribution shift detection failed: {str(e)}")
    
    def monitor_trend(
        self,
        predictions: List[Dict],
        days: int = 7,
        min_decline_threshold: float = 0.05
    ) -> Dict:
        """
        Monitor performance trends over time
        
        Args:
            predictions: All prediction records
            days: Number of days to analyze
            min_decline_threshold: Minimum decline to trigger alert (default: 5%)
            
        Returns:
            Dict with trend analysis and alerts
        """
        try:
            self.logger.info(f"Monitoring performance trend over {days} days")
            
            # Calculate trend metrics
            trend = self.metrics_calculator.calculate_trend_metrics(predictions, days)
            
            # Analyze trend
            daily_metrics = trend.get('daily_metrics', [])
            if len(daily_metrics) < 2:
                return {
                    'status': 'insufficient_data',
                    'message': 'Need at least 2 days of data for trend analysis'
                }
            
            # Extract accuracy values
            accuracies = []
            for m in daily_metrics:
                if 'overall_metrics' in m:
                    accuracies.append(m['overall_metrics'].get('accuracy', 0))
            
            if len(accuracies) < 2:
                return {
                    'status': 'insufficient_data',
                    'message': 'Need at least 2 days with reviewed predictions'
                }
            
            # Calculate trend direction and magnitude
            first_accuracy = accuracies[0]
            last_accuracy = accuracies[-1]
            change = last_accuracy - first_accuracy
            change_percentage = (change / first_accuracy) if first_accuracy > 0 else 0
            
            # Detect declining trend
            alerts = []
            if change_percentage < -min_decline_threshold:
                alerts.append(self._create_alert(
                    severity=self.SEVERITY_CRITICAL,
                    metric='accuracy_trend',
                    value=change_percentage,
                    threshold=-min_decline_threshold,
                    message=f"Performance declining: {change_percentage:.1%} drop over {days} days"
                ))
            
            result = {
                'period': f'{days} days',
                'trend_direction': 'improving' if change > 0 else 'declining',
                'change': change,
                'change_percentage': change_percentage,
                'first_accuracy': first_accuracy,
                'last_accuracy': last_accuracy,
                'average_accuracy': np.mean(accuracies),
                'alerts': alerts,
                'daily_accuracies': accuracies,
                'timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(
                f"Trend analysis: {result['trend_direction']}, "
                f"Change: {change_percentage:.1%}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error monitoring trend: {str(e)}")
            raise MLServiceException(f"Trend monitoring failed: {str(e)}")
    
    def _create_alert(
        self,
        severity: str,
        metric: str,
        value: float,
        threshold: float,
        message: str
    ) -> Dict:
        """Create an alert record"""
        return {
            'severity': severity,
            'metric': metric,
            'value': value,
            'threshold': threshold,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }
    
    def _determine_status(self, alerts: List[Dict]) -> str:
        """
        Determine overall system status based on alerts
        
        Returns: 'healthy', 'warning', or 'critical'
        """
        if not alerts:
            return 'healthy'
        
        severities = [alert['severity'] for alert in alerts]
        
        if self.SEVERITY_CRITICAL in severities:
            return 'critical'
        elif self.SEVERITY_WARNING in severities:
            return 'warning'
        else:
            return 'healthy'
    
    def _generate_recommendations(self, alerts: List[Dict], metrics: Dict) -> List[str]:
        """Generate actionable recommendations based on alerts"""
        recommendations = []
        
        for alert in alerts:
            metric = alert['metric']
            
            if 'accuracy' in metric:
                recommendations.append(
                    "Consider retraining models with recent data to improve accuracy"
                )
                recommendations.append(
                    "Review false positive and false negative cases for patterns"
                )
            
            if 'sensitivity' in metric:
                recommendations.append(
                    "Sensitivity drop detected - review false negative cases immediately"
                )
                recommendations.append(
                    "Consider adjusting classification threshold to improve sensitivity"
                )
            
            if 'false_negatives' in metric:
                recommendations.append(
                    "CRITICAL: False negatives detected - review missed diagnoses"
                )
                recommendations.append(
                    "Implement additional safety checks for high-risk conditions"
                )
        
        # Remove duplicates
        recommendations = list(set(recommendations))
        
        return recommendations
    
    def _extract_feature_distributions(self, predictions: List[Dict]) -> Dict[str, List[float]]:
        """
        Extract feature distributions from predictions
        
        Returns dict of feature_name -> list of values
        """
        features = {}
        
        for pred in predictions:
            input_data = pred.get('inputData', {})
            
            if not isinstance(input_data, dict):
                continue
            
            for feature, value in input_data.items():
                # Only include numeric features
                if isinstance(value, (int, float)):
                    if feature not in features:
                        features[feature] = []
                    features[feature].append(float(value))
        
        return features
    
    def get_alert_summary(self, days: int = 7) -> Dict:
        """
        Get summary of recent alerts
        
        Args:
            days: Number of days to look back
            
        Returns:
            Dict with alert summary
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        
        recent_alerts = [
            alert for alert in self.alerts
            if datetime.fromisoformat(alert['timestamp']) >= cutoff_date
        ]
        
        # Count by severity
        severity_counts = {
            self.SEVERITY_INFO: 0,
            self.SEVERITY_WARNING: 0,
            self.SEVERITY_CRITICAL: 0
        }
        
        for alert in recent_alerts:
            severity = alert.get('severity', self.SEVERITY_INFO)
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        return {
            'period': f'{days} days',
            'total_alerts': len(recent_alerts),
            'by_severity': severity_counts,
            'recent_alerts': recent_alerts[-10:],  # Last 10 alerts
            'timestamp': datetime.now().isoformat()
        }

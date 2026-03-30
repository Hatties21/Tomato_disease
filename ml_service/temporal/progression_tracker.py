"""
Disease Progression Tracking

This module tracks disease progression over time by analyzing serial measurements
and predictions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
from ml_service.logger import logging
from ml_service.exceptions import TemporalAnalysisException
import sys


@dataclass
class ProgressionDataPoint:
    """Single data point in disease progression timeline"""
    date: datetime
    value: float
    confidence: float
    
    def to_dict(self) -> Dict:
        return {
            'date': self.date.isoformat(),
            'value': self.value,
            'confidence': self.confidence
        }


@dataclass
class ProgressionTrend:
    """Trend analysis for disease progression"""
    disease: str
    trend_direction: str  # 'improving', 'stable', 'worsening'
    progression_rate: float  # Change per month
    data_points: List[ProgressionDataPoint]
    prediction: Optional[float]  # Predicted value at next timepoint
    confidence: float  # Confidence in trend analysis
    alert_level: str  # 'none', 'monitor', 'urgent'
    
    def to_dict(self) -> Dict:
        return {
            'disease': self.disease,
            'trend_direction': self.trend_direction,
            'progression_rate': self.progression_rate,
            'data_points': [dp.to_dict() for dp in self.data_points],
            'prediction': self.prediction,
            'confidence': self.confidence,
            'alert_level': self.alert_level
        }


@dataclass
class MeasurementTrend:
    """Trend analysis for clinical measurements"""
    measurement_name: str
    unit: str
    trend_direction: str
    rate_of_change: float
    data_points: List[ProgressionDataPoint]
    normal_range: Tuple[float, float]
    current_status: str  # 'normal', 'borderline', 'abnormal'
    alert_level: str
    
    def to_dict(self) -> Dict:
        return {
            'measurement_name': self.measurement_name,
            'unit': self.unit,
            'trend_direction': self.trend_direction,
            'rate_of_change': self.rate_of_change,
            'data_points': [dp.to_dict() for dp in self.data_points],
            'normal_range': self.normal_range,
            'current_status': self.current_status,
            'alert_level': self.alert_level
        }


class DiseaseProgressionTracker:
    """
    Track disease progression over time
    
    This class implements:
    1. CTR tracking for Cardiomegaly
    2. Pleural effusion volume tracking
    3. Disease probability trend analysis
    4. Progression rate calculation
    5. Future trajectory prediction
    """
    
    def __init__(self):
        """Initialize the progression tracker"""
        self.logger = logging
        
        # Thresholds for trend classification
        self.STABLE_RATE_THRESHOLD = 0.05  # 5% change per month
        self.RAPID_PROGRESSION_THRESHOLD = 0.15  # 15% change per month
        
        # Normal ranges for measurements
        self.NORMAL_RANGES = {
            'CTR': (0.0, 0.5),  # Cardiothoracic Ratio
            'effusion_volume_ml': (0.0, 100.0),  # Pleural effusion in mL
        }
    
    def track_disease_progression(
        self,
        disease: str,
        historical_predictions: List[Dict]
    ) -> ProgressionTrend:
        """
        Track progression of a specific disease over time
        
        Args:
            disease: Disease name
            historical_predictions: List of predictions with dates and probabilities
                Format: [{'date': datetime, 'probability': float, 'confidence': float}, ...]
                
        Returns:
            ProgressionTrend with analysis
        """
        try:
            if len(historical_predictions) < 2:
                raise ValueError("Need at least 2 data points for progression tracking")
            
            # Sort by date
            sorted_predictions = sorted(
                historical_predictions,
                key=lambda x: x['date']
            )
            
            # Create data points
            data_points = [
                ProgressionDataPoint(
                    date=pred['date'],
                    value=pred['probability'],
                    confidence=pred.get('confidence', 0.8)
                )
                for pred in sorted_predictions
            ]
            
            # Calculate progression rate
            progression_rate = self._calculate_progression_rate(data_points)
            
            # Determine trend direction
            trend_direction = self._classify_trend(progression_rate)
            
            # Predict future value
            prediction = self._predict_future_value(data_points, progression_rate)
            
            # Calculate confidence in trend
            confidence = self._calculate_trend_confidence(data_points)
            
            # Determine alert level
            alert_level = self._determine_alert_level(
                progression_rate,
                data_points[-1].value,
                trend_direction
            )
            
            trend = ProgressionTrend(
                disease=disease,
                trend_direction=trend_direction,
                progression_rate=progression_rate,
                data_points=data_points,
                prediction=prediction,
                confidence=confidence,
                alert_level=alert_level
            )
            
            self.logger.info(
                f"Progression tracking for {disease}: {trend_direction} "
                f"(rate: {progression_rate:.3f}/month, alert: {alert_level})"
            )
            
            return trend
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def track_ctr_changes(
        self,
        historical_measurements: List[Dict]
    ) -> MeasurementTrend:
        """
        Track Cardiothoracic Ratio (CTR) changes over time
        
        Args:
            historical_measurements: List of CTR measurements with dates
                Format: [{'date': datetime, 'ctr': float, 'confidence': float}, ...]
                
        Returns:
            MeasurementTrend for CTR
        """
        try:
            if len(historical_measurements) < 2:
                raise ValueError("Need at least 2 measurements for CTR tracking")
            
            # Sort by date
            sorted_measurements = sorted(
                historical_measurements,
                key=lambda x: x['date']
            )
            
            # Create data points
            data_points = [
                ProgressionDataPoint(
                    date=meas['date'],
                    value=meas['ctr'],
                    confidence=meas.get('confidence', 0.9)
                )
                for meas in sorted_measurements
            ]
            
            # Calculate rate of change
            rate_of_change = self._calculate_progression_rate(data_points)
            
            # Determine trend
            trend_direction = self._classify_trend(rate_of_change)
            
            # Assess current status
            current_ctr = data_points[-1].value
            current_status = self._assess_ctr_status(current_ctr)
            
            # Determine alert level
            alert_level = self._determine_ctr_alert_level(
                current_ctr,
                rate_of_change,
                trend_direction
            )
            
            trend = MeasurementTrend(
                measurement_name='Cardiothoracic Ratio',
                unit='ratio',
                trend_direction=trend_direction,
                rate_of_change=rate_of_change,
                data_points=data_points,
                normal_range=self.NORMAL_RANGES['CTR'],
                current_status=current_status,
                alert_level=alert_level
            )
            
            self.logger.info(
                f"CTR tracking: {current_status} ({current_ctr:.3f}), "
                f"trend: {trend_direction}, alert: {alert_level}"
            )
            
            return trend
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def track_effusion_volume(
        self,
        historical_measurements: List[Dict]
    ) -> MeasurementTrend:
        """
        Track pleural effusion volume changes over time
        
        Args:
            historical_measurements: List of effusion measurements
                Format: [{'date': datetime, 'volume_ml': float, 'confidence': float}, ...]
                
        Returns:
            MeasurementTrend for effusion volume
        """
        try:
            if len(historical_measurements) < 2:
                raise ValueError("Need at least 2 measurements for effusion tracking")
            
            # Sort by date
            sorted_measurements = sorted(
                historical_measurements,
                key=lambda x: x['date']
            )
            
            # Create data points
            data_points = [
                ProgressionDataPoint(
                    date=meas['date'],
                    value=meas['volume_ml'],
                    confidence=meas.get('confidence', 0.8)
                )
                for meas in sorted_measurements
            ]
            
            # Calculate rate of change (mL per month)
            rate_of_change = self._calculate_progression_rate(data_points)
            
            # Determine trend
            trend_direction = self._classify_trend(rate_of_change)
            
            # Assess current status
            current_volume = data_points[-1].value
            current_status = self._assess_effusion_status(current_volume)
            
            # Determine alert level
            alert_level = self._determine_effusion_alert_level(
                current_volume,
                rate_of_change,
                trend_direction
            )
            
            trend = MeasurementTrend(
                measurement_name='Pleural Effusion Volume',
                unit='mL',
                trend_direction=trend_direction,
                rate_of_change=rate_of_change,
                data_points=data_points,
                normal_range=self.NORMAL_RANGES['effusion_volume_ml'],
                current_status=current_status,
                alert_level=alert_level
            )
            
            self.logger.info(
                f"Effusion tracking: {current_status} ({current_volume:.0f} mL), "
                f"trend: {trend_direction}, alert: {alert_level}"
            )
            
            return trend
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def _calculate_progression_rate(
        self,
        data_points: List[ProgressionDataPoint]
    ) -> float:
        """
        Calculate progression rate using linear regression
        
        Args:
            data_points: List of data points
            
        Returns:
            Rate of change per month
        """
        if len(data_points) < 2:
            return 0.0
        
        # Convert dates to days since first measurement
        first_date = data_points[0].date
        x = np.array([
            (dp.date - first_date).days for dp in data_points
        ])
        y = np.array([dp.value for dp in data_points])
        
        # Linear regression
        if len(x) > 1 and np.std(x) > 0:
            slope, _ = np.polyfit(x, y, 1)
            # Convert to per-month rate
            rate_per_month = slope * 30.0
        else:
            rate_per_month = 0.0
        
        return rate_per_month
    
    def _classify_trend(self, rate: float) -> str:
        """
        Classify trend direction based on rate
        
        Args:
            rate: Rate of change
            
        Returns:
            Trend classification
        """
        if abs(rate) < self.STABLE_RATE_THRESHOLD:
            return 'stable'
        elif rate > 0:
            return 'worsening'
        else:
            return 'improving'
    
    def _predict_future_value(
        self,
        data_points: List[ProgressionDataPoint],
        rate: float,
        months_ahead: int = 3
    ) -> Optional[float]:
        """
        Predict future value based on current trend
        
        Args:
            data_points: Historical data points
            rate: Rate of change per month
            months_ahead: Number of months to predict ahead
            
        Returns:
            Predicted value or None if not enough data
        """
        if len(data_points) < 2:
            return None
        
        current_value = data_points[-1].value
        predicted_value = current_value + (rate * months_ahead)
        
        # Clamp to valid range [0, 1] for probabilities
        if 0 <= current_value <= 1:
            predicted_value = max(0.0, min(1.0, predicted_value))
        
        return predicted_value
    
    def _calculate_trend_confidence(
        self,
        data_points: List[ProgressionDataPoint]
    ) -> float:
        """
        Calculate confidence in trend analysis
        
        Args:
            data_points: List of data points
            
        Returns:
            Confidence score (0-1)
        """
        # Factor 1: Number of data points (more is better)
        n_points = len(data_points)
        points_score = min(n_points / 5.0, 1.0) * 0.4
        
        # Factor 2: Average confidence of individual measurements
        avg_confidence = np.mean([dp.confidence for dp in data_points]) * 0.3
        
        # Factor 3: Consistency of trend (low variance is better)
        values = np.array([dp.value for dp in data_points])
        if len(values) > 2:
            # Calculate R² for linear fit
            x = np.arange(len(values))
            slope, intercept = np.polyfit(x, values, 1)
            y_pred = slope * x + intercept
            ss_res = np.sum((values - y_pred) ** 2)
            ss_tot = np.sum((values - np.mean(values)) ** 2)
            r_squared = 1 - (ss_res / (ss_tot + 1e-10))
            consistency_score = max(0, r_squared) * 0.3
        else:
            consistency_score = 0.15
        
        confidence = points_score + avg_confidence + consistency_score
        return min(confidence, 1.0)
    
    def _determine_alert_level(
        self,
        rate: float,
        current_value: float,
        trend: str
    ) -> str:
        """
        Determine alert level based on progression
        
        Args:
            rate: Rate of change
            current_value: Current disease probability
            trend: Trend direction
            
        Returns:
            Alert level: 'none', 'monitor', 'urgent'
        """
        # Urgent if rapid worsening with high current value
        if (trend == 'worsening' and
            abs(rate) > self.RAPID_PROGRESSION_THRESHOLD and
            current_value > 0.7):
            return 'urgent'
        
        # Monitor if worsening or high current value
        if trend == 'worsening' or current_value > 0.6:
            return 'monitor'
        
        return 'none'
    
    def _assess_ctr_status(self, ctr: float) -> str:
        """Assess CTR status"""
        if ctr <= 0.5:
            return 'normal'
        elif ctr <= 0.55:
            return 'borderline'
        else:
            return 'abnormal'
    
    def _determine_ctr_alert_level(
        self,
        ctr: float,
        rate: float,
        trend: str
    ) -> str:
        """Determine alert level for CTR"""
        # Urgent if CTR > 0.6 and worsening
        if ctr > 0.6 and trend == 'worsening':
            return 'urgent'
        
        # Monitor if abnormal or worsening
        if ctr > 0.5 or trend == 'worsening':
            return 'monitor'
        
        return 'none'
    
    def _assess_effusion_status(self, volume_ml: float) -> str:
        """Assess effusion status"""
        if volume_ml < 100:
            return 'normal'
        elif volume_ml < 500:
            return 'small'
        elif volume_ml < 1000:
            return 'moderate'
        else:
            return 'large'
    
    def _determine_effusion_alert_level(
        self,
        volume_ml: float,
        rate: float,
        trend: str
    ) -> str:
        """Determine alert level for effusion"""
        # Urgent if large effusion and worsening
        if volume_ml > 1000 and trend == 'worsening':
            return 'urgent'
        
        # Monitor if moderate/large or worsening
        if volume_ml > 500 or trend == 'worsening':
            return 'monitor'
        
        return 'none'
    
    def generate_longitudinal_report(
        self,
        disease_trends: List[ProgressionTrend],
        measurement_trends: List[MeasurementTrend]
    ) -> Dict:
        """
        Generate comprehensive longitudinal report
        
        Args:
            disease_trends: List of disease progression trends
            measurement_trends: List of measurement trends
            
        Returns:
            Comprehensive report dictionary
        """
        try:
            # Identify diseases requiring attention
            urgent_diseases = [
                t for t in disease_trends if t.alert_level == 'urgent'
            ]
            monitor_diseases = [
                t for t in disease_trends if t.alert_level == 'monitor'
            ]
            
            # Identify measurements requiring attention
            urgent_measurements = [
                t for t in measurement_trends if t.alert_level == 'urgent'
            ]
            monitor_measurements = [
                t for t in measurement_trends if t.alert_level == 'monitor'
            ]
            
            # Overall assessment
            if urgent_diseases or urgent_measurements:
                overall_status = 'urgent_attention_required'
            elif monitor_diseases or monitor_measurements:
                overall_status = 'monitoring_recommended'
            else:
                overall_status = 'stable'
            
            report = {
                'overall_status': overall_status,
                'summary': {
                    'total_diseases_tracked': len(disease_trends),
                    'worsening_diseases': len([t for t in disease_trends if t.trend_direction == 'worsening']),
                    'improving_diseases': len([t for t in disease_trends if t.trend_direction == 'improving']),
                    'stable_diseases': len([t for t in disease_trends if t.trend_direction == 'stable']),
                    'urgent_alerts': len(urgent_diseases) + len(urgent_measurements),
                    'monitor_alerts': len(monitor_diseases) + len(monitor_measurements)
                },
                'disease_trends': [t.to_dict() for t in disease_trends],
                'measurement_trends': [t.to_dict() for t in measurement_trends],
                'urgent_findings': {
                    'diseases': [t.to_dict() for t in urgent_diseases],
                    'measurements': [t.to_dict() for t in urgent_measurements]
                },
                'monitoring_recommended': {
                    'diseases': [t.to_dict() for t in monitor_diseases],
                    'measurements': [t.to_dict() for t in monitor_measurements]
                }
            }
            
            self.logger.info(
                f"Longitudinal report generated: {overall_status}, "
                f"{len(urgent_diseases) + len(urgent_measurements)} urgent alerts"
            )
            
            return report
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)

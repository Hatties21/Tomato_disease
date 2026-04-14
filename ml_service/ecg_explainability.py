"""
ECG Explainability Module

Generates SHAP-like explanations for ECG features.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


def generate_ecg_shap_explanations(ecg_features, risk_score):
    """
    Generate SHAP-like explanations for ECG features
    
    Args:
        ecg_features: dict of extracted ECG features
        risk_score: predicted risk score (0-100)
        
    Returns:
        dict: SHAP-like explanations with Vietnamese descriptions
    """
    try:
        # Base value (average risk for normal ECG)
        base_value = 0.20  # 20% baseline risk
        
        # Calculate contribution of each feature to risk
        contributions = []
        
        for feature_name, feature_data in ecg_features.items():
            value = feature_data['value']
            normal_range = feature_data.get('normal_range', (0, 100))
            
            # Calculate how far from normal range
            deviation = calculate_deviation_score(value, normal_range)
            
            # Convert deviation to SHAP value (contribution to risk)
            shap_value = deviation * 0.15  # Scale factor
            
            # Determine impact direction
            if shap_value > 0:
                impact = 'tăng'
                impact_en = 'increases'
            else:
                impact = 'giảm'
                impact_en = 'decreases'
            
            # Format value display
            unit = feature_data.get('unit', '')
            value_display = f"{value:.1f} {unit}".strip()
            
            # Create explanation
            explanation_vi = f"{feature_data['name']} ({value_display}) {impact} nguy cơ {abs(shap_value)*100:.1f}%"
            explanation_en = f"{feature_name} ({value_display}) {impact_en} risk by {abs(shap_value)*100:.1f}%"
            
            contributions.append({
                'feature': feature_name,
                'feature_vi': feature_data['name'],
                'value': value,
                'value_display': value_display,
                'shap_value': shap_value,
                'abs_shap_value': abs(shap_value),
                'impact': impact,
                'impact_en': impact_en,
                'explanation_vi': explanation_vi,
                'explanation_en': explanation_en,
                'normal_range': normal_range,
                'description': feature_data.get('description', '')
            })
        
        # Sort by absolute SHAP value (most important first)
        contributions.sort(key=lambda x: x['abs_shap_value'], reverse=True)
        
        # Get top 10 features
        top_features = contributions[:10]
        
        # Create SHAP explanations structure
        shap_explanations = {
            'base_value': base_value,
            'prediction': risk_score / 100,  # Convert to 0-1 range
            'top_features': top_features,
            'feature_count': len(contributions),
            'explanation_type': 'ecg_features'
        }
        
        logger.info(f"✓ Generated ECG SHAP explanations with {len(top_features)} top features")
        return shap_explanations
        
    except Exception as e:
        logger.error(f"Error generating ECG SHAP explanations: {str(e)}")
        return None


def calculate_deviation_score(value, normal_range):
    """
    Calculate how much a value deviates from normal range
    
    Args:
        value: measured value
        normal_range: tuple (min, max) of normal range
        
    Returns:
        float: deviation score (-1 to 1, where 0 is normal)
    """
    min_val, max_val = normal_range
    mid_val = (min_val + max_val) / 2
    range_width = max_val - min_val
    
    if range_width == 0:
        return 0.0
    
    # Calculate normalized deviation
    if value < min_val:
        # Below normal range
        deviation = (min_val - value) / range_width
        return -min(deviation, 1.0)  # Cap at -1
    elif value > max_val:
        # Above normal range
        deviation = (value - max_val) / range_width
        return min(deviation, 1.0)  # Cap at 1
    else:
        # Within normal range
        return 0.0


def generate_ecg_attention_visualization(ecg_signal, ecg_features):
    """
    Generate attention-like visualization data for ECG signal
    
    Args:
        ecg_signal: numpy array of shape (12, N)
        ecg_features: dict of extracted features
        
    Returns:
        dict: Visualization data for frontend
    """
    try:
        # For now, return basic info
        # In future, can add actual attention weights or heatmap data
        
        visualization = {
            'signal_length': ecg_signal.shape[1],
            'num_leads': ecg_signal.shape[0],
            'sampling_rate': 100,  # Hz
            'duration_seconds': ecg_signal.shape[1] / 100,
            'key_features': {
                'heart_rate': ecg_features.get('heart_rate', {}).get('value', 0),
                'rhythm_regularity': ecg_features.get('rhythm_regularity', {}).get('value', 0),
                'signal_quality': ecg_features.get('signal_quality', {}).get('value', 0)
            },
            'lead_importance': {
                'Lead I': 0.85,
                'Lead II': 1.0,  # Primary lead
                'Lead III': 0.75,
                'aVR': 0.60,
                'aVL': 0.70,
                'aVF': 0.80,
                'V1': 0.90,
                'V2': 0.95,
                'V3': 0.95,
                'V4': 0.90,
                'V5': 0.85,
                'V6': 0.80
            }
        }
        
        logger.info("✓ Generated ECG attention visualization data")
        return visualization
        
    except Exception as e:
        logger.error(f"Error generating ECG visualization: {str(e)}")
        return None

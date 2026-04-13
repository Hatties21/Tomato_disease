#!/usr/bin/env python3
"""
Cardiac Risk Assessment CLI

Command-line interface for cardiac risk prediction pipeline.
Reads input from stdin as JSON and outputs result to stdout as JSON.
"""

import sys
import json
import os
import numpy as np
from PIL import Image
import traceback

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipelines.cardiac_risk_pipeline import (
    CardiacRiskPipeline,
    XrayInput,
    TabularInput,
    ECGInput
)


def load_xray_image(image_path: str) -> XrayInput:
    """Load X-ray image from file"""
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    
    return XrayInput(
        image=image_array,
        image_path=image_path
    )


def load_ecg_signal(ecg_path: str) -> ECGInput:
    """Load ECG signal from CSV file"""
    import pandas as pd
    
    # Load CSV
    df = pd.read_csv(ecg_path, header=None)
    
    # Expect shape (12, 5000) or (5000, 12)
    signal = df.values
    
    if signal.shape[0] == 5000 and signal.shape[1] == 12:
        signal = signal.T  # Transpose to (12, 5000)
    
    if signal.shape[0] != 12:
        raise ValueError(f"ECG signal must have 12 leads, got {signal.shape[0]}")
    
    # Pad or truncate to 5000 samples
    if signal.shape[1] < 5000:
        pad_width = 5000 - signal.shape[1]
        signal = np.pad(signal, ((0, 0), (0, pad_width)), mode='constant')
    elif signal.shape[1] > 5000:
        signal = signal[:, :5000]
    
    return ECGInput(signal=signal)


def load_clinical_data(clinical_dict: dict) -> TabularInput:
    """Load clinical data from dictionary"""
    return TabularInput(
        age=int(clinical_dict['age']),
        sex=int(clinical_dict['sex']),
        cp=int(clinical_dict['cp']),
        trestbps=int(clinical_dict['trestbps']),
        chol=int(clinical_dict['chol']),
        fbs=int(clinical_dict['fbs']),
        restecg=int(clinical_dict['restecg']),
        thalach=int(clinical_dict['thalach']),
        exang=int(clinical_dict['exang']),
        oldpeak=float(clinical_dict['oldpeak']),
        slope=int(clinical_dict['slope']),
        ca=int(clinical_dict['ca']),
        thal=int(clinical_dict['thal'])
    )


def health_check():
    """Perform health check on ML service"""
    try:
        import torch
        
        # Initialize pipeline
        pipeline = CardiacRiskPipeline()
        
        # Check device
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Check models can be loaded
        models_status = {
            'xray': False,
            'tabular': False,
            'ecg': False
        }
        
        try:
            pipeline._load_xray_model()
            models_status['xray'] = pipeline.xray_model is not None
        except:
            pass
        
        try:
            pipeline._load_tabular_model()
            models_status['tabular'] = pipeline.tabular_model is not None
        except:
            pass
        
        try:
            pipeline._load_ecg_model()
            models_status['ecg'] = pipeline.ecg_model is not None
        except:
            pass
        
        health = {
            'status': 'healthy' if any(models_status.values()) else 'unhealthy',
            'device': device,
            'models': models_status,
            'version': '1.0.0'
        }
        
        print(json.dumps(health))
        return 0
        
    except Exception as e:
        error_health = {
            'status': 'unhealthy',
            'error': str(e)
        }
        print(json.dumps(error_health))
        return 1


def main():
    """Main CLI entry point"""
    try:
        # Check for health check flag
        if len(sys.argv) > 1 and sys.argv[1] == '--health':
            return health_check()
        
        # Read input from stdin
        input_json = sys.stdin.read()
        input_data = json.loads(input_json)
        
        # Get fusion mode from options (default: ensemble)
        options = input_data.get('options', {})
        fusion_mode = options.get('fusion_mode', 'ensemble')
        
        # Initialize pipeline with fusion mode
        pipeline = CardiacRiskPipeline(fusion_mode=fusion_mode)
        
        # Prepare inputs
        xray_input = None
        tabular_input = None
        ecg_input = None
        
        if input_data.get('xray_path'):
            xray_input = load_xray_image(input_data['xray_path'])
        
        if input_data.get('ecg_path'):
            ecg_input = load_ecg_signal(input_data['ecg_path'])
        
        if input_data.get('clinical_data'):
            tabular_input = load_clinical_data(input_data['clinical_data'])
        
        # Run prediction
        result = pipeline.predict(
            xray_input=xray_input,
            tabular_input=tabular_input,
            ecg_input=ecg_input,
            parallel=True
        )
        
        # Format output
        output = {
            'risk_score': result.risk_score,
            'risk_category': result.risk_category,
            'confidence_interval': result.confidence_interval,
            'modalities_used': result.modalities_used,
            'branch_scores': result.branch_scores,
            'fusion_method': result.fusion_method
        }
        
        # Output JSON to stdout
        print(json.dumps(output))
        return 0
        
    except Exception as e:
        # Output error as JSON
        error_output = {
            'error': str(e),
            'traceback': traceback.format_exc()
        }
        print(json.dumps(error_output), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

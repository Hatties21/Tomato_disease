#!/usr/bin/env python3
"""
X-ray Detection CLI Wrapper

This script provides a command-line interface for the lung prediction pipeline.
It reads JSON input from stdin and writes JSON output to stdout.

Usage:
    echo '{"image_path": "xray.png"}' | python xray_detect_cli.py
"""

import sys
import json
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipelines.lung_prediction_pipeline import create_default_pipeline


def main():
    """Main CLI entry point"""
    try:
        # Read JSON input from stdin
        input_data = json.load(sys.stdin)
        
        # Extract parameters
        image_path = input_data.get('image_path')
        if not image_path:
            raise ValueError("Missing required parameter: image_path")
        
        # Validate image file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Extract patient metadata
        patient_metadata = input_data.get('patient_metadata', {})
        
        # Extract configuration
        device = os.environ.get('DEVICE', 'cpu')
        config_data = input_data.get('config', {})
        confidence_threshold = config_data.get('confidence_threshold', 0.3)
        enable_gradcam = config_data.get('enable_gradcam', True)
        enable_triage = config_data.get('enable_triage', True)
        
        # Create pipeline with configuration from YAML
        # Don't override model_path - let it use the config from lung_detection_config.yaml
        pipeline = create_default_pipeline(
            device=device
        )
        
        # Update pipeline config
        pipeline.config.postprocessing.confidence_threshold = confidence_threshold
        pipeline.config.enable_gradcam = enable_gradcam
        pipeline.config.enable_triage = enable_triage
        
        # Run prediction
        result = pipeline.predict_complete(
            image_path=image_path,
            patient_metadata=patient_metadata
        )
        
        # Convert result to dict
        output = result.to_dict()
        
        # Write JSON output to stdout
        json.dump(output, sys.stdout, indent=2)
        sys.stdout.flush()
        
        # Exit successfully
        sys.exit(0)
        
    except FileNotFoundError as e:
        # File not found error
        error_output = {
            'error': str(e),
            'error_code': 'FILE_NOT_FOUND',
            'details': 'The specified image file does not exist'
        }
        json.dump(error_output, sys.stdout, indent=2)
        sys.stdout.flush()
        sys.exit(1)
        
    except ValueError as e:
        # Invalid parameter error
        error_output = {
            'error': str(e),
            'error_code': 'INVALID_PARAMETER',
            'details': 'One or more parameters are invalid'
        }
        json.dump(error_output, sys.stdout, indent=2)
        sys.stdout.flush()
        sys.exit(1)
        
    except Exception as e:
        # General error
        error_output = {
            'error': str(e),
            'error_code': 'INFERENCE_FAILED',
            'details': 'An error occurred during X-ray detection'
        }
        json.dump(error_output, sys.stdout, indent=2)
        sys.stdout.flush()
        sys.exit(1)


if __name__ == '__main__':
    main()

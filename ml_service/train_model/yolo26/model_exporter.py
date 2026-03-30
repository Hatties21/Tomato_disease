"""
Model Exporter Component
Export trained models to multiple formats
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelExporter:
    """
    Export YOLO26 models to multiple formats:
    - PyTorch (.pt)
    - ONNX
    - TensorRT
    """
    
    def __init__(self, model_path: str):
        """
        Initialize model exporter
        
        Args:
            model_path: Path to trained PyTorch model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load model from path"""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics package not installed")
        
        self.model = YOLO(self.model_path)
        logger.info(f"✓ Model loaded: {self.model_path}")
    
    def export_pytorch(self, output_path: str) -> Dict[str, Any]:
        """
        Export to PyTorch .pt format
        
        Args:
            output_path: Output file path
            
        Returns:
            Export result with path, size, and time
        """
        logger.info("Exporting to PyTorch format...")
        
        start_time = time.time()
        
        # Create output directory
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save(output_path)
        
        export_time = time.time() - start_time
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        
        logger.info(f"✓ PyTorch export complete: {output_path}")
        logger.info(f"  Size: {file_size_mb:.2f} MB")
        logger.info(f"  Time: {export_time:.2f}s")
        
        return {
            'format': 'pytorch',
            'path': output_path,
            'size_mb': file_size_mb,
            'export_time_s': export_time
        }
    
    def export_onnx(self, output_path: str, input_size: Tuple[int, int] = (512, 512)) -> Dict[str, Any]:
        """
        Export to ONNX format
        
        Args:
            output_path: Output file path
            input_size: Model input size (height, width)
            
        Returns:
            Export result
        """
        logger.info("Exporting to ONNX format...")
        
        start_time = time.time()
        
        try:
            # Export to ONNX
            self.model.export(
                format='onnx',
                imgsz=input_size,
                dynamic=True,  # Dynamic batch size
                simplify=True
            )
            
            # YOLO exports to same directory with .onnx extension
            base_name = Path(self.model_path).stem
            onnx_path = Path(self.model_path).parent / f"{base_name}.onnx"
            
            # Move to desired output path if different
            if str(onnx_path) != output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                onnx_path.rename(output_path)
                onnx_path = Path(output_path)
            
            export_time = time.time() - start_time
            file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
            
            logger.info(f"✓ ONNX export complete: {onnx_path}")
            logger.info(f"  Size: {file_size_mb:.2f} MB")
            logger.info(f"  Time: {export_time:.2f}s")
            
            return {
                'format': 'onnx',
                'path': str(onnx_path),
                'size_mb': file_size_mb,
                'export_time_s': export_time
            }
            
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return {
                'format': 'onnx',
                'path': None,
                'error': str(e)
            }
    
    def export_tensorrt(self, output_path: str, precision: str = 'fp16') -> Dict[str, Any]:
        """
        Export to TensorRT format
        
        Args:
            output_path: Output file path
            precision: 'fp32', 'fp16', or 'int8'
            
        Returns:
            Export result
        """
        logger.info(f"Exporting to TensorRT format ({precision})...")
        
        start_time = time.time()
        
        try:
            # Export to TensorRT
            self.model.export(
                format='engine',
                half=(precision == 'fp16'),
                int8=(precision == 'int8')
            )
            
            # YOLO exports to same directory with .engine extension
            base_name = Path(self.model_path).stem
            trt_path = Path(self.model_path).parent / f"{base_name}.engine"
            
            # Move to desired output path if different
            if str(trt_path) != output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                trt_path.rename(output_path)
                trt_path = Path(output_path)
            
            export_time = time.time() - start_time
            file_size_mb = os.path.getsize(trt_path) / (1024 * 1024)
            
            logger.info(f"✓ TensorRT export complete: {trt_path}")
            logger.info(f"  Size: {file_size_mb:.2f} MB")
            logger.info(f"  Time: {export_time:.2f}s")
            
            return {
                'format': 'tensorrt',
                'path': str(trt_path),
                'size_mb': file_size_mb,
                'export_time_s': export_time,
                'precision': precision
            }
            
        except Exception as e:
            logger.error(f"TensorRT export failed: {e}")
            logger.info("Note: TensorRT export requires CUDA and TensorRT installed")
            return {
                'format': 'tensorrt',
                'path': None,
                'error': str(e)
            }
    
    def export_all(self, output_dir: str, input_size: Tuple[int, int] = (512, 512)) -> Dict[str, Any]:
        """
        Export to all formats
        
        Args:
            output_dir: Output directory
            input_size: Model input size
            
        Returns:
            Dict with all export results
        """
        logger.info("=" * 60)
        logger.info("Exporting model to all formats")
        logger.info("=" * 60)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        base_name = Path(self.model_path).stem
        
        results = {}
        
        # PyTorch
        pytorch_path = output_path / f"{base_name}.pt"
        results['pytorch'] = self.export_pytorch(str(pytorch_path))
        
        # ONNX
        onnx_path = output_path / f"{base_name}.onnx"
        results['onnx'] = self.export_onnx(str(onnx_path), input_size)
        
        # TensorRT
        trt_path = output_path / f"{base_name}.engine"
        results['tensorrt'] = self.export_tensorrt(str(trt_path))
        
        logger.info("\n" + "=" * 60)
        logger.info("Export Summary")
        logger.info("=" * 60)
        for format_name, result in results.items():
            if result.get('path'):
                logger.info(f"✓ {format_name.upper()}: {result['size_mb']:.2f} MB")
            else:
                logger.info(f"✗ {format_name.upper()}: Failed")
        logger.info("=" * 60)
        
        return results
    
    def validate_export(self, exported_path: str, test_images: List[str]) -> Dict[str, Any]:
        """
        Validate exported model with test images
        
        Args:
            exported_path: Path to exported model
            test_images: List of test image paths
            
        Returns:
            Validation results
        """
        logger.info(f"Validating exported model: {exported_path}")
        
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics package not installed")
        
        # Load exported model
        model = YOLO(exported_path)
        
        # Run inference on test images
        results = []
        for img_path in test_images:
            result = model.predict(img_path, verbose=False)
            results.append(result)
        
        logger.info(f"✓ Validation complete: {len(test_images)} images processed")
        
        return {
            'model_path': exported_path,
            'num_test_images': len(test_images),
            'results': results
        }

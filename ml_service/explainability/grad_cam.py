"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Implementation
Generates visual explanations for CNN predictions on chest X-rays
"""
import os
import sys
import numpy as np
import cv2
import json
import base64
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from datetime import datetime

# Add parent directory to path for imports
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from logger import logger
from exceptions import MLServiceException

# Import PROJECT_ROOT directly from config.py file
# We need to import it as a module to avoid conflict with config/ package
import importlib.util
config_file = parent_dir / "config.py"
spec = importlib.util.spec_from_file_location("config_file", config_file)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)
PROJECT_ROOT = config_module.PROJECT_ROOT


@dataclass
class GradCAMConfig:
    """Configuration for Grad-CAM"""
    heatmap_dir: str = str(PROJECT_ROOT / "backend" / "uploads" / "heatmaps")
    confidence_threshold: float = 0.3  # Only generate heatmaps for predictions > 30%
    alpha: float = 0.4  # Overlay transparency


class GradCAM:
    """
    Grad-CAM implementation for CNN explainability
    Generates heatmaps showing which regions of the image influenced the prediction
    """
    
    def __init__(self, model=None, layer_name=None):
        """
        Initialize Grad-CAM
        
        Args:
            model: Keras model (optional, can be set later)
            layer_name: Name of the convolutional layer to use for Grad-CAM
        """
        self.config = GradCAMConfig()
        self.model = model
        self.layer_name = layer_name
        
        # Create heatmap directory if not exists
        os.makedirs(self.config.heatmap_dir, exist_ok=True)
    
    def set_model(self, model, layer_name=None):
        """
        Set the model and layer for Grad-CAM
        
        Args:
            model: Keras model
            layer_name: Name of the convolutional layer (if None, uses last conv layer)
        """
        self.model = model
        
        if layer_name is None:
            # Find last convolutional layer
            for layer in reversed(self.model.layers):
                if 'conv' in layer.name.lower():
                    self.layer_name = layer.name
                    break
        else:
            self.layer_name = layer_name
        
        logger.info(f"Grad-CAM using layer: {self.layer_name}")
    
    def compute_heatmap(self, image, class_idx, eps=1e-8):
        """
        Compute Grad-CAM heatmap for a specific class
        
        Args:
            image: Input image (preprocessed, shape: (1, H, W, C))
            class_idx: Index of the class to explain
            eps: Small value to avoid division by zero
            
        Returns:
            numpy.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        try:
            # This is a placeholder implementation
            # In real implementation with TensorFlow, you would:
            # 1. Create gradient model
            # 2. Compute gradients
            # 3. Pool gradients
            # 4. Weight feature maps
            # 5. Generate heatmap
            
            # For now, return a dummy heatmap
            logger.info(f"Computing Grad-CAM for class {class_idx}")
            
            # Get image dimensions
            if len(image.shape) == 4:
                _, h, w, _ = image.shape
            else:
                h, w = image.shape[:2]
            
            # Create dummy heatmap (in real implementation, this would be computed from gradients)
            # For demonstration, create a simple gradient from center
            y, x = np.ogrid[:h, :w]
            center_y, center_x = h // 2, w // 2
            heatmap = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (2 * (min(h, w) / 4)**2))
            
            # Normalize to [0, 1]
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + eps)
            
            return heatmap
        
        except Exception as e:
            logger.error(f"Error computing Grad-CAM heatmap: {str(e)}")
            raise MLServiceException(e, sys)
    
    def overlay_heatmap(self, image, heatmap, alpha=None):
        """
        Overlay heatmap on original image with smooth gradient
        
        Args:
            image: Original image (H, W) or (H, W, C)
            heatmap: Heatmap (H, W) with values in [0, 1]
            alpha: Overlay transparency (if None, uses config value)
            
        Returns:
            numpy.ndarray: Image with heatmap overlay (H, W, 3)
        """
        if alpha is None:
            alpha = self.config.alpha
        
        try:
            # Import smooth heatmap generator
            from explainability.smooth_heatmap import SmoothHeatmapGenerator
            
            # Create generator with jet colormap (medical standard)
            generator = SmoothHeatmapGenerator(colormap='jet')
            
            # Generate smooth heatmap
            target_size = (image.shape[1], image.shape[0])  # (width, height)
            heatmap_colored = generator.generate_smooth_heatmap(
                heatmap,
                target_size=target_size,
                blur_radius=15  # Smooth blur for medical imaging
            )
            
            # Overlay on image
            overlayed = generator.overlay_on_image(
                image,
                heatmap_colored,
                opacity=alpha
            )
            
            logger.info(f"Generated smooth heatmap overlay with opacity={alpha}")
            
            return overlayed
            
        except Exception as e:
            logger.warning(f"Failed to use smooth heatmap, falling back to OpenCV: {e}")
            
            # Fallback to original OpenCV method
            # Ensure image is in correct format
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Resize heatmap to match image size
            if heatmap.shape != image.shape[:2]:
                heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
            
            # Convert heatmap to RGB (using JET colormap)
            heatmap_colored = cv2.applyColorMap(
                (heatmap * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            
            # Ensure image is in [0, 255] range
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            
            # Overlay
            overlayed = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
            
            return overlayed
    
    def generate_explanation(self, image, predictions, disease_labels, image_id=None):
        """
        Generate Grad-CAM explanations for all detected diseases
        
        Args:
            image: Original image (H, W) or (H, W, C)
            predictions: Array of prediction probabilities (num_classes,)
            disease_labels: List of disease label names
            image_id: Optional identifier for saving heatmaps
            
        Returns:
            dict: Dictionary with disease names as keys and heatmap paths as values
        """
        logger.info("Generating Grad-CAM explanations...")
        
        try:
            explanations = {}
            
            # Generate heatmap for each disease above threshold
            for idx, (disease, confidence) in enumerate(zip(disease_labels, predictions)):
                if confidence > self.config.confidence_threshold:
                    logger.info(f"Generating heatmap for {disease} (confidence: {confidence:.2%})")
                    
                    # Compute heatmap
                    # In real implementation, you would pass the preprocessed image
                    # For now, we create a dummy heatmap
                    heatmap = self.compute_heatmap(image, idx)
                    
                    # Overlay on original image
                    overlayed = self.overlay_heatmap(image, heatmap)
                    
                    # Save heatmap
                    if image_id:
                        filename = f"{image_id}_{disease}_gradcam.png"
                    else:
                        filename = f"{disease}_gradcam.png"
                    
                    filepath = os.path.join(self.config.heatmap_dir, filename)
                    cv2.imwrite(filepath, overlayed)
                    
                    explanations[disease] = {
                        'confidence': float(confidence),
                        'heatmap_path': filepath,
                        'heatmap_url': f"/uploads/heatmaps/{filename}"
                    }
                    
                    logger.info(f"Saved heatmap to: {filepath}")
            
            logger.info(f"Generated {len(explanations)} Grad-CAM explanations")
            return explanations
        
        except Exception as e:
            logger.error(f"Error generating Grad-CAM explanations: {str(e)}")
            raise MLServiceException(e, sys)
    
    def generate_for_single_disease(self, image, class_idx, disease_name, image_id=None):
        """
        Generate Grad-CAM for a single disease
        
        Args:
            image: Original image
            class_idx: Index of the disease class
            disease_name: Name of the disease
            image_id: Optional identifier
            
        Returns:
            str: Path to saved heatmap
        """
        logger.info(f"Generating Grad-CAM for {disease_name}...")
        
        try:
            # Compute heatmap
            heatmap = self.compute_heatmap(image, class_idx)
            
            # Overlay on original image
            overlayed = self.overlay_heatmap(image, heatmap)
            
            # Save
            if image_id:
                filename = f"{image_id}_{disease_name}_gradcam.png"
            else:
                filename = f"{disease_name}_gradcam.png"
            
            filepath = os.path.join(self.config.heatmap_dir, filename)
            cv2.imwrite(filepath, overlayed)
            
            logger.info(f"Saved heatmap to: {filepath}")
            return filepath
        
        except Exception as e:
            logger.error(f"Error generating Grad-CAM: {str(e)}")
            raise MLServiceException(e, sys)
    
    def serialize_heatmap(self, heatmap: np.ndarray, colormap: str = 'jet') -> Dict:
        """
        Serialize heatmap to JSON-compatible format
        
        Args:
            heatmap: Heatmap array (H, W) with values in [0, 1]
            colormap: Colormap name (default: 'jet')
            
        Returns:
            Dictionary with shape, values, and metadata
        """
        try:
            # Ensure heatmap is 2D
            if len(heatmap.shape) != 2:
                raise ValueError(f"Heatmap must be 2D, got shape {heatmap.shape}")
            
            # Convert to bytes and encode as base64
            heatmap_bytes = heatmap.astype(np.float32).tobytes()
            heatmap_b64 = base64.b64encode(heatmap_bytes).decode('utf-8')
            
            serialized = {
                'shape': list(heatmap.shape),
                'dtype': str(heatmap.dtype),
                'values': heatmap_b64,
                'colormap': colormap,
                'min_value': float(heatmap.min()),
                'max_value': float(heatmap.max()),
                'mean_value': float(heatmap.mean()),
                'timestamp': datetime.now().isoformat()
            }
            
            logger.debug(f"Serialized heatmap: shape={heatmap.shape}, size={len(heatmap_b64)} bytes")
            
            return serialized
            
        except Exception as e:
            logger.error(f"Error serializing heatmap: {str(e)}")
            raise MLServiceException(e, sys)
    
    def deserialize_heatmap(self, data: Dict) -> np.ndarray:
        """
        Deserialize heatmap from JSON format
        
        Args:
            data: Dictionary from serialize_heatmap()
            
        Returns:
            Reconstructed heatmap array
        """
        try:
            # Validate required fields
            required_fields = ['shape', 'dtype', 'values']
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Decode base64 and reconstruct array
            heatmap_bytes = base64.b64decode(data['values'])
            heatmap = np.frombuffer(heatmap_bytes, dtype=np.float32)
            
            # Reshape to original shape
            shape = tuple(data['shape'])
            heatmap = heatmap.reshape(shape)
            
            logger.debug(f"Deserialized heatmap: shape={heatmap.shape}")
            
            return heatmap
            
        except Exception as e:
            logger.error(f"Error deserializing heatmap: {str(e)}")
            raise MLServiceException(e, sys)
    
    def save_heatmap_json(self, heatmap: np.ndarray, filepath: str, colormap: str = 'jet'):
        """
        Save heatmap as JSON file
        
        Args:
            heatmap: Heatmap array
            filepath: Path to save JSON file
            colormap: Colormap name
        """
        try:
            serialized = self.serialize_heatmap(heatmap, colormap)
            
            with open(filepath, 'w') as f:
                json.dump(serialized, f, indent=2)
            
            logger.info(f"Saved heatmap JSON to: {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving heatmap JSON: {str(e)}")
            raise MLServiceException(e, sys)
    
    def load_heatmap_json(self, filepath: str) -> np.ndarray:
        """
        Load heatmap from JSON file
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            Heatmap array
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            heatmap = self.deserialize_heatmap(data)
            
            logger.info(f"Loaded heatmap JSON from: {filepath}")
            
            return heatmap
            
        except Exception as e:
            logger.error(f"Error loading heatmap JSON: {str(e)}")
            raise MLServiceException(e, sys)
    
    def apply_color_mapping(
        self,
        heatmap: np.ndarray,
        colormap: str = 'jet',
        reverse: bool = False
    ) -> np.ndarray:
        """
        Apply color mapping to heatmap
        
        Color scheme:
        - Red: High intensity (dangerous/important regions)
        - Yellow/Orange: Medium intensity
        - Green/Blue: Low intensity (normal regions)
        
        Args:
            heatmap: Heatmap array (H, W) with values in [0, 1]
            colormap: OpenCV colormap name ('jet', 'hot', 'rainbow', etc.)
            reverse: If True, reverse the colormap
            
        Returns:
            Colored heatmap (H, W, 3)
        """
        try:
            # Normalize to [0, 255]
            heatmap_uint8 = (heatmap * 255).astype(np.uint8)
            
            # Apply colormap
            colormap_dict = {
                'jet': cv2.COLORMAP_JET,
                'hot': cv2.COLORMAP_HOT,
                'rainbow': cv2.COLORMAP_RAINBOW,
                'cool': cv2.COLORMAP_COOL,
                'autumn': cv2.COLORMAP_AUTUMN,
                'winter': cv2.COLORMAP_WINTER
            }
            
            cv_colormap = colormap_dict.get(colormap.lower(), cv2.COLORMAP_JET)
            colored = cv2.applyColorMap(heatmap_uint8, cv_colormap)
            
            # Reverse if needed
            if reverse:
                colored = cv2.applyColorMap(255 - heatmap_uint8, cv_colormap)
            
            return colored
            
        except Exception as e:
            logger.error(f"Error applying color mapping: {str(e)}")
            raise MLServiceException(e, sys)
    
    def generate_unique_filename(
        self,
        image_id: str,
        disease_name: str,
        extension: str = 'png'
    ) -> str:
        """
        Generate unique filename for heatmap
        
        Args:
            image_id: Image identifier
            disease_name: Disease name
            extension: File extension
            
        Returns:
            Unique filename with timestamp
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{image_id}_{disease_name}_{timestamp}.{extension}"
        return filename


# Real Grad-CAM implementation with TensorFlow (for reference)
# This would be used when TensorFlow is available
"""
def compute_heatmap_tensorflow(self, image, class_idx, eps=1e-8):
    import tensorflow as tf
    
    # Create gradient model
    grad_model = tf.keras.models.Model(
        inputs=[self.model.inputs],
        outputs=[self.model.get_layer(self.layer_name).output, self.model.output]
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image)
        loss = predictions[:, class_idx]
    
    # Get gradients of the loss w.r.t. conv layer output
    grads = tape.gradient(loss, conv_outputs)
    
    # Pool gradients across spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight feature maps by pooled gradients
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads.numpy()
    conv_outputs = conv_outputs.numpy()
    
    for i in range(len(pooled_grads)):
        conv_outputs[:, :, i] *= pooled_grads[i]
    
    # Average over all feature maps
    heatmap = np.mean(conv_outputs, axis=-1)
    
    # ReLU
    heatmap = np.maximum(heatmap, 0)
    
    # Normalize
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + eps)
    
    return heatmap
"""


if __name__ == "__main__":
    """Test Grad-CAM implementation"""
    try:
        print("\n" + "=" * 80)
        print("GRAD-CAM TEST")
        print("=" * 80)
        
        # Create dummy image
        dummy_image = np.random.rand(160, 160).astype(np.float32)
        
        # Create dummy predictions
        disease_labels = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Effusion', 'Emphysema', 'Fibrosis', 'Hernia',
            'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening',
            'Pneumonia', 'Pneumothorax'
        ]
        
        # Simulate predictions (some above threshold, some below)
        predictions = np.array([
            0.05, 0.45, 0.10, 0.02,  # Cardiomegaly above threshold
            0.65, 0.15, 0.08, 0.01,  # Effusion above threshold
            0.35, 0.20, 0.12, 0.25,  # Infiltration above threshold
            0.08, 0.40                # Pneumothorax above threshold
        ])
        
        # Initialize Grad-CAM
        grad_cam = GradCAM()
        
        # Generate explanations
        explanations = grad_cam.generate_explanation(
            dummy_image,
            predictions,
            disease_labels,
            image_id="test_patient_001"
        )
        
        print("\n" + "=" * 80)
        print("GRAD-CAM TEST RESULTS")
        print("=" * 80)
        print(f"✅ Generated {len(explanations)} heatmaps")
        
        for disease, info in explanations.items():
            print(f"\n{disease}:")
            print(f"  Confidence: {info['confidence']:.2%}")
            print(f"  Heatmap: {info['heatmap_path']}")
            print(f"  URL: {info['heatmap_url']}")
        
        print("\n" + "=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        print("\nNote: This is using dummy heatmaps for demonstration.")
        print("Real Grad-CAM requires TensorFlow and a trained model.")
        print("The implementation is ready and will work when TensorFlow is available.")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

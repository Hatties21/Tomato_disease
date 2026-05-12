"""
Classifier for Tomato Disease Detection

This module implements inference for the trained CNN model:
- Load trained model checkpoint
- Preprocess images for inference
- Run forward pass and get predictions
- Return top-3 predictions with confidence scores

Requirements: 2.1, 2.2, 2.3, 2.4
"""

import torch
import torch.nn as nn
import torchvision.models as models
from pathlib import Path
import time
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from preprocessing import load_and_preprocess_image, get_inference_transforms

BEST_MODEL_PATH = config.BEST_MODEL_PATH
MODEL_ARCHITECTURE = config.MODEL_ARCHITECTURE
NUM_CLASSES = config.NUM_CLASSES
DEVICE = config.DEVICE
TOP_K = config.TOP_K
CONFIDENCE_THRESHOLD = config.CONFIDENCE_THRESHOLD
get_device = config.get_device

from __init__ import DISEASE_CLASSES, DISEASE_NAMES_VI, DISEASE_NAMES_EN


class TomatoDiseaseClassifier:
    """
    CNN-based classifier for tomato disease detection
    
    Attributes:
        model: Loaded PyTorch model
        device: Device for inference (cuda or cpu)
        class_names: List of disease class names
    """
    
    def __init__(self, model_path=None, device=None):
        """
        Initialize classifier
        
        Args:
            model_path: Path to model checkpoint (default: BEST_MODEL_PATH)
            device: Device for inference (default: auto-detect)
        """
        self.model_path = Path(model_path) if model_path else BEST_MODEL_PATH
        self.device = device if device else get_device()
        self.class_names = DISEASE_CLASSES
        self.model = None
        self.transform = get_inference_transforms()
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """
        Load trained model from checkpoint
        
        Raises:
            FileNotFoundError: If model checkpoint not found
            RuntimeError: If model loading fails
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint không tồn tại: {self.model_path}\n"
                f"Vui lòng train model trước (xem TASK3_GUIDE.md)"
            )
        
        try:
            print(f"📦 Loading model from: {self.model_path}")
            
            # Create model architecture
            if MODEL_ARCHITECTURE == "densenet121":
                self.model = models.densenet121(pretrained=False)
                # Replace classifier
                num_features = self.model.classifier.in_features
                self.model.classifier = nn.Linear(num_features, NUM_CLASSES)
            
            elif MODEL_ARCHITECTURE == "mobilenet_v3_small":
                self.model = models.mobilenet_v3_small(pretrained=False)
                # Replace classifier
                self.model.classifier[3] = nn.Linear(self.model.classifier[3].in_features, NUM_CLASSES)
            
            elif MODEL_ARCHITECTURE == "mobilenet_v3_large":
                self.model = models.mobilenet_v3_large(pretrained=False)
                # Replace classifier
                self.model.classifier[3] = nn.Linear(self.model.classifier[3].in_features, NUM_CLASSES)
            
            elif MODEL_ARCHITECTURE == "efficientnet_b0":
                self.model = models.efficientnet_b0(pretrained=False)
                # Replace classifier
                num_features = self.model.classifier[1].in_features
                self.model.classifier[1] = nn.Linear(num_features, NUM_CLASSES)
            
            elif MODEL_ARCHITECTURE == "resnet50":
                self.model = models.resnet50(pretrained=False)
                # Replace classifier
                num_features = self.model.fc.in_features
                self.model.fc = nn.Linear(num_features, NUM_CLASSES)
            
            else:
                raise ValueError(f"Unsupported model architecture: {MODEL_ARCHITECTURE}")
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            state_dict = None
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Remove 'backbone.' prefix if present (from training wrapper)
            if any(k.startswith('backbone.') for k in state_dict.keys()):
                state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
            
            # Load the state dict
            self.model.load_state_dict(state_dict)
            
            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Model loaded successfully on {self.device}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {str(e)}")
    
    def predict(self, image_path):
        """
        Predict disease class for a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict: Prediction result with structure:
                {
                    "predicted_class": str,
                    "predicted_class_vi": str,
                    "predicted_class_en": str,
                    "confidence": float (0-100),
                    "all_probabilities": dict {class: probability},
                    "inference_time": float (seconds)
                }
        
        Raises:
            FileNotFoundError: If image file not found
            ValueError: If image preprocessing fails
        """
        start_time = time.time()
        
        try:
            # Load and preprocess image
            image_tensor = load_and_preprocess_image(image_path, self.transform)
            image_tensor = image_tensor.to(self.device)
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get predicted class
            confidence, predicted_idx = torch.max(probabilities, 1)
            predicted_class = self.class_names[predicted_idx.item()]
            confidence_percent = confidence.item() * 100
            
            # Get all class probabilities
            all_probs = {}
            for idx, class_name in enumerate(self.class_names):
                all_probs[class_name] = probabilities[0][idx].item() * 100
            
            inference_time = time.time() - start_time
            
            result = {
                "predicted_class": predicted_class,
                "predicted_class_vi": DISEASE_NAMES_VI[predicted_class],
                "predicted_class_en": DISEASE_NAMES_EN[predicted_class],
                "confidence": round(confidence_percent, 2),
                "all_probabilities": {k: round(v, 2) for k, v in all_probs.items()},
                "inference_time": round(inference_time, 3)
            }
            
            return result
            
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Image file không tồn tại: {image_path}")
        
        except Exception as e:
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def predict_top_k(self, image_path, k=None):
        """
        Predict top-K disease classes for a single image
        WITH OOD detection and confidence calibration
        
        Args:
            image_path: Path to image file
            k: Number of top predictions to return (default: TOP_K from config)
            
        Returns:
            dict: Prediction result with structure:
                {
                    "predicted_class": str,
                    "predicted_class_vi": str,
                    "predicted_class_en": str,
                    "confidence": float (0-100),  # CALIBRATED confidence
                    "raw_confidence": float (0-100),  # Original confidence
                    "top_k_predictions": [...],
                    "inference_time": float (seconds),
                    "ood_detection": Dict,  # OOD detection results
                    "quality_check": Dict,  # Image quality results
                    "warnings": List[Dict],  # All warnings combined
                    "is_reliable": bool  # Overall reliability flag
                }
        
        Requirements: 2.4 (Top-3 predictions) + OOD detection + Quality check
        """
        if k is None:
            k = TOP_K
        
        start_time = time.time()
        
        try:
            # Load and preprocess image
            image_tensor = load_and_preprocess_image(image_path, self.transform)
            image_tensor = image_tensor.to(self.device)
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Convert to list for analysis
            probs_list = probabilities[0].cpu().numpy().tolist()
            
            # Get top-K predictions
            top_k_probs, top_k_indices = torch.topk(probabilities, k, dim=1)
            
            # Build top-K predictions list
            top_k_predictions = []
            for i in range(k):
                class_idx = top_k_indices[0][i].item()
                class_name = self.class_names[class_idx]
                confidence = top_k_probs[0][i].item() * 100
                
                top_k_predictions.append({
                    "class": class_name,
                    "class_vi": DISEASE_NAMES_VI[class_name],
                    "class_en": DISEASE_NAMES_EN[class_name],
                    "confidence": round(confidence, 2)
                })
            
            # === NEW: OOD Detection ===
            from ood_detector import detect_ood
            ood_result = detect_ood(probs_list, top_k_predictions, strict_mode=True)
            
            # === NEW: Image Quality Check ===
            from image_quality_checker import check_image_quality
            quality_result = check_image_quality(image_path, strict_mode=True)
            
            # === NEW: Confidence Calibration ===
            raw_confidence = top_k_predictions[0]["confidence"]
            
            # Apply OOD adjustment
            ood_adjustment = 1.0
            if ood_result["action"] == "REJECT":
                ood_adjustment = 0.3
            elif ood_result["action"] == "WARNING":
                ood_adjustment = 0.6
            elif ood_result["confidence_level"] == "MEDIUM":
                ood_adjustment = 0.85
            
            # Apply quality adjustment
            quality_adjustment = quality_result["quality_score"]
            
            # Combined adjustment
            total_adjustment = ood_adjustment * quality_adjustment
            calibrated_confidence = raw_confidence * total_adjustment
            
            # Cap at 92% (never 100%)
            calibrated_confidence = min(calibrated_confidence, 92.0)
            
            # === Collect All Warnings ===
            all_warnings = []
            
            # Add OOD warnings
            if ood_result["warnings"]:
                all_warnings.extend(ood_result["warnings"])
            
            # Add quality warnings
            if quality_result["warnings"]:
                all_warnings.extend(quality_result["warnings"])
            
            # === Determine Reliability ===
            is_reliable = (
                ood_result["action"] == "ACCEPT" and
                quality_result["action"] in ["ACCEPT", "WARNING"] and
                calibrated_confidence >= 60.0
            )
            
            inference_time = time.time() - start_time
            
            # Top prediction
            predicted_class = top_k_predictions[0]["class"]
            
            result = {
                "predicted_class": predicted_class,
                "predicted_class_vi": DISEASE_NAMES_VI[predicted_class],
                "predicted_class_en": DISEASE_NAMES_EN[predicted_class],
                "confidence": round(calibrated_confidence, 2),  # CALIBRATED
                "raw_confidence": round(raw_confidence, 2),  # ORIGINAL
                "top_k_predictions": top_k_predictions,
                "inference_time": round(inference_time, 3),
                "ood_detection": {
                    "is_ood": ood_result["is_ood"],
                    "confidence_level": ood_result["confidence_level"],
                    "ood_score": ood_result["ood_score"],
                    "action": ood_result["action"],
                    "metrics": ood_result["metrics"]
                },
                "quality_check": {
                    "overall_quality": quality_result["overall_quality"],
                    "quality_score": quality_result["quality_score"],
                    "action": quality_result["action"],
                    "issues": quality_result["issues"]
                },
                "warnings": all_warnings,
                "is_reliable": is_reliable,
                "calibration": {
                    "ood_adjustment": round(ood_adjustment, 3),
                    "quality_adjustment": round(quality_adjustment, 3),
                    "total_adjustment": round(total_adjustment, 3)
                }
            }
            
            return result
            
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Image file không tồn tại: {image_path}")
        
        except Exception as e:
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def predict_batch(self, image_paths):
        """
        Predict disease classes for multiple images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            list: List of prediction results (one per image)
        """
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_top_k(image_path)
                results.append(result)
            except Exception as e:
                results.append({
                    "error": str(e),
                    "image_path": str(image_path)
                })
        
        return results


# ============================================================================
# Convenience Functions
# ============================================================================

# Global classifier instance (lazy loading)
_classifier_instance = None


def get_classifier():
    """
    Get global classifier instance (singleton pattern)
    
    Returns:
        TomatoDiseaseClassifier: Classifier instance
    """
    global _classifier_instance
    
    if _classifier_instance is None:
        _classifier_instance = TomatoDiseaseClassifier()
    
    return _classifier_instance


def classify_image(image_path, top_k=True):
    """
    Convenience function to classify a single image
    
    Args:
        image_path: Path to image file
        top_k: If True, return top-K predictions (default: True)
        
    Returns:
        dict: Prediction result
    """
    classifier = get_classifier()
    
    if top_k:
        return classifier.predict_top_k(image_path)
    else:
        return classifier.predict(image_path)


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("Tomato Disease Classifier - Test")
    print("=" * 80)
    
    # Check if model exists
    if not BEST_MODEL_PATH.exists():
        print(f"\n❌ Model checkpoint not found: {BEST_MODEL_PATH}")
        print("Please train the model first (see TASK3_GUIDE.md)")
        sys.exit(1)
    
    # Initialize classifier
    print("\n📦 Initializing classifier...")
    try:
        classifier = TomatoDiseaseClassifier()
        print("✅ Classifier initialized successfully!")
        
        print(f"\nModel: {MODEL_ARCHITECTURE}")
        print(f"Device: {classifier.device}")
        print(f"Number of classes: {NUM_CLASSES}")
        print(f"Classes: {', '.join(DISEASE_CLASSES)}")
        
        # Test with sample image if provided
        if len(sys.argv) > 1:
            test_image = sys.argv[1]
            print(f"\n🔍 Testing with image: {test_image}")
            
            result = classifier.predict_top_k(test_image)
            
            print("\n" + "=" * 80)
            print("PREDICTION RESULT")
            print("=" * 80)
            print(f"Predicted Class: {result['predicted_class']}")
            print(f"Vietnamese Name: {result['predicted_class_vi']}")
            print(f"English Name: {result['predicted_class_en']}")
            print(f"Confidence: {result['confidence']:.2f}%")
            print(f"Inference Time: {result['inference_time']:.3f}s")
            
            print(f"\nTop-{len(result['top_k_predictions'])} Predictions:")
            for i, pred in enumerate(result['top_k_predictions'], 1):
                print(f"  {i}. {pred['class_vi']} ({pred['class']}) - {pred['confidence']:.2f}%")
            
            print("=" * 80)
        else:
            print("\n💡 Usage: python classifier.py <image_path>")
            print("Example: python classifier.py test_image.jpg")
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)

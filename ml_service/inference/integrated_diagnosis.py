"""
Integrated diagnosis system combining detection and classification models.
Provides complete DrAid functionality:
- Detection + Classification
- Color-coded warnings (Green/Red)
- Triage/Priority scoring
- Heatmap generation
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Disease classes and severity weights
DISEASE_CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]

SEVERITY_WEIGHTS = {
    'Pneumothorax': 0.95,      # Rất nguy hiểm
    'Pneumonia': 0.90,
    'Mass': 0.90,
    'Edema': 0.85,
    'Nodule': 0.80,
    'Consolidation': 0.80,
    'Effusion': 0.75,
    'Infiltration': 0.75,
    'Atelectasis': 0.70,
    'Cardiomegaly': 0.70,
    'Fibrosis': 0.70,
    'Emphysema': 0.65,
    'Pleural_Thickening': 0.60,
    'Hernia': 0.50
}


class IntegratedDiagnosisSystem:
    """Complete diagnosis system with detection + classification."""
    
    def __init__(
        self,
        detection_model_path: str,
        classification_model_path: str,
        device: str = 'cuda'
    ):
        """
        Initialize the integrated system.
        
        Args:
            detection_model_path: Path to YOLOv8 weights
            classification_model_path: Path to classification model
            device: 'cuda' or 'cpu'
        """
        self.device = device
        
        # Load detection model (YOLO)
        logger.info(f"Loading detection model from {detection_model_path}")
        self.detection_model = YOLO(detection_model_path)
        
        # Load classification model
        logger.info(f"Loading classification model from {classification_model_path}")
        checkpoint = torch.load(classification_model_path, map_location=device)
        
        # Recreate model architecture
        from train_classification_model import ChestXrayClassifier
        self.classification_model = ChestXrayClassifier(
            num_classes=len(DISEASE_CLASSES),
            backbone=checkpoint.get('backbone', 'resnet50'),
            pretrained=False
        )
        self.classification_model.load_state_dict(checkpoint['model_state_dict'])
        self.classification_model.to(device)
        self.classification_model.eval()
        
        # Transform for classification
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info("✓ Models loaded successfully")
    
    def detect_regions(self, image: np.ndarray, conf_threshold: float = 0.25) -> List[Dict]:
        """
        Run detection model to find lung regions.
        
        Args:
            image: Input image (BGR)
            conf_threshold: Confidence threshold
            
        Returns:
            List of detection results
        """
        results = self.detection_model(image, conf=conf_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': conf,
                    'class': cls
                })
        
        return detections
    
    def classify_diseases(self, image: Image.Image) -> Dict[str, float]:
        """
        Run classification model to predict diseases.
        
        Args:
            image: PIL Image
            
        Returns:
            Dictionary of disease probabilities
        """
        # Transform image
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.classification_model(img_tensor)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        
        # Create disease dict
        disease_probs = {
            disease: float(prob)
            for disease, prob in zip(DISEASE_CLASSES, probs)
        }
        
        return disease_probs
    
    def calculate_priority_score(
        self,
        disease_probs: Dict[str, float],
        detections: List[Dict],
        threshold: float = 0.5
    ) -> float:
        """
        Calculate priority score for triage.
        
        Args:
            disease_probs: Disease probabilities
            detections: Detection results
            threshold: Probability threshold
            
        Returns:
            Priority score (0-1, higher = more urgent)
        """
        # Get detected diseases above threshold
        detected_diseases = {
            disease: prob
            for disease, prob in disease_probs.items()
            if prob >= threshold
        }
        
        if not detected_diseases:
            return 0.0  # No findings = low priority
        
        # Calculate weighted score
        max_confidence = max(detected_diseases.values())
        max_severity = max(
            SEVERITY_WEIGHTS.get(disease, 0.5)
            for disease in detected_diseases.keys()
        )
        num_findings = len(detected_diseases)
        num_detections = len(detections)
        
        # Priority formula
        priority = (
            max_confidence * 0.4 +
            max_severity * 0.3 +
            min(num_findings / 5.0, 1.0) * 0.2 +
            min(num_detections / 3.0, 1.0) * 0.1
        )
        
        return float(priority)
    
    def generate_heatmap(
        self,
        image: Image.Image,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate GradCAM heatmap.
        
        Args:
            image: PIL Image
            target_class: Target class index (None = max prediction)
            
        Returns:
            Heatmap as numpy array
        """
        # Transform image
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        img_tensor.requires_grad = True
        
        # Forward pass
        self.classification_model.eval()
        logits = self.classification_model(img_tensor)
        
        # Get target class
        if target_class is None:
            probs = torch.sigmoid(logits)
            target_class = probs.argmax().item()
        
        # Backward pass
        self.classification_model.zero_grad()
        logits[0, target_class].backward()
        
        # Get gradients and activations (simplified GradCAM)
        # Note: This is a simplified version. Full GradCAM requires hooks.
        gradients = img_tensor.grad.data
        
        # Create heatmap
        heatmap = gradients.abs().mean(dim=1).squeeze().cpu().numpy()
        heatmap = cv2.resize(heatmap, (image.width, image.height))
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap
    
    def diagnose(
        self,
        image_path: str,
        conf_threshold: float = 0.25,
        disease_threshold: float = 0.5,
        generate_heatmap: bool = True
    ) -> Dict:
        """
        Complete diagnosis pipeline.
        
        Args:
            image_path: Path to X-ray image
            conf_threshold: Detection confidence threshold
            disease_threshold: Disease probability threshold
            generate_heatmap: Whether to generate heatmap
            
        Returns:
            Complete diagnosis result
        """
        # Load image
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        
        # Step 1: Detection
        detections = self.detect_regions(image_bgr, conf_threshold)
        
        # Step 2: Classification
        disease_probs = self.classify_diseases(image_pil)
        
        # Step 3: Filter diseases above threshold
        detected_diseases = {
            disease: prob
            for disease, prob in disease_probs.items()
            if prob >= disease_threshold
        }
        
        # Step 4: Determine status
        is_normal = len(detected_diseases) == 0
        status_color = 'green' if is_normal else 'red'
        
        # Step 5: Calculate priority
        priority_score = self.calculate_priority_score(
            disease_probs,
            detections,
            disease_threshold
        )
        
        # Step 6: Generate heatmap (optional)
        heatmap = None
        if generate_heatmap and not is_normal:
            try:
                heatmap = self.generate_heatmap(image_pil)
            except Exception as e:
                logger.warning(f"Could not generate heatmap: {e}")
        
        # Compile result
        result = {
            'image_path': image_path,
            'status': 'normal' if is_normal else 'abnormal',
            'status_color': status_color,
            'detections': detections,
            'diseases': detected_diseases,
            'all_probabilities': disease_probs,
            'priority_score': priority_score,
            'priority_level': self._get_priority_level(priority_score),
            'heatmap': heatmap,
            'summary': self._generate_summary(detected_diseases, is_normal)
        }
        
        return result
    
    def _get_priority_level(self, score: float) -> str:
        """Convert priority score to level."""
        if score >= 0.8:
            return 'CRITICAL'
        elif score >= 0.6:
            return 'HIGH'
        elif score >= 0.4:
            return 'MEDIUM'
        elif score >= 0.2:
            return 'LOW'
        else:
            return 'ROUTINE'
    
    def _generate_summary(self, diseases: Dict[str, float], is_normal: bool) -> str:
        """Generate human-readable summary."""
        if is_normal:
            return "Ảnh X-quang bình thường. Không phát hiện dấu hiệu bất thường."
        
        # Sort by confidence
        sorted_diseases = sorted(diseases.items(), key=lambda x: x[1], reverse=True)
        
        summaries = []
        for disease, prob in sorted_diseases[:3]:  # Top 3
            percentage = int(prob * 100)
            summaries.append(f"Nghi ngờ {disease} {percentage}%")
        
        return " | ".join(summaries)
    
    def visualize_result(
        self,
        image_path: str,
        result: Dict,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Create annotated visualization.
        
        Args:
            image_path: Original image path
            result: Diagnosis result
            output_path: Optional path to save
            
        Returns:
            Annotated image
        """
        # Load image
        image = cv2.imread(image_path)
        h, w = image.shape[:2]
        
        # Draw detections
        for det in result['detections']:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Color based on status
            color = (0, 255, 0) if result['status'] == 'normal' else (0, 0, 255)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image,
                f"{conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )
        
        # Add heatmap overlay if available
        if result.get('heatmap') is not None:
            heatmap = result['heatmap']
            heatmap_colored = cv2.applyColorMap(
                (heatmap * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            image = cv2.addWeighted(image, 0.7, heatmap_colored, 0.3, 0)
        
        # Add text overlay
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (w - 10, 150), (0, 0, 0), -1)
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        
        # Status
        status_text = f"Status: {result['status'].upper()}"
        color = (0, 255, 0) if result['status'] == 'normal' else (0, 0, 255)
        cv2.putText(image, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Priority
        priority_text = f"Priority: {result['priority_level']} ({result['priority_score']:.2f})"
        cv2.putText(image, priority_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Summary
        summary = result['summary']
        cv2.putText(image, summary[:60], (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if len(summary) > 60:
            cv2.putText(image, summary[60:120], (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Save if requested
        if output_path:
            cv2.imwrite(output_path, image)
            logger.info(f"Saved visualization to {output_path}")
        
        return image


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Integrated chest X-ray diagnosis')
    parser.add_argument('--detection-model', type=str, required=True,
                       help='Path to YOLOv8 detection model')
    parser.add_argument('--classification-model', type=str, required=True,
                       help='Path to classification model')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to X-ray image')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save annotated image')
    parser.add_argument('--conf-threshold', type=float, default=0.25,
                       help='Detection confidence threshold')
    parser.add_argument('--disease-threshold', type=float, default=0.5,
                       help='Disease probability threshold')
    
    args = parser.parse_args()
    
    # Initialize system
    system = IntegratedDiagnosisSystem(
        detection_model_path=args.detection_model,
        classification_model_path=args.classification_model
    )
    
    # Diagnose
    result = system.diagnose(
        image_path=args.image,
        conf_threshold=args.conf_threshold,
        disease_threshold=args.disease_threshold
    )
    
    # Print result
    print("\n" + "=" * 60)
    print("DIAGNOSIS RESULT")
    print("=" * 60)
    print(f"Status: {result['status'].upper()} ({result['status_color']})")
    print(f"Priority: {result['priority_level']} (Score: {result['priority_score']:.3f})")
    print(f"\nDetections: {len(result['detections'])}")
    print(f"\nDiseases detected:")
    for disease, prob in result['diseases'].items():
        print(f"  - {disease}: {prob:.1%}")
    print(f"\nSummary: {result['summary']}")
    print("=" * 60)
    
    # Visualize
    if args.output:
        system.visualize_result(args.image, result, args.output)


if __name__ == "__main__":
    main()

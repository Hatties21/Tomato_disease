"""
Out-of-Distribution (OOD) Detection for Tomato Disease Classification

This module detects when an input image is likely NOT from the training distribution:
- Images that are not tomato leaves
- Diseases not in the 10 trained classes
- Poor quality images that shouldn't be classified

Methods:
1. Maximum Softmax Probability (MSP)
2. Entropy-based detection
3. Prediction consistency check
"""

import numpy as np
import math
from typing import Dict, List, Tuple


class OODDetector:
    """
    Out-of-Distribution detector for tomato disease classification
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        msp_threshold: float = 0.65,
        entropy_threshold: float = 0.65,
        strict_mode: bool = True
    ):
        """
        Initialize OOD detector
        
        Args:
            num_classes: Number of classes in the model
            msp_threshold: Maximum Softmax Probability threshold (lower = stricter)
            entropy_threshold: Normalized entropy threshold (lower = stricter)
            strict_mode: If True, use stricter thresholds for safety
        """
        self.num_classes = num_classes
        self.max_entropy = math.log(num_classes)
        
        # Adjust thresholds based on mode
        if strict_mode:
            self.msp_threshold = msp_threshold * 0.9  # More strict
            self.entropy_threshold = entropy_threshold * 0.85
        else:
            self.msp_threshold = msp_threshold
            self.entropy_threshold = entropy_threshold
    
    def calculate_entropy(self, probabilities: List[float]) -> float:
        """
        Calculate Shannon entropy of probability distribution
        
        Args:
            probabilities: List of class probabilities (should sum to 1.0)
            
        Returns:
            float: Normalized entropy (0.0 to 1.0)
                  0.0 = very confident (one class dominates)
                  1.0 = very uncertain (uniform distribution)
        """
        entropy = 0.0
        for p in probabilities:
            if p > 1e-10:  # Avoid log(0)
                entropy -= p * math.log(p)
        
        # Normalize to 0-1 range
        normalized_entropy = entropy / self.max_entropy
        return normalized_entropy
    
    def calculate_prediction_gap(self, probabilities: List[float]) -> float:
        """
        Calculate gap between top-2 predictions
        
        Args:
            probabilities: List of class probabilities (sorted descending)
            
        Returns:
            float: Gap between 1st and 2nd predictions (0.0 to 1.0)
                  Large gap = confident
                  Small gap = ambiguous
        """
        if len(probabilities) < 2:
            return 1.0
        
        sorted_probs = sorted(probabilities, reverse=True)
        gap = sorted_probs[0] - sorted_probs[1]
        return gap
    
    def detect(
        self,
        probabilities: List[float],
        top_k_predictions: List[Dict] = None
    ) -> Dict:
        """
        Detect if input is out-of-distribution
        
        Args:
            probabilities: List of class probabilities from model
            top_k_predictions: Optional list of top-K predictions with metadata
            
        Returns:
            dict: Detection result with structure:
                {
                    "is_ood": bool,
                    "confidence_level": str,  # "VERY_LOW", "LOW", "MEDIUM", "HIGH"
                    "ood_score": float,  # 0.0 (in-distribution) to 1.0 (out-of-distribution)
                    "reasons": List[str],
                    "warnings": List[Dict],
                    "action": str,  # "REJECT", "WARNING", "ACCEPT"
                    "metrics": Dict
                }
        """
        # Calculate metrics
        max_prob = max(probabilities)
        entropy = self.calculate_entropy(probabilities)
        pred_gap = self.calculate_prediction_gap(probabilities)
        
        # Initialize result
        result = {
            "is_ood": False,
            "confidence_level": "HIGH",
            "ood_score": 0.0,
            "reasons": [],
            "warnings": [],
            "action": "ACCEPT",
            "metrics": {
                "max_probability": round(max_prob, 4),
                "entropy": round(entropy, 4),
                "prediction_gap": round(pred_gap, 4),
                "msp_threshold": self.msp_threshold,
                "entropy_threshold": self.entropy_threshold
            }
        }
        
        # Detection logic
        ood_indicators = 0
        
        # Check 1: Maximum Softmax Probability (MSP)
        if max_prob < self.msp_threshold:
            ood_indicators += 1
            result["reasons"].append(
                f"Xác suất tối đa thấp ({max_prob:.1%} < {self.msp_threshold:.1%})"
            )
        
        # Check 2: High Entropy (model confused)
        if entropy > self.entropy_threshold:
            ood_indicators += 1
            result["reasons"].append(
                f"Entropy cao ({entropy:.2f} > {self.entropy_threshold:.2f}) - model không chắc chắn"
            )
        
        # Check 3: Small prediction gap (ambiguous)
        if pred_gap < 0.15:
            ood_indicators += 1
            result["reasons"].append(
                f"Khoảng cách dự đoán nhỏ ({pred_gap:.1%}) - kết quả mơ hồ"
            )
        
        # Calculate OOD score (0.0 to 1.0)
        # Higher score = more likely OOD
        ood_score = 0.0
        ood_score += (1.0 - max_prob) * 0.4  # 40% weight
        ood_score += entropy * 0.4  # 40% weight
        ood_score += (1.0 - pred_gap) * 0.2  # 20% weight
        result["ood_score"] = round(ood_score, 4)
        
        # Decision logic based on indicators
        if ood_indicators >= 3:
            # CRITICAL: All indicators suggest OOD
            result["is_ood"] = True
            result["confidence_level"] = "VERY_LOW"
            result["action"] = "REJECT"
            result["warnings"].append({
                "level": "CRITICAL",
                "type": "OUT_OF_DISTRIBUTION",
                "message": "⛔ KHÔNG THỂ CHẨN ĐOÁN",
                "details": "Ảnh này có thể KHÔNG phải lá cà chua hoặc là bệnh không có trong hệ thống (10 loại bệnh đã train).",
                "suggestion": "Vui lòng:\n• Kiểm tra lại ảnh có phải lá cà chua không\n• Chụp ảnh rõ hơn\n• Hoặc tham khảo chuyên gia nếu đây là bệnh lạ"
            })
        
        elif ood_indicators >= 2:
            # WARNING: Multiple indicators suggest possible OOD
            result["is_ood"] = True
            result["confidence_level"] = "LOW"
            result["action"] = "WARNING"
            result["warnings"].append({
                "level": "HIGH",
                "type": "UNCERTAIN",
                "message": "⚠️ ĐỘ TIN CẬY THẤP",
                "details": "Model không đủ chắc chắn để đưa ra chẩn đoán chính xác.",
                "suggestion": "Khuyến nghị:\n• Chụp ảnh khác rõ hơn\n• Chụp từ nhiều góc độ\n• Tham khảo thêm ý kiến chuyên gia"
            })
        
        elif ood_indicators == 1:
            # CAUTION: One indicator suggests caution
            result["confidence_level"] = "MEDIUM"
            result["action"] = "ACCEPT"
            result["warnings"].append({
                "level": "MEDIUM",
                "type": "CAUTION",
                "message": "⚠️ LƯU Ý",
                "details": "Kết quả có thể không hoàn toàn chính xác.",
                "suggestion": "Nên:\n• Xem xét cả top 2-3 dự đoán\n• Chụp thêm ảnh để xác nhận\n• Theo dõi triệu chứng thực tế"
            })
        
        else:
            # GOOD: No indicators, likely in-distribution
            result["confidence_level"] = "HIGH"
            result["action"] = "ACCEPT"
        
        # Add top-K analysis if provided
        if top_k_predictions and len(top_k_predictions) >= 2:
            top1 = top_k_predictions[0]
            top2 = top_k_predictions[1]
            
            if top2["confidence"] > 20:  # Second prediction > 20%
                result["warnings"].append({
                    "level": "MEDIUM",
                    "type": "AMBIGUOUS",
                    "message": "🤔 KẾT QUẢ MƠ HỒ",
                    "details": f"Cũng có thể là {top2['class_vi']} ({top2['confidence']:.1f}%)",
                    "suggestion": f"Xem xét cả 2 khả năng:\n• {top1['class_vi']} ({top1['confidence']:.1f}%)\n• {top2['class_vi']} ({top2['confidence']:.1f}%)"
                })
        
        return result
    
    def get_confidence_adjustment(self, ood_result: Dict) -> float:
        """
        Get confidence adjustment factor based on OOD detection
        
        Args:
            ood_result: Result from detect() method
            
        Returns:
            float: Adjustment factor (0.0 to 1.0)
                  Multiply original confidence by this factor
        """
        if ood_result["action"] == "REJECT":
            return 0.3  # Reduce to 30%
        elif ood_result["action"] == "WARNING":
            return 0.6  # Reduce to 60%
        elif ood_result["confidence_level"] == "MEDIUM":
            return 0.85  # Reduce to 85%
        else:
            return 1.0  # No adjustment


# ============================================================================
# Convenience Functions
# ============================================================================

def detect_ood(
    probabilities: List[float],
    top_k_predictions: List[Dict] = None,
    strict_mode: bool = True
) -> Dict:
    """
    Convenience function for OOD detection
    
    Args:
        probabilities: List of class probabilities
        top_k_predictions: Optional top-K predictions
        strict_mode: Use strict thresholds (recommended for production)
        
    Returns:
        dict: OOD detection result
    """
    detector = OODDetector(strict_mode=strict_mode)
    return detector.detect(probabilities, top_k_predictions)


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("OOD Detector - Test Cases")
    print("=" * 80)
    
    # Test Case 1: Clear in-distribution (confident prediction)
    print("\n📊 Test Case 1: Clear In-Distribution")
    probs1 = [0.92, 0.04, 0.02, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0]
    result1 = detect_ood(probs1)
    print(f"OOD: {result1['is_ood']}")
    print(f"Confidence Level: {result1['confidence_level']}")
    print(f"Action: {result1['action']}")
    print(f"OOD Score: {result1['ood_score']}")
    
    # Test Case 2: Likely out-of-distribution (low confidence, high entropy)
    print("\n📊 Test Case 2: Likely Out-of-Distribution")
    probs2 = [0.35, 0.30, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01, 0.0, 0.0]
    result2 = detect_ood(probs2)
    print(f"OOD: {result2['is_ood']}")
    print(f"Confidence Level: {result2['confidence_level']}")
    print(f"Action: {result2['action']}")
    print(f"OOD Score: {result2['ood_score']}")
    print(f"Reasons: {result2['reasons']}")
    if result2['warnings']:
        print(f"Warning: {result2['warnings'][0]['message']}")
    
    # Test Case 3: Ambiguous (close predictions)
    print("\n📊 Test Case 3: Ambiguous Predictions")
    probs3 = [0.48, 0.42, 0.05, 0.03, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0]
    result3 = detect_ood(probs3)
    print(f"OOD: {result3['is_ood']}")
    print(f"Confidence Level: {result3['confidence_level']}")
    print(f"Action: {result3['action']}")
    print(f"OOD Score: {result3['ood_score']}")
    
    print("\n" + "=" * 80)
    print("✅ OOD Detector module loaded successfully!")
    print("=" * 80)

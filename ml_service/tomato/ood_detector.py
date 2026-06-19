"""
Out-of-distribution detection for tomato disease classification.

Flags images that are likely not tomato leaves, contain unsupported diseases,
or produce ambiguous model probabilities.
"""

import math
from typing import Dict, List


class OODDetector:
    """Probability-based out-of-distribution detector."""

    def __init__(
        self,
        num_classes: int = 10,
        msp_threshold: float = 0.65,
        entropy_threshold: float = 0.65,
        strict_mode: bool = True,
    ):
        self.num_classes = num_classes
        self.max_entropy = math.log(num_classes)

        if strict_mode:
            self.msp_threshold = msp_threshold * 0.9
            self.entropy_threshold = entropy_threshold * 0.85
        else:
            self.msp_threshold = msp_threshold
            self.entropy_threshold = entropy_threshold

    def calculate_entropy(self, probabilities: List[float]) -> float:
        entropy = 0.0
        for probability in probabilities:
            if probability > 1e-10:
                entropy -= probability * math.log(probability)
        return entropy / self.max_entropy

    def calculate_prediction_gap(self, probabilities: List[float]) -> float:
        if len(probabilities) < 2:
            return 1.0

        sorted_probs = sorted(probabilities, reverse=True)
        return sorted_probs[0] - sorted_probs[1]

    def detect(
        self,
        probabilities: List[float],
        top_k_predictions: List[Dict] = None,
    ) -> Dict:
        max_prob = max(probabilities)
        entropy = self.calculate_entropy(probabilities)
        pred_gap = self.calculate_prediction_gap(probabilities)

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
                "entropy_threshold": self.entropy_threshold,
            },
        }

        ood_indicators = 0

        if max_prob < self.msp_threshold:
            ood_indicators += 1
            result["reasons"].append(
                f"Xác suất tối đa thấp ({max_prob:.1%} < {self.msp_threshold:.1%})"
            )

        if entropy > self.entropy_threshold:
            ood_indicators += 1
            result["reasons"].append(
                f"Entropy cao ({entropy:.2f} > {self.entropy_threshold:.2f}); "
                "model chưa đủ chắc chắn"
            )

        if pred_gap < 0.15:
            ood_indicators += 1
            result["reasons"].append(
                f"Khoảng cách giữa hai dự đoán cao nhất nhỏ ({pred_gap:.1%})"
            )

        ood_score = 0.0
        ood_score += (1.0 - max_prob) * 0.4
        ood_score += entropy * 0.4
        ood_score += (1.0 - pred_gap) * 0.2
        result["ood_score"] = round(ood_score, 4)

        if ood_indicators >= 3:
            result["is_ood"] = True
            result["confidence_level"] = "VERY_LOW"
            result["action"] = "REJECT"
            result["warnings"].append({
                "level": "CRITICAL",
                "type": "OUT_OF_DISTRIBUTION",
                "message": "Không thể chẩn đoán đáng tin cậy",
                "details": (
                    "Ảnh có thể không phải lá cà chua hoặc là bệnh không nằm "
                    "trong 10 lớp hệ thống hỗ trợ."
                ),
                "suggestion": (
                    "Kiểm tra lại ảnh có phải lá cà chua không, chụp ảnh rõ hơn, "
                    "hoặc tham khảo chuyên gia nông nghiệp nếu triệu chứng lạ."
                ),
            })
        elif ood_indicators >= 2:
            result["is_ood"] = True
            result["confidence_level"] = "LOW"
            result["action"] = "WARNING"
            result["warnings"].append({
                "level": "HIGH",
                "type": "UNCERTAIN",
                "message": "Độ tin cậy thấp",
                "details": "Model chưa đủ chắc chắn để đưa ra kết quả chính xác.",
                "suggestion": (
                    "Nên chụp ảnh khác rõ hơn, chụp từ nhiều góc, và đối chiếu "
                    "với biểu hiện thực tế trên cây."
                ),
            })
        elif ood_indicators == 1:
            result["confidence_level"] = "MEDIUM"
            result["action"] = "ACCEPT"
            result["warnings"].append({
                "level": "MEDIUM",
                "type": "CAUTION",
                "message": "Lưu ý",
                "details": "Kết quả có thể chưa hoàn toàn chính xác.",
                "suggestion": (
                    "Nên xem top 2-3 dự đoán, chụp thêm ảnh để xác nhận, "
                    "và theo dõi triệu chứng thực tế."
                ),
            })

        if top_k_predictions and len(top_k_predictions) >= 2:
            top1 = top_k_predictions[0]
            top2 = top_k_predictions[1]

            if top2["confidence"] > 20:
                result["warnings"].append({
                    "level": "MEDIUM",
                    "type": "AMBIGUOUS",
                    "message": "Kết quả mơ hồ",
                    "details": f"Cũng có thể là {top2['class_vi']} ({top2['confidence']:.1f}%)",
                    "suggestion": (
                        f"Xem xét cả 2 khả năng: {top1['class_vi']} "
                        f"({top1['confidence']:.1f}%) và {top2['class_vi']} "
                        f"({top2['confidence']:.1f}%)."
                    ),
                })

        return result

    def get_confidence_adjustment(self, ood_result: Dict) -> float:
        if ood_result["action"] == "REJECT":
            return 0.3
        if ood_result["action"] == "WARNING":
            return 0.6
        if ood_result["confidence_level"] == "MEDIUM":
            return 0.85
        return 1.0


def detect_ood(
    probabilities: List[float],
    top_k_predictions: List[Dict] = None,
    strict_mode: bool = True,
) -> Dict:
    """Convenience function for OOD detection."""
    detector = OODDetector(strict_mode=strict_mode)
    return detector.detect(probabilities, top_k_predictions)


if __name__ == "__main__":
    print("=" * 80)
    print("OOD Detector - Test Cases")
    print("=" * 80)

    examples = [
        ("Clear In-Distribution", [0.92, 0.04, 0.02, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("Likely Out-of-Distribution", [0.35, 0.30, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01, 0.0, 0.0]),
        ("Ambiguous Predictions", [0.48, 0.42, 0.05, 0.03, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0]),
    ]

    for label, probs in examples:
        output = detect_ood(probs)
        print(f"\n{label}")
        print(f"OOD: {output['is_ood']}")
        print(f"Confidence Level: {output['confidence_level']}")
        print(f"Action: {output['action']}")
        print(f"OOD Score: {output['ood_score']}")

    print("\n" + "=" * 80)
    print("OOD Detector module loaded successfully.")
    print("=" * 80)

"""
Image quality checker for tomato disease detection.

The classifier can still run on imperfect images, but low-quality inputs are
flagged so the API can reduce confidence or return user-facing guidance.
"""

from typing import Dict, Tuple

import cv2
import numpy as np


class ImageQualityChecker:
    """Check blur, brightness, contrast, and color distribution."""

    def __init__(
        self,
        blur_threshold: float = 100.0,
        brightness_range: Tuple[float, float] = (40, 220),
        contrast_threshold: float = 30.0,
        strict_mode: bool = True,
    ):
        if strict_mode:
            self.blur_threshold = blur_threshold * 1.2
            self.brightness_range = (
                brightness_range[0] + 10,
                brightness_range[1] - 10,
            )
            self.contrast_threshold = contrast_threshold * 1.1
        else:
            self.blur_threshold = blur_threshold
            self.brightness_range = brightness_range
            self.contrast_threshold = contrast_threshold

    def detect_blur(self, image: np.ndarray) -> Dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        if blur_score >= self.blur_threshold * 1.5:
            quality = "SHARP"
            is_blurry = False
        elif blur_score >= self.blur_threshold:
            quality = "ACCEPTABLE"
            is_blurry = False
        elif blur_score >= self.blur_threshold * 0.5:
            quality = "BLURRY"
            is_blurry = True
        else:
            quality = "VERY_BLURRY"
            is_blurry = True

        return {
            "is_blurry": is_blurry,
            "blur_score": round(blur_score, 2),
            "threshold": self.blur_threshold,
            "quality": quality,
        }

    def check_brightness(self, image: np.ndarray) -> Dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        brightness = np.mean(gray)
        min_bright, max_bright = self.brightness_range

        if brightness < min_bright:
            quality = "TOO_DARK"
            is_acceptable = False
        elif brightness > max_bright:
            quality = "TOO_BRIGHT"
            is_acceptable = False
        else:
            quality = "ACCEPTABLE"
            is_acceptable = True

        return {
            "is_acceptable": is_acceptable,
            "brightness": round(brightness, 2),
            "range": self.brightness_range,
            "quality": quality,
        }

    def check_contrast(self, image: np.ndarray) -> Dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        contrast = np.std(gray)

        if contrast < self.contrast_threshold * 0.7:
            quality = "LOW"
            is_acceptable = False
        elif contrast < self.contrast_threshold:
            quality = "ACCEPTABLE"
            is_acceptable = True
        else:
            quality = "HIGH"
            is_acceptable = True

        return {
            "is_acceptable": is_acceptable,
            "contrast": round(contrast, 2),
            "threshold": self.contrast_threshold,
            "quality": quality,
        }

    def check_color_distribution(self, image: np.ndarray) -> Dict:
        if len(image.shape) != 3:
            return {
                "is_color": False,
                "color_variance": 0.0,
                "quality": "GRAYSCALE",
            }

        channel_means = [np.mean(image[:, :, idx]) for idx in range(3)]
        color_variance = np.std(channel_means)

        if color_variance < 5:
            quality = "GRAYSCALE"
            is_color = False
        elif color_variance < 15:
            quality = "LOW_COLOR"
            is_color = True
        else:
            quality = "GOOD_COLOR"
            is_color = True

        return {
            "is_color": is_color,
            "color_variance": round(color_variance, 2),
            "quality": quality,
        }

    def check_quality(self, image_path: str) -> Dict:
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError("Cannot read image")
        except Exception as exc:
            return {
                "overall_quality": "UNACCEPTABLE",
                "is_acceptable": False,
                "quality_score": 0.0,
                "issues": [f"Cannot load image: {exc}"],
                "warnings": [{
                    "level": "CRITICAL",
                    "type": "LOAD_IMAGE",
                    "message": "Không thể đọc file ảnh",
                    "details": str(exc),
                    "suggestion": "Vui lòng tải lại ảnh JPG/PNG hợp lệ.",
                }],
                "metrics": {},
                "action": "REJECT",
            }

        blur_result = self.detect_blur(image)
        brightness_result = self.check_brightness(image)
        contrast_result = self.check_contrast(image)
        color_result = self.check_color_distribution(image)

        issues = []
        warnings = []
        quality_scores = []

        if blur_result["is_blurry"]:
            issues.append(f"Ảnh bị mờ (blur score: {blur_result['blur_score']})")
            warnings.append({
                "level": "HIGH" if blur_result["quality"] == "VERY_BLURRY" else "MEDIUM",
                "type": "BLUR",
                "message": "Ảnh bị mờ",
                "details": f"Độ nét: {blur_result['quality']}",
                "suggestion": (
                    "Vui lòng chụp lại ảnh rõ hơn: giữ máy chắc, lấy nét vào lá, "
                    "và chụp trong điều kiện đủ sáng."
                ),
            })
            quality_scores.append(0.3 if blur_result["quality"] == "VERY_BLURRY" else 0.6)
        else:
            quality_scores.append(1.0)

        if not brightness_result["is_acceptable"]:
            issues.append(f"Độ sáng không phù hợp ({brightness_result['quality']})")
            warnings.append({
                "level": "MEDIUM",
                "type": "BRIGHTNESS",
                "message": "Ánh sáng không tốt",
                "details": f"Độ sáng: {brightness_result['quality']}",
                "suggestion": (
                    "Nên chụp ngoài trời có ánh sáng tự nhiên, tránh ngược sáng, "
                    "không chụp quá tối hoặc quá sáng."
                ),
            })
            quality_scores.append(0.5)
        else:
            quality_scores.append(1.0)

        if not contrast_result["is_acceptable"]:
            issues.append(f"Độ tương phản thấp (contrast: {contrast_result['contrast']})")
            warnings.append({
                "level": "LOW",
                "type": "CONTRAST",
                "message": "Độ tương phản thấp",
                "details": f"Contrast: {contrast_result['quality']}",
                "suggestion": "Chụp với nền tương phản hơn và ánh sáng đều.",
            })
            quality_scores.append(0.7)
        else:
            quality_scores.append(1.0)

        if not color_result["is_color"]:
            issues.append("Ảnh không có màu hoặc màu kém")
            warnings.append({
                "level": "LOW",
                "type": "COLOR",
                "message": "Chất lượng màu kém",
                "details": f"Color: {color_result['quality']}",
                "suggestion": "Đảm bảo ảnh có màu sắc tự nhiên của lá.",
            })
            quality_scores.append(0.8)
        else:
            quality_scores.append(1.0)

        quality_score = float(np.mean(quality_scores))

        if quality_score >= 0.9:
            overall_quality = "EXCELLENT"
            is_acceptable = True
            action = "ACCEPT"
        elif quality_score >= 0.75:
            overall_quality = "GOOD"
            is_acceptable = True
            action = "ACCEPT"
        elif quality_score >= 0.6:
            overall_quality = "FAIR"
            is_acceptable = True
            action = "WARNING"
        elif quality_score >= 0.4:
            overall_quality = "POOR"
            is_acceptable = False
            action = "WARNING"
        else:
            overall_quality = "UNACCEPTABLE"
            is_acceptable = False
            action = "REJECT"

        return {
            "overall_quality": overall_quality,
            "is_acceptable": is_acceptable,
            "quality_score": round(quality_score, 3),
            "issues": issues,
            "warnings": warnings,
            "metrics": {
                "blur": blur_result,
                "brightness": brightness_result,
                "contrast": contrast_result,
                "color": color_result,
            },
            "action": action,
        }


def check_image_quality(image_path: str, strict_mode: bool = True) -> Dict:
    """Convenience function for image quality check."""
    checker = ImageQualityChecker(strict_mode=strict_mode)
    return checker.check_quality(image_path)


if __name__ == "__main__":
    import sys

    print("=" * 80)
    print("Image Quality Checker - Test")
    print("=" * 80)

    if len(sys.argv) > 1:
        result = check_image_quality(sys.argv[1])
        print(f"\nOverall Quality: {result['overall_quality']}")
        print(f"Quality Score: {result['quality_score']:.2%}")
        print(f"Acceptable: {result['is_acceptable']}")
        print(f"Action: {result['action']}")
        for issue in result["issues"]:
            print(f"  - {issue}")
    else:
        print("\nUsage: python image_quality_checker.py <image_path>")

    print("\n" + "=" * 80)
    print("Image Quality Checker module loaded successfully.")
    print("=" * 80)

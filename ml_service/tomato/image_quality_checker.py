"""
Image Quality Checker for Tomato Disease Detection

This module checks image quality before classification:
- Blur detection (Laplacian variance)
- Brightness check
- Contrast check
- Color distribution analysis

Poor quality images should be rejected or flagged with warnings.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, Tuple


class ImageQualityChecker:
    """
    Check image quality for tomato disease classification
    """
    
    def __init__(
        self,
        blur_threshold: float = 100.0,
        brightness_range: Tuple[float, float] = (40, 220),
        contrast_threshold: float = 30.0,
        strict_mode: bool = True
    ):
        """
        Initialize quality checker
        
        Args:
            blur_threshold: Laplacian variance threshold (lower = more blurry)
            brightness_range: Acceptable brightness range (min, max)
            contrast_threshold: Minimum acceptable contrast (std dev)
            strict_mode: Use stricter thresholds
        """
        if strict_mode:
            self.blur_threshold = blur_threshold * 1.2  # More strict
            self.brightness_range = (
                brightness_range[0] + 10,
                brightness_range[1] - 10
            )
            self.contrast_threshold = contrast_threshold * 1.1
        else:
            self.blur_threshold = blur_threshold
            self.brightness_range = brightness_range
            self.contrast_threshold = contrast_threshold
    
    def detect_blur(self, image: np.ndarray) -> Dict:
        """
        Detect image blur using Laplacian variance
        
        Args:
            image: Image as numpy array (BGR or RGB)
            
        Returns:
            dict: Blur detection result
                {
                    "is_blurry": bool,
                    "blur_score": float,
                    "threshold": float,
                    "quality": str  # "SHARP", "ACCEPTABLE", "BLURRY", "VERY_BLURRY"
                }
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = laplacian.var()
        
        # Determine quality level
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
            "quality": quality
        }
    
    def check_brightness(self, image: np.ndarray) -> Dict:
        """
        Check image brightness
        
        Args:
            image: Image as numpy array (BGR or RGB)
            
        Returns:
            dict: Brightness check result
                {
                    "is_acceptable": bool,
                    "brightness": float,
                    "range": Tuple[float, float],
                    "quality": str  # "TOO_DARK", "ACCEPTABLE", "TOO_BRIGHT"
                }
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate mean brightness
        brightness = np.mean(gray)
        
        # Determine quality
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
            "quality": quality
        }
    
    def check_contrast(self, image: np.ndarray) -> Dict:
        """
        Check image contrast
        
        Args:
            image: Image as numpy array (BGR or RGB)
            
        Returns:
            dict: Contrast check result
                {
                    "is_acceptable": bool,
                    "contrast": float,
                    "threshold": float,
                    "quality": str  # "LOW", "ACCEPTABLE", "HIGH"
                }
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate contrast (standard deviation)
        contrast = np.std(gray)
        
        # Determine quality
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
            "quality": quality
        }
    
    def check_color_distribution(self, image: np.ndarray) -> Dict:
        """
        Check if image has reasonable color distribution (for detecting grayscale/monochrome)
        
        Args:
            image: Image as numpy array (BGR or RGB)
            
        Returns:
            dict: Color distribution result
                {
                    "is_color": bool,
                    "color_variance": float,
                    "quality": str  # "GRAYSCALE", "LOW_COLOR", "GOOD_COLOR"
                }
        """
        if len(image.shape) != 3:
            return {
                "is_color": False,
                "color_variance": 0.0,
                "quality": "GRAYSCALE"
            }
        
        # Calculate variance across color channels
        channel_means = [np.mean(image[:, :, i]) for i in range(3)]
        color_variance = np.std(channel_means)
        
        # Determine quality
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
            "quality": quality
        }
    
    def check_quality(self, image_path: str) -> Dict:
        """
        Comprehensive image quality check
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict: Quality check result
                {
                    "overall_quality": str,  # "EXCELLENT", "GOOD", "FAIR", "POOR", "UNACCEPTABLE"
                    "is_acceptable": bool,
                    "quality_score": float,  # 0.0 to 1.0
                    "issues": List[str],
                    "warnings": List[Dict],
                    "metrics": Dict,
                    "action": str  # "ACCEPT", "WARNING", "REJECT"
                }
        """
        # Load image
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError("Cannot read image")
        except Exception as e:
            return {
                "overall_quality": "UNACCEPTABLE",
                "is_acceptable": False,
                "quality_score": 0.0,
                "issues": [f"Cannot load image: {str(e)}"],
                "warnings": [{
                    "level": "CRITICAL",
                    "message": "Không thể đọc file ảnh",
                    "details": str(e)
                }],
                "metrics": {},
                "action": "REJECT"
            }
        
        # Run all checks
        blur_result = self.detect_blur(image)
        brightness_result = self.check_brightness(image)
        contrast_result = self.check_contrast(image)
        color_result = self.check_color_distribution(image)
        
        # Collect issues
        issues = []
        warnings = []
        quality_scores = []
        
        # Analyze blur
        if blur_result["is_blurry"]:
            issues.append(f"Ảnh bị mờ (blur score: {blur_result['blur_score']})")
            warnings.append({
                "level": "HIGH" if blur_result["quality"] == "VERY_BLURRY" else "MEDIUM",
                "type": "BLUR",
                "message": "📷 ẢNH BỊ MỜ",
                "details": f"Độ nét: {blur_result['quality']}",
                "suggestion": "Vui lòng chụp lại ảnh rõ hơn:\n• Giữ máy chắc chắn\n• Đảm bảo lấy nét đúng\n• Chụp trong điều kiện đủ sáng"
            })
            quality_scores.append(0.3 if blur_result["quality"] == "VERY_BLURRY" else 0.6)
        else:
            quality_scores.append(1.0)
        
        # Analyze brightness
        if not brightness_result["is_acceptable"]:
            issues.append(f"Độ sáng không phù hợp ({brightness_result['quality']})")
            warnings.append({
                "level": "MEDIUM",
                "type": "BRIGHTNESS",
                "message": "💡 ÁNH SÁNG KHÔNG TỐT",
                "details": f"Độ sáng: {brightness_result['quality']}",
                "suggestion": "Cải thiện ánh sáng:\n• Chụp ngoài trời có ánh sáng tự nhiên\n• Tránh chụp ngược sáng\n• Không chụp quá tối hoặc quá sáng"
            })
            quality_scores.append(0.5)
        else:
            quality_scores.append(1.0)
        
        # Analyze contrast
        if not contrast_result["is_acceptable"]:
            issues.append(f"Độ tương phản thấp (contrast: {contrast_result['contrast']})")
            warnings.append({
                "level": "LOW",
                "type": "CONTRAST",
                "message": "⚪ ĐỘ TƯƠNG PHẢN THẤP",
                "details": f"Contrast: {contrast_result['quality']}",
                "suggestion": "Cải thiện chất lượng ảnh:\n• Chụp với background tương phản\n• Đảm bảo ánh sáng đều"
            })
            quality_scores.append(0.7)
        else:
            quality_scores.append(1.0)
        
        # Analyze color
        if not color_result["is_color"]:
            issues.append("Ảnh không có màu hoặc màu kém")
            warnings.append({
                "level": "LOW",
                "type": "COLOR",
                "message": "🎨 CHẤT LƯỢNG MÀU KÉM",
                "details": f"Color: {color_result['quality']}",
                "suggestion": "Đảm bảo ảnh có màu sắc tốt"
            })
            quality_scores.append(0.8)
        else:
            quality_scores.append(1.0)
        
        # Calculate overall quality score
        quality_score = np.mean(quality_scores)
        
        # Determine overall quality and action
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
                "color": color_result
            },
            "action": action
        }


# ============================================================================
# Convenience Functions
# ============================================================================

def check_image_quality(image_path: str, strict_mode: bool = True) -> Dict:
    """
    Convenience function for image quality check
    
    Args:
        image_path: Path to image file
        strict_mode: Use strict thresholds (recommended)
        
    Returns:
        dict: Quality check result
    """
    checker = ImageQualityChecker(strict_mode=strict_mode)
    return checker.check_quality(image_path)


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("Image Quality Checker - Test")
    print("=" * 80)
    
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
        print(f"\n📸 Testing with: {test_image}")
        
        result = check_image_quality(test_image)
        
        print(f"\nOverall Quality: {result['overall_quality']}")
        print(f"Quality Score: {result['quality_score']:.2%}")
        print(f"Acceptable: {result['is_acceptable']}")
        print(f"Action: {result['action']}")
        
        if result['issues']:
            print(f"\n⚠️  Issues Found:")
            for issue in result['issues']:
                print(f"  • {issue}")
        
        if result['warnings']:
            print(f"\n📋 Warnings:")
            for warning in result['warnings']:
                print(f"  {warning['message']}: {warning['details']}")
        
        print(f"\n📊 Metrics:")
        print(f"  Blur: {result['metrics']['blur']['quality']} (score: {result['metrics']['blur']['blur_score']})")
        print(f"  Brightness: {result['metrics']['brightness']['quality']} ({result['metrics']['brightness']['brightness']})")
        print(f"  Contrast: {result['metrics']['contrast']['quality']} ({result['metrics']['contrast']['contrast']})")
        print(f"  Color: {result['metrics']['color']['quality']}")
    else:
        print("\n💡 Usage: python image_quality_checker.py <image_path>")
        print("Example: python image_quality_checker.py test_image.jpg")
    
    print("\n" + "=" * 80)
    print("✅ Image Quality Checker module loaded successfully!")
    print("=" * 80)

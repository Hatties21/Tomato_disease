"""
Symptom-Based Disease Analyzer

This module implements expert-system reasoning for tomato disease diagnosis.
Instead of relying purely on CNN classification, it analyzes visual symptoms
using domain knowledge about disease mechanisms.

Approach:
1. Extract visual features (color, texture, distribution)
2. Apply disease-specific rules
3. Score each disease based on symptom match
4. Combine with CNN prediction for final diagnosis
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple


class SymptomAnalyzer:
    """
    Expert system for analyzing disease symptoms
    
    Uses domain knowledge about disease mechanisms instead of
    pure statistical pattern matching.
    """
    
    def __init__(self):
        # Disease symptom profiles (expert knowledge)
        self.disease_profiles = {
            'Bacterial_Spot': {
                'color': ['dark_brown', 'black'],
                'shape': 'irregular_spots',
                'size': 'small_to_medium',
                'distribution': 'scattered',
                'texture': 'water_soaked',
                'edge': 'irregular',
                'halo': True,
                'location': 'anywhere',
                'mechanism': 'bacterial_infection'
            },
            'Early_Blight': {
                'color': ['brown', 'dark_brown'],
                'shape': 'circular_with_rings',
                'size': 'medium_to_large',
                'distribution': 'lower_leaves_first',
                'texture': 'concentric_rings',
                'edge': 'defined',
                'halo': False,
                'location': 'older_leaves',
                'mechanism': 'fungal_infection'
            },
            'Late_Blight': {
                'color': ['gray_green', 'brown', 'black'],
                'shape': 'irregular_large_patches',
                'size': 'large',
                'distribution': 'rapid_spread',
                'texture': 'water_soaked_then_dry',
                'edge': 'irregular',
                'halo': False,
                'location': 'leaf_tips_edges',
                'mechanism': 'oomycete_infection'
            },
            'Leaf_Mold': {
                'color': ['yellow_top', 'olive_green_bottom'],
                'shape': 'irregular_patches',
                'size': 'medium',
                'distribution': 'lower_surface',
                'texture': 'fuzzy_mold',
                'edge': 'diffuse',
                'halo': False,
                'location': 'lower_leaves',
                'mechanism': 'fungal_infection'
            },
            'Septoria_Leaf_Spot': {
                'color': ['gray_center', 'dark_border'],
                'shape': 'circular',
                'size': 'small',
                'distribution': 'numerous_spots',
                'texture': 'pycnidia_dots',
                'edge': 'defined_dark',
                'halo': False,
                'location': 'lower_leaves',
                'mechanism': 'fungal_infection'
            },
            'Spider_Mites': {
                'color': ['yellow', 'bronze', 'silver'],
                'shape': 'stippling',
                'size': 'tiny_dots',
                'distribution': 'uniform_scattered',
                'texture': 'silvery_sheen',
                'edge': 'no_defined_edge',
                'halo': False,
                'location': 'anywhere',
                'mechanism': 'insect_feeding'
            },
            'Target_Spot': {
                'color': ['brown'],
                'shape': 'concentric_rings',
                'size': 'small_to_medium',
                'distribution': 'scattered',
                'texture': 'target_pattern',
                'edge': 'defined',
                'halo': False,
                'location': 'anywhere',
                'mechanism': 'fungal_infection'
            },
            'Tomato_Mosaic_Virus': {
                'color': ['light_green', 'dark_green', 'yellow'],
                'shape': 'mosaic_pattern',
                'size': 'variable',
                'distribution': 'whole_leaf',
                'texture': 'mottled',
                'edge': 'no_defined_edge',
                'halo': False,
                'location': 'young_leaves',
                'mechanism': 'viral_infection'
            },
            'Yellow_Leaf_Curl_Virus': {
                'color': ['yellow', 'light_green'],
                'shape': 'leaf_curl',
                'size': 'whole_leaf',
                'distribution': 'whole_plant',
                'texture': 'curled_upward',
                'edge': 'no_spots',
                'halo': False,
                'location': 'young_leaves',
                'mechanism': 'viral_infection'
            },
            'Healthy': {
                'color': ['uniform_green'],
                'shape': 'no_lesions',
                'size': 'none',
                'distribution': 'none',
                'texture': 'smooth',
                'edge': 'none',
                'halo': False,
                'location': 'none',
                'mechanism': 'none'
            }
        }
    
    def analyze_image(self, image_path: str) -> Dict:
        """
        Analyze image for disease symptoms using computer vision
        
        Args:
            image_path: Path to leaf image
        
        Returns:
            Dict with extracted features
        """
        # Load image
        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Extract features
        features = {
            'color_distribution': self._analyze_colors(image_rgb),
            'texture_features': self._analyze_texture(image_rgb),
            'spot_characteristics': self._analyze_spots(image_rgb),
            'distribution_pattern': self._analyze_distribution(image_rgb),
            'size_statistics': self._analyze_sizes(image_rgb)
        }
        
        return features
    
    def _analyze_colors(self, image_rgb: np.ndarray) -> Dict:
        """Analyze color distribution in image"""
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        
        # Define color ranges
        color_ranges = {
            'yellow': ([20, 50, 50], [35, 255, 255]),
            'brown': ([10, 50, 20], [20, 255, 200]),
            'dark_brown': ([5, 50, 20], [15, 255, 100]),
            'green': ([35, 50, 50], [85, 255, 255]),
            'gray': ([0, 0, 50], [180, 50, 200]),
            'white': ([0, 0, 200], [180, 30, 255])
        }
        
        color_percentages = {}
        total_pixels = image_rgb.shape[0] * image_rgb.shape[1]
        
        for color_name, (lower, upper) in color_ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            percentage = (np.sum(mask > 0) / total_pixels) * 100
            color_percentages[color_name] = percentage
        
        return color_percentages
    
    def _analyze_texture(self, image_rgb: np.ndarray) -> Dict:
        """Analyze texture patterns"""
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        
        # Calculate texture metrics
        # 1. Standard deviation (roughness)
        std_dev = np.std(gray)
        
        # 2. Edge density (spots/lesions)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        
        # 3. Local variance (texture complexity)
        kernel_size = 15
        mean = cv2.blur(gray.astype(float), (kernel_size, kernel_size))
        sqr_mean = cv2.blur((gray.astype(float))**2, (kernel_size, kernel_size))
        variance = sqr_mean - mean**2
        avg_variance = np.mean(variance)
        
        return {
            'roughness': float(std_dev),
            'edge_density': float(edge_density),
            'texture_complexity': float(avg_variance),
            'has_stippling': edge_density > 0.1 and std_dev < 30,  # Spider mite pattern
            'has_large_lesions': edge_density > 0.05 and std_dev > 40  # Fungal lesions
        }
    
    def _analyze_spots(self, image_rgb: np.ndarray) -> Dict:
        """Analyze spot/lesion characteristics"""
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        
        # Threshold to find dark spots
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return {
                'num_spots': 0,
                'avg_spot_size': 0,
                'spot_circularity': 0,
                'spot_distribution': 'none'
            }
        
        # Analyze spot characteristics
        areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 10]
        
        if len(areas) == 0:
            return {
                'num_spots': 0,
                'avg_spot_size': 0,
                'spot_circularity': 0,
                'spot_distribution': 'none'
            }
        
        # Circularity (4π*area/perimeter²)
        circularities = []
        for c in contours:
            area = cv2.contourArea(c)
            if area > 10:
                perimeter = cv2.arcLength(c, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    circularities.append(circularity)
        
        return {
            'num_spots': len(areas),
            'avg_spot_size': float(np.mean(areas)),
            'spot_circularity': float(np.mean(circularities)) if circularities else 0,
            'spot_size_variance': float(np.std(areas))
        }
    
    def _analyze_distribution(self, image_rgb: np.ndarray) -> Dict:
        """Analyze spatial distribution of symptoms"""
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        
        # Divide image into quadrants
        quadrants = [
            gray[0:h//2, 0:w//2],      # top-left
            gray[0:h//2, w//2:w],      # top-right
            gray[h//2:h, 0:w//2],      # bottom-left
            gray[h//2:h, w//2:w]       # bottom-right
        ]
        
        # Calculate variance in each quadrant
        variances = [np.std(q) for q in quadrants]
        
        # Check if symptoms are uniform or localized
        variance_of_variances = np.std(variances)
        
        return {
            'is_uniform': variance_of_variances < 10,
            'is_localized': variance_of_variances > 20,
            'quadrant_variances': variances
        }
    
    def _analyze_sizes(self, image_rgb: np.ndarray) -> Dict:
        """Analyze size characteristics of lesions"""
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        
        # Find connected components
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        if num_labels <= 1:
            return {'has_tiny_dots': False, 'has_large_patches': False}
        
        # Analyze sizes
        areas = stats[1:, cv2.CC_STAT_AREA]  # Skip background
        
        return {
            'has_tiny_dots': np.sum(areas < 50) > 10,  # Many tiny dots (spider mite)
            'has_large_patches': np.any(areas > 1000),  # Large patches (late blight)
            'size_distribution': 'varied' if np.std(areas) > np.mean(areas) else 'uniform'
        }
    
    def score_diseases(self, features: Dict) -> Dict[str, float]:
        """
        Score each disease based on symptom match
        
        Uses expert rules to determine likelihood of each disease
        based on extracted visual features.
        
        Returns:
            Dict mapping disease names to confidence scores (0-100)
        """
        scores = {}
        
        for disease, profile in self.disease_profiles.items():
            score = 0.0
            max_score = 0.0
            
            # Rule 1: Color match
            max_score += 30
            color_dist = features['color_distribution']
            if disease == 'Spider_Mites':
                if color_dist['yellow'] > 10 or color_dist['brown'] > 5:
                    score += 30
            elif disease == 'Early_Blight':
                if color_dist['brown'] > 10 or color_dist['dark_brown'] > 5:
                    score += 30
            elif disease == 'Healthy':
                if color_dist['green'] > 60 and color_dist['brown'] < 5:
                    score += 30
            
            # Rule 2: Texture match
            max_score += 25
            texture = features['texture_features']
            if disease == 'Spider_Mites':
                if texture['has_stippling']:
                    score += 25
            elif disease in ['Early_Blight', 'Late_Blight', 'Septoria_Leaf_Spot']:
                if texture['has_large_lesions']:
                    score += 25
            
            # Rule 3: Spot characteristics
            max_score += 25
            spots = features['spot_characteristics']
            if disease == 'Spider_Mites':
                if spots['num_spots'] > 20 and spots['avg_spot_size'] < 100:
                    score += 25
            elif disease == 'Septoria_Leaf_Spot':
                if spots['spot_circularity'] > 0.7:  # Circular spots
                    score += 25
            
            # Rule 4: Size characteristics
            max_score += 20
            sizes = features['size_statistics']
            if disease == 'Spider_Mites':
                if sizes['has_tiny_dots']:
                    score += 20
            elif disease == 'Late_Blight':
                if sizes['has_large_patches']:
                    score += 20
            
            # Normalize to 0-100
            if max_score > 0:
                scores[disease] = (score / max_score) * 100
            else:
                scores[disease] = 0.0
        
        return scores
    
    def diagnose(self, image_path: str) -> Dict:
        """
        Full diagnosis using symptom analysis
        
        Args:
            image_path: Path to leaf image
        
        Returns:
            Dict with diagnosis results
        """
        # Extract features
        features = self.analyze_image(image_path)
        
        # Score diseases
        scores = self.score_diseases(features)
        
        # Get top prediction
        top_disease = max(scores.items(), key=lambda x: x[1])
        
        # Get top 3
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        
        return {
            'predicted_disease': top_disease[0],
            'confidence': top_disease[1],
            'top3': sorted_scores,
            'all_scores': scores,
            'extracted_features': features,
            'reasoning': self._explain_reasoning(top_disease[0], features)
        }
    
    def _explain_reasoning(self, disease: str, features: Dict) -> str:
        """Generate human-readable explanation of diagnosis"""
        explanations = []
        
        if disease == 'Spider_Mites':
            if features['texture_features']['has_stippling']:
                explanations.append("Phát hiện stippling pattern (chấm li ti) đặc trưng của nhện đỏ")
            if features['size_statistics']['has_tiny_dots']:
                explanations.append("Nhiều chấm cực nhỏ phân bố đều - dấu hiệu côn trùng chích hút")
            if features['color_distribution']['yellow'] > 10:
                explanations.append("Màu vàng/bạc trên lá - do nhện hút dịch tế bào")
        
        elif disease == 'Early_Blight':
            if features['texture_features']['has_large_lesions']:
                explanations.append("Phát hiện lesion lớn - đặc trưng bệnh nấm")
            if features['spot_characteristics']['spot_circularity'] > 0.6:
                explanations.append("Đốm tròn có vòng đồng tâm - dấu hiệu Early Blight")
        
        elif disease == 'Healthy':
            if features['color_distribution']['green'] > 60:
                explanations.append("Màu xanh đồng đều, không có đốm bệnh")
            if features['spot_characteristics']['num_spots'] < 5:
                explanations.append("Không phát hiện lesion hoặc đốm bệnh")
        
        return " | ".join(explanations) if explanations else "Chẩn đoán dựa trên tổng hợp các đặc trưng"


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\n💡 Usage: python symptom_analyzer.py <image_path>")
        print("Example: python symptom_analyzer.py test_image.jpg")
        sys.exit(0)
    
    image_path = sys.argv[1]
    
    print("=" * 80)
    print("Symptom-Based Disease Analysis")
    print("=" * 80)
    
    analyzer = SymptomAnalyzer()
    result = analyzer.diagnose(image_path)
    
    print(f"\n🔍 Predicted Disease: {result['predicted_disease']}")
    print(f"📊 Confidence: {result['confidence']:.1f}%")
    
    print(f"\n📋 Top 3 Predictions:")
    for i, (disease, score) in enumerate(result['top3'], 1):
        print(f"   {i}. {disease}: {score:.1f}%")
    
    print(f"\n💡 Reasoning:")
    print(f"   {result['reasoning']}")
    
    print("\n" + "=" * 80)

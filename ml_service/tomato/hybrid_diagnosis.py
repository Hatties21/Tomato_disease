"""
Hybrid Diagnosis System

Combines CNN classification with symptom-based expert system reasoning.

Approach:
1. CNN provides statistical pattern matching (what it "looks like")
2. Expert system provides mechanistic reasoning (what symptoms "mean")
3. Combine both for more reliable diagnosis
4. Provide transparency about confidence and reasoning

This addresses the shortcut learning problem where CNN learns
background/artifacts instead of actual disease features.
"""

from typing import Dict, List, Tuple
import numpy as np

from classifier import get_classifier, classify_image
from symptom_analyzer import SymptomAnalyzer


class HybridDiagnosisSystem:
    """
    Hybrid system combining CNN and expert reasoning
    
    Uses ensemble approach:
    - CNN: Pattern matching (fast, good for typical cases)
    - Expert System: Rule-based reasoning (robust, explainable)
    - Combination: Weighted voting based on confidence
    """
    
    def __init__(self, cnn_weight=0.6, expert_weight=0.4):
        """
        Initialize hybrid system
        
        Args:
            cnn_weight: Weight for CNN prediction (0-1)
            expert_weight: Weight for expert system (0-1)
        """
        self.cnn_weight = cnn_weight
        self.expert_weight = expert_weight
        
        # Load components
        self.classifier = get_classifier()
        self.symptom_analyzer = SymptomAnalyzer()
    
    def diagnose(self, image_path: str, return_details=True) -> Dict:
        """
        Perform hybrid diagnosis
        
        Args:
            image_path: Path to leaf image
            return_details: Whether to return detailed analysis
        
        Returns:
            Dict with diagnosis results and reasoning
        """
        # Step 1: CNN prediction
        cnn_result = classify_image(image_path, top_k=True)
        
        # Step 2: Expert system analysis
        expert_result = self.symptom_analyzer.diagnose(image_path)
        
        # Step 3: Combine predictions
        combined_scores = self._combine_predictions(
            cnn_result['all_probabilities'],
            expert_result['all_scores']
        )
        
        # Step 4: Get final prediction
        final_disease = max(combined_scores.items(), key=lambda x: x[1])[0]
        final_confidence = combined_scores[final_disease]
        
        # Step 5: Analyze agreement
        agreement_analysis = self._analyze_agreement(
            cnn_result['predicted_class'],
            expert_result['predicted_disease'],
            cnn_result['confidence'],
            expert_result['confidence']
        )
        
        # Step 6: Generate explanation
        explanation = self._generate_explanation(
            final_disease,
            cnn_result,
            expert_result,
            agreement_analysis
        )
        
        result = {
            'final_disease': final_disease,
            'final_confidence': final_confidence,
            'agreement_level': agreement_analysis['level'],
            'explanation': explanation,
            'reliability': agreement_analysis['reliability']
        }
        
        if return_details:
            result.update({
                'cnn_prediction': {
                    'disease': cnn_result['predicted_class'],
                    'confidence': cnn_result['confidence'],
                    'top3': cnn_result['top_k_predictions']
                },
                'expert_prediction': {
                    'disease': expert_result['predicted_disease'],
                    'confidence': expert_result['confidence'],
                    'top3': expert_result['top3'],
                    'reasoning': expert_result['reasoning']
                },
                'combined_scores': combined_scores,
                'features': expert_result['extracted_features']
            })
        
        return result
    
    def _combine_predictions(self, cnn_probs: Dict, expert_scores: Dict) -> Dict:
        """
        Combine CNN and expert system predictions
        
        Uses weighted average with confidence-based adjustment
        """
        combined = {}
        
        # Get all disease classes
        all_diseases = set(cnn_probs.keys()) | set(expert_scores.keys())
        
        for disease in all_diseases:
            cnn_score = cnn_probs.get(disease, 0.0)
            expert_score = expert_scores.get(disease, 0.0)
            
            # Weighted combination
            combined_score = (
                self.cnn_weight * cnn_score +
                self.expert_weight * expert_score
            )
            
            combined[disease] = combined_score
        
        return combined
    
    def _analyze_agreement(self, cnn_disease: str, expert_disease: str, 
                          cnn_conf: float, expert_conf: float) -> Dict:
        """
        Analyze agreement between CNN and expert system
        
        Returns:
            Dict with agreement level and reliability assessment
        """
        # Check if predictions agree
        predictions_agree = (cnn_disease == expert_disease)
        
        # Calculate confidence gap
        conf_gap = abs(cnn_conf - expert_conf)
        
        # Determine agreement level
        if predictions_agree:
            if conf_gap < 10:
                level = 'STRONG_AGREEMENT'
                reliability = 'HIGH'
            elif conf_gap < 25:
                level = 'MODERATE_AGREEMENT'
                reliability = 'MEDIUM_HIGH'
            else:
                level = 'WEAK_AGREEMENT'
                reliability = 'MEDIUM'
        else:
            if conf_gap < 15:
                level = 'MILD_DISAGREEMENT'
                reliability = 'MEDIUM'
            elif conf_gap < 30:
                level = 'MODERATE_DISAGREEMENT'
                reliability = 'MEDIUM_LOW'
            else:
                level = 'STRONG_DISAGREEMENT'
                reliability = 'LOW'
        
        return {
            'level': level,
            'reliability': reliability,
            'predictions_agree': predictions_agree,
            'confidence_gap': conf_gap
        }
    
    def _generate_explanation(self, final_disease: str, cnn_result: Dict,
                             expert_result: Dict, agreement: Dict) -> str:
        """
        Generate human-readable explanation of diagnosis
        """
        explanations = []
        
        # Agreement status
        if agreement['predictions_agree']:
            explanations.append(
                f"✅ CNN và Expert System đều chẩn đoán: {final_disease}"
            )
            explanations.append(
                f"   CNN: {cnn_result['confidence']:.1f}% | "
                f"Expert: {expert_result['confidence']:.1f}%"
            )
        else:
            explanations.append(
                f"⚠️ CNN và Expert System có kết quả khác nhau:"
            )
            explanations.append(
                f"   CNN: {cnn_result['predicted_class']} ({cnn_result['confidence']:.1f}%)"
            )
            explanations.append(
                f"   Expert: {expert_result['predicted_disease']} ({expert_result['confidence']:.1f}%)"
            )
            explanations.append(
                f"   Kết luận cuối: {final_disease} (kết hợp cả 2 phương pháp)"
            )
        
        # Expert reasoning
        if expert_result['reasoning']:
            explanations.append(f"\n💡 Phân tích triệu chứng:")
            explanations.append(f"   {expert_result['reasoning']}")
        
        # Reliability assessment
        reliability_msg = {
            'HIGH': '🟢 Độ tin cậy CAO - Cả 2 phương pháp đồng ý',
            'MEDIUM_HIGH': '🟢 Độ tin cậy KHÁ CAO - Có sự đồng thuận',
            'MEDIUM': '🟡 Độ tin cậy TRUNG BÌNH - Cần xem xét thêm',
            'MEDIUM_LOW': '🟡 Độ tin cậy HƠI THẤP - Nên kiểm tra lại',
            'LOW': '🔴 Độ tin cậy THẤP - Cần chuyên gia xác nhận'
        }
        
        explanations.append(f"\n{reliability_msg[agreement['reliability']]}")
        
        return "\n".join(explanations)
    
    def compare_methods(self, image_path: str) -> Dict:
        """
        Compare CNN vs Expert System vs Hybrid
        
        Useful for analysis and debugging
        """
        # Get all predictions
        cnn_result = classify_image(image_path, top_k=True)
        expert_result = self.symptom_analyzer.diagnose(image_path)
        hybrid_result = self.diagnose(image_path, return_details=True)
        
        return {
            'cnn': {
                'prediction': cnn_result['predicted_class'],
                'confidence': cnn_result['confidence'],
                'method': 'Statistical Pattern Matching'
            },
            'expert': {
                'prediction': expert_result['predicted_disease'],
                'confidence': expert_result['confidence'],
                'method': 'Rule-Based Symptom Analysis'
            },
            'hybrid': {
                'prediction': hybrid_result['final_disease'],
                'confidence': hybrid_result['final_confidence'],
                'method': 'Ensemble (CNN + Expert)'
            },
            'agreement': hybrid_result['agreement_level'],
            'reliability': hybrid_result['reliability']
        }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\n💡 Usage: python hybrid_diagnosis.py <image_path>")
        print("Example: python hybrid_diagnosis.py test_image.jpg")
        sys.exit(0)
    
    image_path = sys.argv[1]
    
    print("=" * 80)
    print("Hybrid Diagnosis System")
    print("=" * 80)
    
    # Initialize system
    system = HybridDiagnosisSystem()
    
    # Perform diagnosis
    result = system.diagnose(image_path, return_details=True)
    
    print(f"\n🎯 FINAL DIAGNOSIS")
    print("=" * 80)
    print(f"Disease: {result['final_disease']}")
    print(f"Confidence: {result['final_confidence']:.1f}%")
    print(f"Reliability: {result['reliability']}")
    print("=" * 80)
    
    print(f"\n📊 DETAILED ANALYSIS")
    print("=" * 80)
    print(result['explanation'])
    print("=" * 80)
    
    print(f"\n🔬 METHOD COMPARISON")
    print("=" * 80)
    comparison = system.compare_methods(image_path)
    
    for method_name, method_data in comparison.items():
        if method_name not in ['agreement', 'reliability']:
            print(f"\n{method_name.upper()}:")
            print(f"  Prediction: {method_data['prediction']}")
            print(f"  Confidence: {method_data['confidence']:.1f}%")
            print(f"  Method: {method_data['method']}")
    
    print("\n" + "=" * 80)
    print("✅ Analysis complete!")
    print("=" * 80)

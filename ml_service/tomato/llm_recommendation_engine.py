"""
LLM-based Recommendation Engine for Tomato Disease Detection

This module uses Large Language Models (OpenAI GPT-4, Claude, or Gemini) to generate
dynamic, context-aware recommendations based on the actual image and diagnosis results.

Features:
- Analyzes actual image severity
- Considers confidence levels
- Provides personalized treatment advice
- Adapts to specific symptoms visible in image
"""

import os
import base64
import logging
from typing import Dict, Optional, List
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class LLMRecommendationEngine:
    """
    Generate dynamic recommendations using LLM with vision capabilities
    """
    
    def __init__(
        self,
        provider: str = "openai",  # "openai", "anthropic", "google"
        api_key: Optional[str] = None,
        model: Optional[str] = None
    ):
        """
        Initialize LLM Recommendation Engine
        
        Args:
            provider: LLM provider ("openai", "anthropic", "google")
            api_key: API key (or use environment variable)
            model: Model name (defaults to best available)
        """
        self.provider = provider.lower()
        self.api_key = api_key or self._get_api_key()
        self.model = model or self._get_default_model()
        
        # Initialize client based on provider
        self._init_client()
        
        logger.info(f"LLM Recommendation Engine initialized: {self.provider} - {self.model}")
    
    def _get_api_key(self) -> str:
        """Get API key from environment"""
        if self.provider == "openai":
            return os.getenv("OPENAI_API_KEY", "")
        elif self.provider == "anthropic":
            return os.getenv("ANTHROPIC_API_KEY", "")
        elif self.provider == "google":
            return os.getenv("GOOGLE_API_KEY", "")
        return ""
    
    def _get_default_model(self) -> str:
        """Get default model for provider"""
        defaults = {
            "openai": "gpt-4o",  # GPT-4 with vision
            "anthropic": "claude-3-5-sonnet-20241022",  # Claude 3.5 Sonnet
            "google": "gemini-2.0-flash-exp"  # Gemini 2.0 Flash
        }
        return defaults.get(self.provider, "gpt-4o")
    
    def _init_client(self):
        """Initialize API client"""
        try:
            if self.provider == "openai":
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            
            elif self.provider == "anthropic":
                from anthropic import Anthropic
                self.client = Anthropic(api_key=self.api_key)
            
            elif self.provider == "google":
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.client = genai.GenerativeModel(self.model)
            
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except ImportError as e:
            logger.error(f"Failed to import {self.provider} library: {e}")
            raise
    
    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _build_prompt(
        self,
        disease_class: str,
        disease_name_vi: str,
        disease_name_en: str,
        confidence: float,
        top3_predictions: List[Dict],
        is_reliable: bool,
        warnings: List[Dict]
    ) -> str:
        """Build prompt for LLM"""
        
        prompt = f"""Bạn là chuyên gia nông nghiệp chuyên về bệnh cây cà chua. Hãy phân tích hình ảnh lá cà chua và kết quả chẩn đoán AI để đưa ra khuyến nghị cụ thể.

**KẾT QUẢ CHẨN ĐOÁN AI:**
- Bệnh phát hiện: {disease_name_vi} ({disease_name_en})
- Độ tin cậy: {confidence:.1f}%
- Độ tin cậy của chẩn đoán: {"Cao" if is_reliable else "Thấp - cần xem xét thêm"}

**TOP 3 DỰ ĐOÁN:**
"""
        for i, pred in enumerate(top3_predictions, 1):
            prompt += f"{i}. {pred.get('class_vi', pred.get('name_vi', ''))} - {pred['confidence']:.1f}%\n"
        
        if warnings:
            prompt += f"\n**CẢNH BÁO:**\n"
            for warning in warnings:
                prompt += f"- [{warning['level']}] {warning['message']}: {warning['details']}\n"
        
        prompt += """

**YÊU CẦU:**
Dựa trên hình ảnh thực tế và kết quả AI, hãy tạo khuyến nghị chi tiết bằng tiếng Việt theo format JSON:

{
  "severity_assessment": "Đánh giá mức độ nghiêm trọng dựa trên hình ảnh (nhẹ/trung bình/nặng)",
  "symptoms_observed": "Mô tả triệu chứng cụ thể nhìn thấy trong ảnh",
  "cause": "Nguyên nhân gây bệnh",
  "immediate_actions": "Các hành động cần làm NGAY (trong 24-48h)",
  "treatment": "Phương pháp điều trị chi tiết, cụ thể",
  "prevention": "Biện pháp phòng ngừa cho tương lai",
  "monitoring": "Cách theo dõi và đánh giá hiệu quả điều trị",
  "additional_notes": "Lưu ý thêm (nếu có cảnh báo hoặc độ tin cậy thấp)"
}

**LƯU Ý:**
- Nếu độ tin cậy thấp hoặc có cảnh báo, hãy khuyên nông dân tham khảo chuyên gia
- Nếu có nhiều bệnh có thể (top-2 gần nhau), hãy đề cập cả hai
- Đưa ra lời khuyên thực tế, dễ thực hiện cho nông dân Việt Nam
- Sử dụng ngôn ngữ đơn giản, dễ hiểu
- Chỉ trả về JSON, không thêm text khác
"""
        return prompt
    
    def generate_recommendation(
        self,
        image_path: str,
        disease_class: str,
        disease_name_vi: str,
        disease_name_en: str,
        confidence: float,
        top3_predictions: List[Dict],
        is_reliable: bool = True,
        warnings: List[Dict] = None,
        heatmap_path: Optional[str] = None
    ) -> Dict:
        """
        Generate dynamic recommendation using LLM with vision
        
        Args:
            image_path: Path to original image
            disease_class: Disease class name
            disease_name_vi: Vietnamese disease name
            disease_name_en: English disease name
            confidence: Confidence score (0-100)
            top3_predictions: Top-3 predictions
            is_reliable: Whether diagnosis is reliable
            warnings: List of warnings
            heatmap_path: Optional path to heatmap image
            
        Returns:
            Dict with dynamic recommendation
        """
        warnings = warnings or []
        
        try:
            # Build prompt
            prompt = self._build_prompt(
                disease_class,
                disease_name_vi,
                disease_name_en,
                confidence,
                top3_predictions,
                is_reliable,
                warnings
            )
            
            # Generate recommendation based on provider
            if self.provider == "openai":
                response = self._generate_openai(image_path, prompt, heatmap_path)
            elif self.provider == "anthropic":
                response = self._generate_anthropic(image_path, prompt, heatmap_path)
            elif self.provider == "google":
                response = self._generate_google(image_path, prompt, heatmap_path)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            # Parse JSON response
            recommendation = json.loads(response)
            
            # Add metadata
            recommendation["generated_by"] = f"{self.provider}/{self.model}"
            recommendation["name_vi"] = disease_name_vi
            recommendation["name_en"] = disease_name_en
            
            logger.info(f"Generated dynamic recommendation for {disease_class}")
            return recommendation
            
        except Exception as e:
            logger.error(f"Failed to generate LLM recommendation: {e}")
            # Fallback to static recommendation
            return self._get_fallback_recommendation(disease_class)
    
    def _generate_openai(self, image_path: str, prompt: str, heatmap_path: Optional[str]) -> str:
        """Generate using OpenAI GPT-4 Vision"""
        image_base64 = self._encode_image(image_path)
        
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
        
        # Add heatmap if available
        if heatmap_path and os.path.exists(heatmap_path):
            heatmap_base64 = self._encode_image(heatmap_path)
            messages[0]["content"].insert(1, {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{heatmap_base64}"
                }
            })
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=2000,
            temperature=0.7
        )
        
        return response.choices[0].message.content
    
    def _generate_anthropic(self, image_path: str, prompt: str, heatmap_path: Optional[str]) -> str:
        """Generate using Anthropic Claude Vision"""
        import anthropic
        
        image_base64 = self._encode_image(image_path)
        
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": image_base64
                }
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
        
        # Add heatmap if available
        if heatmap_path and os.path.exists(heatmap_path):
            heatmap_base64 = self._encode_image(heatmap_path)
            content.insert(1, {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": heatmap_base64
                }
            })
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ]
        )
        
        return response.content[0].text
    
    def _generate_google(self, image_path: str, prompt: str, heatmap_path: Optional[str]) -> str:
        """Generate using Google Gemini Vision"""
        from PIL import Image
        
        # Load images
        image = Image.open(image_path)
        
        content = [prompt, image]
        
        # Add heatmap if available
        if heatmap_path and os.path.exists(heatmap_path):
            heatmap = Image.open(heatmap_path)
            content.insert(1, heatmap)
        
        response = self.client.generate_content(content)
        return response.text
    
    def _get_fallback_recommendation(self, disease_class: str) -> Dict:
        """Fallback to static recommendation if LLM fails"""
        from recommendation_engine import get_recommendation
        
        try:
            static_rec = get_recommendation(disease_class)
            static_rec["generated_by"] = "fallback/static"
            return static_rec
        except Exception as e:
            logger.error(f"Fallback recommendation also failed: {e}")
            return {
                "name_vi": "Không xác định",
                "name_en": "Unknown",
                "symptoms": "Không thể tạo khuyến nghị",
                "cause": "Lỗi hệ thống",
                "treatment": "Vui lòng tham khảo chuyên gia",
                "prevention": "Vui lòng tham khảo chuyên gia",
                "generated_by": "error"
            }


# Singleton instance
_llm_engine: Optional[LLMRecommendationEngine] = None


def get_llm_recommendation_engine(
    provider: str = "openai",
    api_key: Optional[str] = None
) -> LLMRecommendationEngine:
    """Get singleton LLM recommendation engine"""
    global _llm_engine
    
    if _llm_engine is None:
        _llm_engine = LLMRecommendationEngine(provider, api_key)
    
    return _llm_engine


def generate_dynamic_recommendation(
    image_path: str,
    disease_class: str,
    disease_name_vi: str,
    disease_name_en: str,
    confidence: float,
    top3_predictions: List[Dict],
    **kwargs
) -> Dict:
    """Convenience function to generate dynamic recommendation"""
    engine = get_llm_recommendation_engine()
    return engine.generate_recommendation(
        image_path,
        disease_class,
        disease_name_vi,
        disease_name_en,
        confidence,
        top3_predictions,
        **kwargs
    )


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with sample data
    engine = LLMRecommendationEngine(provider="openai")
    
    recommendation = engine.generate_recommendation(
        image_path="test_image.jpg",
        disease_class="Early_Blight",
        disease_name_vi="Bệnh héo sớm",
        disease_name_en="Early Blight",
        confidence=85.5,
        top3_predictions=[
            {"class_vi": "Bệnh héo sớm", "confidence": 85.5},
            {"class_vi": "Bệnh héo muộn", "confidence": 10.2},
            {"class_vi": "Khỏe mạnh", "confidence": 4.3}
        ],
        is_reliable=True,
        warnings=[]
    )
    
    print(json.dumps(recommendation, indent=2, ensure_ascii=False))

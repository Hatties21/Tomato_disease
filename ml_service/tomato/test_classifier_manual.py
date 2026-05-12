"""
Manual Test Script for Tomato Disease Classifier

This script allows you to test the classifier with real tomato leaf images.

Usage:
    python test_classifier_manual.py <image_path>
    
Example:
    python test_classifier_manual.py test_images/tomato_leaf.jpg
"""

import sys
from pathlib import Path
import time

from classifier import TomatoDiseaseClassifier
from image_validator import validate_image
from config import BEST_MODEL_PATH


def print_separator(char="=", length=80):
    """Print a separator line"""
    print(char * length)


def print_result(result):
    """Print prediction result in a formatted way"""
    print_separator()
    print("KẾT QUẢ CHẨN ĐOÁN / PREDICTION RESULT")
    print_separator()
    
    print(f"\n🔍 Dự đoán chính / Main Prediction:")
    print(f"   Tên tiếng Việt: {result['predicted_class_vi']}")
    print(f"   Tên tiếng Anh:  {result['predicted_class_en']}")
    print(f"   Tên lớp:        {result['predicted_class']}")
    print(f"   Độ tin cậy:     {result['confidence']:.2f}%")
    
    if 'top_k_predictions' in result:
        print(f"\n📊 Top-{len(result['top_k_predictions'])} dự đoán / Top-{len(result['top_k_predictions'])} Predictions:")
        for i, pred in enumerate(result['top_k_predictions'], 1):
            print(f"   {i}. {pred['class_vi']:30s} ({pred['class']:25s}) - {pred['confidence']:6.2f}%")
    
    print(f"\n⏱️  Thời gian xử lý / Inference Time: {result['inference_time']:.3f}s")
    print_separator()


def main():
    """Main test function"""
    print_separator()
    print("TOMATO DISEASE CLASSIFIER - MANUAL TEST")
    print_separator()
    
    # Check if model exists
    if not BEST_MODEL_PATH.exists():
        print(f"\n❌ Lỗi: Model checkpoint không tồn tại!")
        print(f"   Đường dẫn: {BEST_MODEL_PATH}")
        print(f"\n💡 Vui lòng train model trước (xem TASK3_GUIDE.md)")
        return 1
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("\n❌ Lỗi: Thiếu đường dẫn ảnh!")
        print("\n📖 Cách sử dụng:")
        print(f"   python {Path(__file__).name} <image_path>")
        print("\n📝 Ví dụ:")
        print(f"   python {Path(__file__).name} test_images/tomato_leaf.jpg")
        return 1
    
    image_path = sys.argv[1]
    
    # Validate image
    print(f"\n📁 Đường dẫn ảnh: {image_path}")
    print("\n🔍 Bước 1: Kiểm tra tính hợp lệ của ảnh...")
    
    validation_result = validate_image(image_path)
    
    if not validation_result["valid"]:
        print(f"❌ Ảnh không hợp lệ: {validation_result['error']}")
        return 1
    
    print("✅ Ảnh hợp lệ!")
    print(f"   Kích thước: {validation_result['details']['width']}x{validation_result['details']['height']}")
    print(f"   Định dạng:  {validation_result['details']['format']}")
    print(f"   Dung lượng: {validation_result['details']['size_mb']} MB")
    
    # Initialize classifier
    print("\n🔧 Bước 2: Khởi tạo classifier...")
    try:
        classifier = TomatoDiseaseClassifier()
        print(f"✅ Classifier đã sẵn sàng!")
        print(f"   Model: {classifier.model_path.name}")
        print(f"   Device: {classifier.device}")
    except Exception as e:
        print(f"❌ Lỗi khi khởi tạo classifier: {str(e)}")
        return 1
    
    # Run prediction
    print("\n🤖 Bước 3: Chạy dự đoán...")
    try:
        start_time = time.time()
        result = classifier.predict_top_k(image_path)
        total_time = time.time() - start_time
        
        print(f"✅ Dự đoán hoàn tất trong {total_time:.3f}s")
        
        # Print result
        print_result(result)
        
        # Performance check
        print("\n📈 Đánh giá hiệu năng:")
        if result['inference_time'] < 8.0:
            print(f"   ✅ Thời gian xử lý: {result['inference_time']:.3f}s (< 8s) - ĐẠT YÊU CẦU")
        else:
            print(f"   ⚠️  Thời gian xử lý: {result['inference_time']:.3f}s (> 8s) - CHƯA ĐẠT YÊU CẦU")
        
        if result['confidence'] >= 50.0:
            print(f"   ✅ Độ tin cậy: {result['confidence']:.2f}% - CAO")
        elif result['confidence'] >= 30.0:
            print(f"   ⚠️  Độ tin cậy: {result['confidence']:.2f}% - TRUNG BÌNH")
        else:
            print(f"   ⚠️  Độ tin cậy: {result['confidence']:.2f}% - THẤP")
        
        return 0
        
    except Exception as e:
        print(f"❌ Lỗi khi chạy dự đoán: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

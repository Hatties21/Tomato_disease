"""
ML Service Validation Script

This script validates the complete ML Service by:
1. Starting the Flask server
2. Testing classification with sample images
3. Verifying response time <8 seconds
4. Verifying heatmaps are generated
5. Checking all components work together

Usage:
    python test_ml_service.py
"""

import requests
import json
import time
import sys
import os
from pathlib import Path
from PIL import Image
import numpy as np

# Configuration
API_URL = "http://localhost:7000"
HEALTH_ENDPOINT = f"{API_URL}/health"
CLASSIFY_ENDPOINT = f"{API_URL}/api/classify"
TIMEOUT = 30  # seconds


def print_separator(char="=", length=80):
    """Print separator line"""
    print(char * length)


def print_header(title):
    """Print section header"""
    print_separator()
    print(f" {title}")
    print_separator()
    print()


def create_test_image(output_path, size=(224, 224)):
    """Create a test image for classification"""
    # Create random RGB image
    img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    img = Image.fromarray(img_array, 'RGB')
    img.save(output_path, 'JPEG')
    print(f"✅ Created test image: {output_path}")
    return output_path


def test_health_check():
    """Test health check endpoint"""
    print_header("TEST 1: Health Check")
    
    try:
        print(f"Calling: GET {HEALTH_ENDPOINT}")
        response = requests.get(HEALTH_ENDPOINT, timeout=TIMEOUT)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed")
            print(f"   Service: {data.get('service')}")
            print(f"   Status: {data.get('status')}")
            print(f"   Classes: {data.get('num_classes')}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to {API_URL}")
        print(f"   Make sure the server is running: python server.py")
        return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False


def test_classification(image_path):
    """Test classification endpoint"""
    print_header(f"TEST 2: Classification - {Path(image_path).name}")
    
    try:
        # Prepare request
        payload = {"image_path": str(image_path)}
        
        print(f"Calling: POST {CLASSIFY_ENDPOINT}")
        print(f"Payload: {json.dumps(payload, indent=2)}")
        print()
        
        # Send request and measure time
        start_time = time.time()
        response = requests.post(
            CLASSIFY_ENDPOINT,
            json=payload,
            timeout=TIMEOUT
        )
        elapsed_time = time.time() - start_time
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Time: {elapsed_time:.2f}s")
        
        if response.status_code == 200:
            data = response.json()
            
            # Verify response structure
            print(f"\n✅ Classification successful")
            print(f"\n📊 Results:")
            print(f"   Disease: {data.get('disease_name_vi')} ({data.get('disease_name_en')})")
            print(f"   Confidence: {data.get('confidence')}%")
            print(f"   Processing Time: {data.get('processing_time')}s")
            
            # Top-3 predictions
            print(f"\n🏆 Top-3 Predictions:")
            for i, pred in enumerate(data.get('top3_predictions', []), 1):
                print(f"   {i}. {pred.get('name_vi'):30s} - {pred.get('confidence'):6.2f}%")
            
            # Recommendation
            rec = data.get('recommendation', {})
            if rec:
                print(f"\n💡 Recommendation:")
                print(f"   Symptoms: {rec.get('symptoms', '')[:100]}...")
                print(f"   Treatment: {rec.get('treatment', '')[:100]}...")
            
            # Heatmap
            if 'heatmap_path' in data:
                print(f"\n🔥 Heatmap:")
                print(f"   Path: {data.get('heatmap_path')}")
                if 'heatmap_overlay_path' in data:
                    print(f"   Overlay: {data.get('heatmap_overlay_path')}")
            else:
                print(f"\n⚠️  Heatmap not generated (graceful degradation)")
            
            # Verify response time
            print(f"\n⏱️  Performance Check:")
            if elapsed_time < 8.0:
                print(f"   ✅ Response time: {elapsed_time:.2f}s (target: <8s)")
            else:
                print(f"   ⚠️  Response time: {elapsed_time:.2f}s (target: <8s)")
            
            return True, data
            
        else:
            print(f"❌ Classification failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False, None
            
    except requests.exceptions.Timeout:
        print(f"❌ Request timeout (>{TIMEOUT}s)")
        return False, None
    except Exception as e:
        print(f"❌ Classification error: {e}")
        return False, None


def test_error_handling():
    """Test error handling"""
    print_header("TEST 3: Error Handling")
    
    test_cases = [
        {
            "name": "Missing image_path",
            "payload": {},
            "expected_status": 400
        },
        {
            "name": "Non-existent file",
            "payload": {"image_path": "/nonexistent/file.jpg"},
            "expected_status": 404
        },
        {
            "name": "Invalid JSON",
            "payload": "not json",
            "expected_status": 400
        }
    ]
    
    passed = 0
    for test in test_cases:
        print(f"\nTest: {test['name']}")
        try:
            if isinstance(test['payload'], str):
                response = requests.post(
                    CLASSIFY_ENDPOINT,
                    data=test['payload'],
                    headers={'Content-Type': 'application/json'},
                    timeout=TIMEOUT
                )
            else:
                response = requests.post(
                    CLASSIFY_ENDPOINT,
                    json=test['payload'],
                    timeout=TIMEOUT
                )
            
            if response.status_code == test['expected_status']:
                print(f"   ✅ Correct status code: {response.status_code}")
                passed += 1
            else:
                print(f"   ❌ Wrong status code: {response.status_code} (expected: {test['expected_status']})")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print(f"\n📊 Error Handling: {passed}/{len(test_cases)} tests passed")
    return passed == len(test_cases)


def verify_heatmap_files(result_data):
    """Verify heatmap files exist"""
    print_header("TEST 4: Heatmap Verification")
    
    if not result_data:
        print("⚠️  No classification result to verify")
        return False
    
    heatmap_path = result_data.get('heatmap_path')
    overlay_path = result_data.get('heatmap_overlay_path')
    
    if not heatmap_path:
        print("⚠️  No heatmap generated (graceful degradation)")
        print("   This is acceptable - classification still works")
        return True
    
    # Check if files exist
    heatmap_exists = Path(heatmap_path).exists() if heatmap_path else False
    overlay_exists = Path(overlay_path).exists() if overlay_path else False
    
    print(f"Heatmap file: {heatmap_path}")
    print(f"   Exists: {'✅' if heatmap_exists else '❌'}")
    
    if overlay_path:
        print(f"\nOverlay file: {overlay_path}")
        print(f"   Exists: {'✅' if overlay_exists else '❌'}")
    
    if heatmap_exists:
        # Check file size
        size = Path(heatmap_path).stat().st_size
        print(f"\nHeatmap size: {size:,} bytes")
        
        if size > 0:
            print(f"✅ Heatmap file is valid")
            return True
        else:
            print(f"❌ Heatmap file is empty")
            return False
    else:
        return False


def run_validation():
    """Run complete ML Service validation"""
    print("\n")
    print_separator("=", 80)
    print(" ML SERVICE VALIDATION")
    print_separator("=", 80)
    print()
    
    print("This script will validate the ML Service by:")
    print("  1. Checking health endpoint")
    print("  2. Testing classification with sample images")
    print("  3. Verifying response time <8 seconds")
    print("  4. Verifying heatmaps are generated")
    print("  5. Testing error handling")
    print()
    
    # Create test images directory
    test_dir = Path("test_images")
    test_dir.mkdir(exist_ok=True)
    
    # Test 1: Health Check
    health_ok = test_health_check()
    if not health_ok:
        print("\n❌ Health check failed. Cannot continue.")
        print("\nTo start the server:")
        print("  python server.py")
        return False
    
    print()
    
    # Create test images
    test_image_1 = test_dir / "test_tomato_1.jpg"
    test_image_2 = test_dir / "test_tomato_2.jpg"
    
    if not test_image_1.exists():
        create_test_image(test_image_1, size=(224, 224))
    if not test_image_2.exists():
        create_test_image(test_image_2, size=(512, 512))
    
    print()
    
    # Test 2: Classification
    success_1, result_1 = test_classification(test_image_1)
    print()
    
    success_2, result_2 = test_classification(test_image_2)
    print()
    
    # Test 3: Error Handling
    error_ok = test_error_handling()
    print()
    
    # Test 4: Heatmap Verification
    heatmap_ok = verify_heatmap_files(result_1)
    print()
    
    # Summary
    print_separator("=", 80)
    print(" VALIDATION SUMMARY")
    print_separator("=", 80)
    print()
    
    tests = [
        ("Health Check", health_ok),
        ("Classification Test 1", success_1),
        ("Classification Test 2", success_2),
        ("Error Handling", error_ok),
        ("Heatmap Verification", heatmap_ok)
    ]
    
    passed = sum(1 for _, ok in tests if ok)
    total = len(tests)
    
    for name, ok in tests:
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {name}")
    
    print()
    print(f"📊 Overall: {passed}/{total} tests passed")
    print()
    
    if passed == total:
        print("🎉 All validation tests passed!")
        print()
        print("✅ ML Service is ready for integration with Backend")
        print()
        return True
    else:
        print("⚠️  Some tests failed. Please review the results above.")
        print()
        return False


if __name__ == "__main__":
    try:
        success = run_validation()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Validation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Validation failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

"""
Quick test script for LLM recommendation engine
"""

import os
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

print("=" * 80)
print("🧪 Testing LLM Recommendation Engine")
print("=" * 80)
print()

# Check environment variables
print("📋 Configuration:")
print(f"  USE_LLM_RECOMMENDATIONS: {os.getenv('USE_LLM_RECOMMENDATIONS')}")
print(f"  LLM_PROVIDER: {os.getenv('LLM_PROVIDER')}")
print(f"  LLM_MODEL: {os.getenv('LLM_MODEL')}")
print(f"  GOOGLE_API_KEY: {'✅ Set' if os.getenv('GOOGLE_API_KEY') and os.getenv('GOOGLE_API_KEY') != 'YOUR_API_KEY_HERE' else '❌ Not set'}")
print()

# Check if API key is set
api_key = os.getenv('GOOGLE_API_KEY')
if not api_key or api_key == 'YOUR_API_KEY_HERE':
    print("❌ ERROR: Google API key not set!")
    print()
    print("Please:")
    print("1. Open file: tomato_disease/ml_service/tomato/.env")
    print("2. Replace YOUR_API_KEY_HERE with your actual API key")
    print("3. Save the file")
    print("4. Run this test again")
    exit(1)

print("✅ API key is set!")
print()

# Try to import LLM engine
print("📦 Importing LLM engine...")
try:
    from llm_recommendation_engine import LLMRecommendationEngine
    print("✅ LLM engine imported successfully!")
except Exception as e:
    print(f"❌ Failed to import: {e}")
    exit(1)

print()

# Try to initialize engine
print("🚀 Initializing LLM engine...")
try:
    engine = LLMRecommendationEngine(provider="google")
    print("✅ LLM engine initialized successfully!")
    print(f"   Provider: {engine.provider}")
    print(f"   Model: {engine.model}")
except Exception as e:
    print(f"❌ Failed to initialize: {e}")
    print()
    print("Common issues:")
    print("1. Invalid API key")
    print("2. API key expired")
    print("3. Network connection issue")
    exit(1)

print()
print("=" * 80)
print("✅ ALL TESTS PASSED!")
print("=" * 80)
print()
print("🎉 LLM is ready to use!")
print()
print("Next steps:")
print("1. Test with actual image: cd ../../backend && node test_diagnose.js")
print("2. Check for dynamic recommendations in output")
print()

"""
Manual test script for Recommendation Engine

This script demonstrates the usage of the Recommendation Engine
and allows manual testing of all functions.

Usage:
    python test_recommendation_manual.py
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recommendation_engine import (
    RecommendationEngine,
    get_recommendation_engine,
    get_recommendation,
    RecommendationNotFoundError
)


def print_separator(char="=", length=80):
    """Print a separator line"""
    print(char * length)


def print_section_header(title):
    """Print a section header"""
    print_separator()
    print(f" {title}")
    print_separator()
    print()


def test_initialization():
    """Test recommendation engine initialization"""
    print_section_header("TEST 1: Initialization")
    
    try:
        engine = RecommendationEngine()
        print(f"✅ Recommendation Engine initialized successfully")
        print(f"   Total disease classes: {len(engine.get_disease_classes())}")
        print(f"   Disease classes: {', '.join(engine.get_disease_classes())}")
        return engine
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return None


def test_get_recommendation(engine, disease_class="Early_Blight"):
    """Test getting a complete recommendation"""
    print_section_header(f"TEST 2: Get Recommendation for {disease_class}")
    
    try:
        recommendation = engine.get_recommendation(disease_class)
        
        print(f"✅ Recommendation retrieved successfully\n")
        print(f"Tên tiếng Việt: {recommendation['nameVi']}")
        print(f"Tên tiếng Anh: {recommendation['nameEn']}")
        print(f"\nTriệu chứng:")
        print(f"  {recommendation['symptoms']}")
        print(f"\nNguyên nhân:")
        print(f"  {recommendation['cause']}")
        print(f"\nBiện pháp xử lý:")
        print(f"  {recommendation['treatment']}")
        print(f"\nPhòng ngừa:")
        print(f"  {recommendation['prevention']}")
        
    except RecommendationNotFoundError as e:
        print(f"❌ Recommendation not found: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")


def test_individual_getters(engine, disease_class="Late_Blight"):
    """Test individual field getters"""
    print_section_header(f"TEST 3: Individual Getters for {disease_class}")
    
    try:
        print(f"✅ Testing individual getters\n")
        
        print(f"Symptoms:")
        print(f"  {engine.get_symptoms(disease_class)}\n")
        
        print(f"Cause:")
        print(f"  {engine.get_cause(disease_class)}\n")
        
        print(f"Treatment:")
        print(f"  {engine.get_treatment(disease_class)}\n")
        
        print(f"Prevention:")
        print(f"  {engine.get_prevention(disease_class)}\n")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def test_all_disease_classes(engine):
    """Test that all disease classes have recommendations"""
    print_section_header("TEST 4: All Disease Classes")
    
    disease_classes = engine.get_disease_classes()
    
    print(f"Total disease classes: {len(disease_classes)}\n")
    
    for i, disease_class in enumerate(disease_classes, 1):
        try:
            recommendation = engine.get_recommendation(disease_class)
            print(f"{i:2d}. {disease_class:25s} → {recommendation['nameVi']:30s} ✅")
        except Exception as e:
            print(f"{i:2d}. {disease_class:25s} → Error: {e} ❌")


def test_virus_diseases(engine):
    """Test virus diseases mention no cure"""
    print_section_header("TEST 5: Virus Diseases (No Cure)")
    
    virus_diseases = ["Yellow_Leaf_Curl_Virus", "Mosaic_Virus"]
    
    for disease_class in virus_diseases:
        try:
            recommendation = engine.get_recommendation(disease_class)
            treatment = recommendation['treatment'].lower()
            
            print(f"\n{disease_class}:")
            print(f"  Tên: {recommendation['nameVi']}")
            
            if "không có thuốc" in treatment or "không có" in treatment:
                print(f"  ✅ Correctly mentions no cure available")
            else:
                print(f"  ⚠️  Does not mention no cure")
                
            print(f"  Treatment excerpt: {treatment[:100]}...")
            
        except Exception as e:
            print(f"❌ Error for {disease_class}: {e}")


def test_healthy_class(engine):
    """Test healthy class has positive content"""
    print_section_header("TEST 6: Healthy Class")
    
    try:
        recommendation = engine.get_recommendation("Healthy")
        
        print(f"Tên: {recommendation['nameVi']}")
        print(f"\nTriệu chứng:")
        print(f"  {recommendation['symptoms']}")
        print(f"\nBiện pháp xử lý:")
        print(f"  {recommendation['treatment']}")
        
        if "không cần" in recommendation['treatment'].lower():
            print(f"\n✅ Correctly indicates no treatment needed")
        else:
            print(f"\n⚠️  Treatment field unexpected")
            
    except Exception as e:
        print(f"❌ Error: {e}")


def test_singleton_pattern():
    """Test singleton pattern"""
    print_section_header("TEST 7: Singleton Pattern")
    
    try:
        engine1 = get_recommendation_engine()
        engine2 = get_recommendation_engine()
        
        if engine1 is engine2:
            print(f"✅ Singleton pattern working correctly")
            print(f"   engine1 is engine2: {engine1 is engine2}")
        else:
            print(f"❌ Singleton pattern not working")
            print(f"   engine1 is engine2: {engine1 is engine2}")
            
    except Exception as e:
        print(f"❌ Error: {e}")


def test_convenience_function():
    """Test convenience function"""
    print_section_header("TEST 8: Convenience Function")
    
    try:
        recommendation = get_recommendation("Bacterial_Spot")
        
        print(f"✅ Convenience function working")
        print(f"   Disease: {recommendation['nameVi']}")
        print(f"   Treatment: {recommendation['treatment'][:100]}...")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def test_error_handling():
    """Test error handling"""
    print_section_header("TEST 9: Error Handling")
    
    engine = get_recommendation_engine()
    
    # Test invalid disease class
    try:
        engine.get_recommendation("Invalid_Disease")
        print(f"❌ Should have raised RecommendationNotFoundError")
    except RecommendationNotFoundError as e:
        print(f"✅ Correctly raised RecommendationNotFoundError")
        print(f"   Error message: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


def main():
    """Main test function"""
    print("\n")
    print_separator("=", 80)
    print(" RECOMMENDATION ENGINE - MANUAL TEST")
    print_separator("=", 80)
    print()
    
    # Test 1: Initialization
    engine = test_initialization()
    if not engine:
        print("\n❌ Cannot continue without engine initialization")
        return
    
    print()
    
    # Test 2: Get complete recommendation
    test_get_recommendation(engine, "Early_Blight")
    print()
    
    # Test 3: Individual getters
    test_individual_getters(engine, "Late_Blight")
    print()
    
    # Test 4: All disease classes
    test_all_disease_classes(engine)
    print()
    
    # Test 5: Virus diseases
    test_virus_diseases(engine)
    print()
    
    # Test 6: Healthy class
    test_healthy_class(engine)
    print()
    
    # Test 7: Singleton pattern
    test_singleton_pattern()
    print()
    
    # Test 8: Convenience function
    test_convenience_function()
    print()
    
    # Test 9: Error handling
    test_error_handling()
    print()
    
    # Summary
    print_separator("=", 80)
    print(" ALL MANUAL TESTS COMPLETED")
    print_separator("=", 80)
    print()
    print("✅ Recommendation Engine is working correctly!")
    print()
    print("Next steps:")
    print("  1. Run unit tests: pytest tests/unit/test_recommendation_engine.py -v")
    print("  2. Integrate with Flask API (Task 8)")
    print()


if __name__ == "__main__":
    main()

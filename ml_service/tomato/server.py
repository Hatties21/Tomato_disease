"""
Flask API Server for Tomato Disease Detection

This server provides a REST API endpoint for classifying tomato diseases from leaf images.

Endpoints:
- GET  /health          -> Check if service is ready
- POST /api/classify    -> Classify tomato disease from image

Usage:
    python server.py
    
The server will start on http://0.0.0.0:7000
"""

import os
import sys
import logging
import traceback
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

# Try to load environment variables (optional, for LLM integration)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("⚠️  python-dotenv not installed. LLM features will be disabled.")
    pass

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import configuration
from config import (
    API_HOST, API_PORT, LOG_LEVEL, LOG_FORMAT, LOG_FILE,
    DISEASE_CLASSES, NUM_CLASSES, CLASS_TO_IDX, HEATMAPS_DIR
)

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT,
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Enable CORS for frontend communication
CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:3000", "http://localhost:3001", "http://localhost:5000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Global variables for lazy loading
MODEL = None
MODEL_ERROR = None


def load_model():
    """
    Load the trained model on first request (lazy loading)
    
    Returns:
        bool: True if model loaded successfully, False otherwise
    """
    global MODEL, MODEL_ERROR
    
    if MODEL is not None:
        return True
    
    if MODEL_ERROR is not None:
        return False
    
    try:
        logger.info("Loading tomato disease detection model...")
        
        # Import classifier
        try:
            from classifier import get_classifier
            
            MODEL = get_classifier()
            logger.info(f"Model loaded successfully: {NUM_CLASSES} classes")
            return True
            
        except ImportError as e:
            MODEL_ERROR = f"Classifier module not found: {str(e)}"
            logger.error(MODEL_ERROR)
            return False
        except Exception as e:
            MODEL_ERROR = f"Failed to load classifier: {str(e)}"
            logger.error(MODEL_ERROR)
            return False
            
    except Exception as e:
        MODEL_ERROR = f"Failed to load model: {str(e)}"
        logger.exception("Model loading failed")
        return False


@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint
    
    Returns:
        JSON response with service status
    """
    if MODEL_ERROR:
        return jsonify({
            "status": "error",
            "message": MODEL_ERROR,
            "service": "Tomato Disease Detection"
        }), 500
    
    if MODEL is None:
        # Try to load model
        if not load_model():
            return jsonify({
                "status": "error",
                "message": MODEL_ERROR or "Model not loaded",
                "service": "Tomato Disease Detection"
            }), 500
    
    return jsonify({
        "status": "ok",
        "message": "Service is ready",
        "service": "Tomato Disease Detection",
        "num_classes": NUM_CLASSES,
        "classes": DISEASE_CLASSES
    }), 200


@app.route("/api/classify", methods=["POST"])
def classify():
    """
    Classify tomato disease from image
    
    Expected request body (JSON):
    {
        "image_path": "/path/to/image.jpg"
    }
    
    Returns:
        JSON response with classification results:
        {
            "success": true,
            "disease_class": "Early_Blight",
            "disease_name_vi": "Bệnh héo sớm",
            "disease_name_en": "Early Blight",
            "confidence": 95.67,
            "top3_predictions": [
                {"class": "Early_Blight", "confidence": 95.67},
                {"class": "Late_Blight", "confidence": 3.21},
                {"class": "Healthy", "confidence": 0.89}
            ],
            "heatmap_path": "/path/to/heatmap.jpg",
            "heatmap_overlay_path": "/path/to/overlay.jpg",
            "recommendation": {
                "nameVi": "Bệnh héo sớm",
                "nameEn": "Early Blight",
                "symptoms": "...",
                "cause": "...",
                "treatment": "...",
                "prevention": "..."
            }
        }
    """
    try:
        # Parse request body
        try:
            payload = request.get_json(force=True, silent=False)
        except Exception as e:
            logger.warning(f"Invalid JSON in request: {str(e)}")
            return jsonify({
                "success": False,
                "error": "Invalid JSON",
                "details": str(e)
            }), 400
        
        if not isinstance(payload, dict):
            return jsonify({
                "success": False,
                "error": "Payload must be a JSON object"
            }), 400
        
        # Extract image path
        image_path = payload.get("image_path")
        
        if not image_path:
            return jsonify({
                "success": False,
                "error": "Missing required field: image_path"
            }), 400
        
        # Validate image path exists
        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            return jsonify({
                "success": False,
                "error": "Image file not found",
                "details": f"Path does not exist: {image_path}"
            }), 404
        
        logger.info(f"Processing classification request for: {image_path}")
        
        # Load model if not already loaded
        if MODEL is None:
            if not load_model():
                return jsonify({
                    "success": False,
                    "error": "Model not available",
                    "details": MODEL_ERROR
                }), 503
        
        # Perform classification
        try:
            # Import components
            from image_validator import validate_image_strict
            from classifier import get_classifier
            from gradcam_generator import generate_gradcam
            from recommendation_engine import get_recommendation
            import time
            
            start_time = time.time()
            
            # Step 1: Validate image
            logger.info(f"Step 1: Validating image...")
            try:
                validate_image_strict(image_path)
                logger.info(f"Image validation passed")
            except Exception as validation_error:
                logger.warning(f"Image validation failed: {str(validation_error)}")
                return jsonify({
                    "success": False,
                    "error": "Xác thực ảnh thất bại",
                    "details": str(validation_error)
                }), 400
            
            # Step 1.5: Preprocess - Crop leaf (OPTIONAL - can enable/disable)
            USE_LEAF_SEGMENTATION = os.getenv("USE_LEAF_SEGMENTATION", "false").lower() == "true"
            
            if USE_LEAF_SEGMENTATION:
                logger.info(f"Step 1.5: Segmenting and cropping leaf...")
                try:
                    from leaf_segmentation import preprocess_for_classification
                    import tempfile
                    
                    # Crop leaf
                    cropped_leaf = preprocess_for_classification(image_path, method='simple')
                    
                    # Save to temp file
                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
                    cropped_leaf.save(temp_file.name)
                    
                    # Use cropped image for classification
                    image_path_for_classification = temp_file.name
                    logger.info(f"Leaf cropped successfully")
                except Exception as crop_error:
                    logger.warning(f"Leaf cropping failed, using original: {str(crop_error)}")
                    image_path_for_classification = image_path
            else:
                image_path_for_classification = image_path
            
            # Step 2: Classify image (with OOD detection and quality check)
            logger.info(f"Step 2: Classifying image...")
            classifier = get_classifier()
            classification_result = classifier.predict_top_k(image_path_for_classification, k=3)
            
            predicted_class = classification_result["predicted_class"]
            confidence = classification_result["confidence"]  # Calibrated confidence
            raw_confidence = classification_result.get("raw_confidence", confidence)
            top_k = classification_result["top_k_predictions"]
            warnings = classification_result.get("warnings", [])
            is_reliable = classification_result.get("is_reliable", True)
            ood_detection = classification_result.get("ood_detection", {})
            quality_check = classification_result.get("quality_check", {})
            
            logger.info(f"Classification: {predicted_class} ({confidence:.2f}% calibrated, {raw_confidence:.2f}% raw)")
            if warnings:
                logger.warning(f"Warnings detected: {len(warnings)} issues")
            if not is_reliable:
                logger.warning(f"⚠️ Diagnosis marked as UNRELIABLE")
            
            # Step 3: Generate Leaf-Masked Grad-CAM heatmap (BEST - removes background focus)
            logger.info(f"Step 3: Generating Leaf-Masked Grad-CAM heatmap...")
            heatmap_path = None
            overlay_path = None
            
            try:
                predicted_class_idx = CLASS_TO_IDX.get(predicted_class, 0)
                
                # Try leaf-masked Grad-CAM first (removes background focus)
                try:
                    from leaf_masked_gradcam import generate_leaf_masked_gradcam
                    heatmap_result = generate_leaf_masked_gradcam(
                        classifier.model,
                        image_path=image_path,
                        target_class=predicted_class_idx,
                        mask_method='green_detection',  # Use green detection for leaf mask
                        save=True,
                        output_dir=HEATMAPS_DIR
                    )
                    logger.info(f"Grad-CAM generated successfully (leaf-masked, background removed)")
                except ImportError:
                    # Fallback to improved Grad-CAM
                    try:
                        from improved_gradcam import generate_improved_gradcam
                        heatmap_result = generate_improved_gradcam(
                            classifier.model,
                            image_path=image_path,
                            target_class=predicted_class_idx,
                            mode='disease_focused',
                            save=True,
                            output_dir=HEATMAPS_DIR
                        )
                        logger.info(f"Grad-CAM generated successfully (improved, disease-focused)")
                    except ImportError:
                        # Final fallback to standard Grad-CAM
                        from gradcam_generator import generate_gradcam
                        heatmap_result = generate_gradcam(
                            classifier.model,
                            image_path=image_path,
                            target_class=predicted_class_idx
                        )
                        logger.info(f"Grad-CAM generated successfully (standard)")
                
                heatmap_path = heatmap_result.get("heatmap_path")
                overlay_path = heatmap_result.get("overlay_path")
                
                # Step 3.5: Estimate disease severity from heatmap
                try:
                    from severity_estimator import estimate_severity
                    heatmap = heatmap_result.get("heatmap")
                    leaf_mask = heatmap_result.get("leaf_mask")  # Only from leaf_masked_gradcam
                    severity_result = estimate_severity(heatmap, leaf_mask)
                    logger.info(f"Severity: {severity_result['severity_vi']} ({severity_result['affected_percentage']}% affected)")
                except Exception as severity_error:
                    logger.warning(f"Severity estimation failed (non-critical): {str(severity_error)}")
                    severity_result = None
                
            except Exception as heatmap_error:
                logger.warning(f"Grad-CAM generation failed (non-critical): {str(heatmap_error)}")
                severity_result = None
                # Continue without heatmap - graceful degradation
            
            # Step 4: Get recommendation
            logger.info(f"Step 4: Getting recommendation...")
            
            # Check if LLM is enabled
            use_llm = os.getenv("USE_LLM_RECOMMENDATIONS", "false").lower() == "true"
            
            if use_llm:
                try:
                    logger.info(f"Using LLM (Gemini) for dynamic recommendation...")
                    from llm_recommendation_engine import generate_dynamic_recommendation
                    
                    recommendation = generate_dynamic_recommendation(
                        image_path=image_path,
                        disease_class=predicted_class,
                        disease_name_vi=classification_result["predicted_class_vi"],
                        disease_name_en=classification_result["predicted_class_en"],
                        confidence=confidence,
                        top3_predictions=top_k,
                        is_reliable=is_reliable,
                        warnings=warnings,
                        heatmap_path=heatmap_path
                    )
                    logger.info(f"LLM recommendation generated successfully")
                except Exception as llm_error:
                    logger.warning(f"LLM recommendation failed, falling back to static: {str(llm_error)}")
                    # Fallback to static recommendation
                    recommendation = get_recommendation(predicted_class)
            else:
                # Use static recommendation
                logger.info(f"Using static recommendation...")
                recommendation = get_recommendation(predicted_class)
            
            logger.info(f"Recommendation retrieved")
            
            # Calculate total processing time
            processing_time = time.time() - start_time
            logger.info(f"Total processing time: {processing_time:.2f}s")
            
            # Build response
            response = {
                "success": True,
                "disease_class": predicted_class,
                "disease_name_vi": classification_result["predicted_class_vi"],
                "disease_name_en": classification_result["predicted_class_en"],
                "confidence": round(confidence, 2),  # Calibrated confidence
                "raw_confidence": round(raw_confidence, 2),  # Original confidence
                "is_reliable": bool(is_reliable),  # Convert to Python bool
                "top3_predictions": [
                    {
                        "class": pred["class"],
                        "name_vi": pred["class_vi"],
                        "name_en": pred["class_en"],
                        "confidence": round(pred["confidence"], 2)
                    }
                    for pred in top_k
                ],
                "recommendation": recommendation,
                "processing_time": round(processing_time, 2),
                # NEW: Add reliability information
                "warnings": warnings,
                "ood_detection": {
                    "is_ood": bool(ood_detection.get("is_ood", False)),
                    "confidence_level": ood_detection.get("confidence_level", "HIGH"),
                    "ood_score": ood_detection.get("ood_score", 0.0),
                    "action": ood_detection.get("action", "ACCEPT")
                },
                "quality_check": {
                    "overall_quality": quality_check.get("overall_quality", "GOOD"),
                    "quality_score": quality_check.get("quality_score", 1.0),
                    "action": quality_check.get("action", "ACCEPT"),
                    "issues": quality_check.get("issues", [])
                },
                "calibration": classification_result.get("calibration", {}),
                # Severity estimation from heatmap
                "severity": severity_result if severity_result else {
                    "severity": "unknown",
                    "severity_vi": "Chưa xác định",
                    "severity_en": "Unknown",
                    "severity_level": -1,
                    "affected_percentage": 0.0,
                    "max_activation": 0.0,
                    "mean_activation": 0.0
                }
            }
            
            # Add heatmap paths if available
            if heatmap_path:
                response["heatmap_path"] = str(heatmap_path)
            if overlay_path:
                response["heatmap_overlay_path"] = str(overlay_path)
            
            logger.info(f"Classification request completed successfully")
            
            return jsonify(response), 200
            
        except ImportError as e:
            # Components not yet implemented
            logger.error(f"Component not implemented: {str(e)}")
            
            return jsonify({
                "success": False,
                "error": "Các thành phần chưa được triển khai",
                "details": str(e)
            }), 501
        
    except Exception as e:
        logger.exception("Classification request failed")
        return jsonify({
            "success": False,
            "error": "Classification failed",
            "details": str(e),
            "traceback": traceback.format_exc()
        }), 500


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """
    Submit user feedback for wrong prediction
    
    Expected request body (JSON):
    {
        "image_path": "/path/to/image.jpg",
        "predicted_class": "Early_Blight",
        "predicted_confidence": 95.5,
        "correct_class": "Late_Blight",
        "user_comment": "Optional comment",
        "user_id": "user123"  # Optional, defaults to "anonymous"
    }
    
    Returns:
        JSON response with feedback ID and validation status
    """
    try:
        payload = request.get_json(force=True, silent=False)
        
        # Validate required fields
        required_fields = ["image_path", "predicted_class", "predicted_confidence", "correct_class"]
        for field in required_fields:
            if field not in payload:
                return jsonify({
                    "success": False,
                    "error": f"Missing required field: {field}"
                }), 400
        
        # Submit feedback with validation
        from feedback_system import get_feedback_system, get_feedback_stats
        
        system = get_feedback_system()
        result = system.submit_feedback(
            image_path=payload["image_path"],
            predicted_class=payload["predicted_class"],
            predicted_confidence=payload["predicted_confidence"],
            correct_class=payload["correct_class"],
            user_comment=payload.get("user_comment", ""),
            user_id=payload.get("user_id", "anonymous")
        )
        
        if not result["success"]:
            # Feedback rejected by validator
            return jsonify({
                "success": False,
                "error": result["reason"],
                "metadata": result["metadata"]
            }), 400
        
        # Get updated stats
        stats = get_feedback_stats()
        
        # Build response message
        if result.get("requires_review"):
            message = "Feedback đã được ghi nhận và đang chờ xem xét. Cảm ơn bạn!"
        else:
            message = "Cảm ơn bạn đã báo cáo! Phản hồi của bạn sẽ giúp cải thiện model."
        
        return jsonify({
            "success": True,
            "feedback_id": result["feedback_id"],
            "message": message,
            "requires_review": result.get("requires_review", False),
            "stats": {
                "total_feedback": stats["total_feedback"],
                "unused_feedback": stats["unused_feedback"],
                "ready_for_retrain": stats["ready_for_retrain"]
            },
            "validation": {
                "checks_passed": result["metadata"].get("checks_passed", []),
                "user_reputation": result["metadata"].get("user_reputation", 1.0)
            }
        }), 200
        
    except Exception as e:
        logger.exception("Feedback submission failed")
        return jsonify({
            "success": False,
            "error": "Failed to submit feedback",
            "details": str(e)
        }), 500


@app.route("/api/feedback/stats", methods=["GET"])
def get_feedback_stats_endpoint():
    """
    Get feedback statistics
    
    Returns:
        JSON response with feedback stats
    """
    try:
        from feedback_system import get_feedback_stats
        
        stats = get_feedback_stats()
        
        return jsonify({
            "success": True,
            "stats": stats
        }), 200
        
    except Exception as e:
        logger.exception("Failed to get feedback stats")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/", methods=["GET"])
def index():
    """
    Root endpoint - service information
    """
    return jsonify({
        "service": "Tomato Disease Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "classify": "POST /api/classify",
            "feedback": "POST /api/feedback",
            "feedback_stats": "GET /api/feedback/stats"
        },
        "documentation": "See README.md for API documentation"
    }), 200


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        "success": False,
        "error": "Endpoint not found",
        "details": str(error)
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.exception("Internal server error")
    return jsonify({
        "success": False,
        "error": "Internal server error",
        "details": str(error)
    }), 500


if __name__ == "__main__":
    logger.info("=" * 80)
    logger.info("Starting Tomato Disease Detection API Server")
    logger.info(f"Host: {API_HOST}")
    logger.info(f"Port: {API_PORT}")
    logger.info(f"Number of classes: {NUM_CLASSES}")
    logger.info("=" * 80)
    
    # Start Flask server
    app.run(
        host=API_HOST,
        port=API_PORT,
        debug=False,  # Set to True for development
        threaded=True
    )

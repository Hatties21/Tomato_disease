"""
Flask API server for Tomato Disease Detection.

Endpoints:
- GET  /health
- POST /api/classify
- POST /api/feedback
- GET  /api/feedback/stats
"""

import logging
import os
import sys
import time
import traceback
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS


try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    print("python-dotenv is not installed. LLM recommendations will be disabled.")


sys.path.insert(0, str(Path(__file__).parent))

from config import (  # noqa: E402
    API_HOST,
    API_PORT,
    CLASS_TO_IDX,
    DISEASE_CLASSES,
    HEATMAPS_DIR,
    LOG_FILE,
    LOG_FORMAT,
    LOG_LEVEL,
    NUM_CLASSES,
)


logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT,
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.json.ensure_ascii = False

CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:3000", "http://localhost:3001", "http://localhost:5000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"],
    }
})


MODEL = None
MODEL_ERROR = None


def load_model():
    """Load the trained model on first request."""
    global MODEL, MODEL_ERROR

    if MODEL is not None:
        return True

    if MODEL_ERROR is not None:
        return False

    try:
        logger.info("Loading tomato disease detection model...")
        from classifier import get_classifier

        MODEL = get_classifier()
        logger.info("Model loaded successfully: %s classes", NUM_CLASSES)
        return True
    except ImportError as exc:
        MODEL_ERROR = f"Classifier module not found: {exc}"
    except Exception as exc:
        MODEL_ERROR = f"Failed to load classifier: {exc}"

    logger.error(MODEL_ERROR)
    return False


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    if MODEL_ERROR:
        return jsonify({
            "status": "error",
            "message": MODEL_ERROR,
            "service": "Tomato Disease Detection",
        }), 500

    if MODEL is None and not load_model():
        return jsonify({
            "status": "error",
            "message": MODEL_ERROR or "Model not loaded",
            "service": "Tomato Disease Detection",
        }), 500

    return jsonify({
        "status": "ok",
        "message": "Service is ready",
        "service": "Tomato Disease Detection",
        "num_classes": NUM_CLASSES,
        "classes": DISEASE_CLASSES,
    }), 200


def _parse_json_payload():
    try:
        payload = request.get_json(force=True, silent=False)
    except Exception as exc:
        logger.warning("Invalid JSON in request: %s", exc)
        return None, jsonify({
            "success": False,
            "error": "Invalid JSON",
            "details": str(exc),
        }), 400

    if not isinstance(payload, dict):
        return None, jsonify({
            "success": False,
            "error": "Payload must be a JSON object",
        }), 400

    return payload, None, None


def _prepare_classification_image(image_path: str, classifier=None) -> str:
    if classifier is not None and hasattr(classifier, "detect"):
        return image_path

    use_leaf_segmentation = os.getenv("USE_LEAF_SEGMENTATION", "false").lower() == "true"
    if not use_leaf_segmentation:
        return image_path

    try:
        import tempfile
        from leaf_segmentation import preprocess_for_classification

        cropped_leaf = preprocess_for_classification(image_path, method="simple")
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        cropped_leaf.save(temp_file.name)
        logger.info("Leaf segmentation succeeded")
        return temp_file.name
    except Exception as exc:
        logger.warning("Leaf segmentation failed; using original image: %s", exc)
        return image_path


def _generate_heatmap(classifier, image_path: str, predicted_class: str, classification_result=None):
    heatmap_path = None
    overlay_path = None
    severity_result = None

    try:
        if hasattr(classifier, "generate_annotated_image"):
            overlay_result = classifier.generate_annotated_image(
                image_path,
                detections=(classification_result or {}).get("detections"),
                output_dir=HEATMAPS_DIR,
            )
            overlay_path = overlay_result.get("overlay_path")
            severity_result = overlay_result.get("severity_estimate")
            if severity_result:
                severity_result.setdefault(
                    "affected_percentage",
                    overlay_result.get("affected_percentage", 0.0),
                )
                severity_result.setdefault("max_activation", 0.0)
                severity_result.setdefault("mean_activation", 0.0)
            logger.info("YOLO bbox overlay generated")
            return overlay_path, overlay_path, severity_result

        predicted_class_idx = CLASS_TO_IDX.get(predicted_class, 0)

        try:
            from leaf_masked_gradcam import generate_leaf_masked_gradcam

            heatmap_result = generate_leaf_masked_gradcam(
                classifier.model,
                image_path=image_path,
                target_class=predicted_class_idx,
                mask_method="green_detection",
                save=True,
                output_dir=HEATMAPS_DIR,
            )
            logger.info("Grad-CAM generated with leaf mask")
        except ImportError:
            try:
                from improved_gradcam import generate_improved_gradcam

                heatmap_result = generate_improved_gradcam(
                    classifier.model,
                    image_path=image_path,
                    target_class=predicted_class_idx,
                    mode="disease_focused",
                    save=True,
                    output_dir=HEATMAPS_DIR,
                )
                logger.info("Grad-CAM generated with disease-focused mode")
            except ImportError:
                from gradcam_generator import generate_gradcam

                heatmap_result = generate_gradcam(
                    classifier.model,
                    image_path=image_path,
                    target_class=predicted_class_idx,
                )
                logger.info("Grad-CAM generated with standard mode")

        heatmap_path = heatmap_result.get("heatmap_path")
        overlay_path = heatmap_result.get("overlay_path")

        try:
            from severity_estimator import estimate_severity

            severity_result = estimate_severity(
                heatmap_result.get("heatmap"),
                heatmap_result.get("leaf_mask"),
            )
            logger.info(
                "Severity: %s (%s%% affected)",
                severity_result["severity_vi"],
                severity_result["affected_percentage"],
            )
        except Exception as exc:
            logger.warning("Severity estimation failed: %s", exc)

    except Exception as exc:
        logger.warning("Grad-CAM generation failed; continuing without heatmap: %s", exc)

    return heatmap_path, overlay_path, severity_result


def _get_recommendation(
    image_path,
    predicted_class,
    classification_result,
    confidence,
    top_k,
    is_reliable,
    warnings,
    heatmap_path,
):
    use_llm = os.getenv("USE_LLM_RECOMMENDATIONS", "false").lower() == "true"

    if use_llm:
        try:
            logger.info("Using LLM recommendation engine")
            from llm_recommendation_engine import generate_dynamic_recommendation

            return generate_dynamic_recommendation(
                image_path=image_path,
                disease_class=predicted_class,
                disease_name_vi=classification_result["predicted_class_vi"],
                disease_name_en=classification_result["predicted_class_en"],
                confidence=confidence,
                top3_predictions=top_k,
                is_reliable=is_reliable,
                warnings=warnings,
                heatmap_path=heatmap_path,
            )
        except Exception as exc:
            logger.warning("LLM recommendation failed; using static data: %s", exc)

    from recommendation_engine import get_recommendation

    return get_recommendation(predicted_class)


@app.route("/api/classify", methods=["POST"])
def classify():
    """Classify tomato disease from an image path."""
    payload, error_response, status_code = _parse_json_payload()
    if error_response is not None:
        return error_response, status_code

    image_path = payload.get("image_path")
    if not image_path:
        return jsonify({
            "success": False,
            "error": "Missing required field: image_path",
        }), 400

    if not os.path.exists(image_path):
        logger.error("Image file not found: %s", image_path)
        return jsonify({
            "success": False,
            "error": "Image file not found",
            "details": f"Path does not exist: {image_path}",
        }), 404

    if MODEL is None and not load_model():
        return jsonify({
            "success": False,
            "error": "Model not available",
            "details": MODEL_ERROR,
        }), 503

    try:
        from classifier import get_classifier
        from image_validator import validate_image_strict
        from tomato_leaf_validator import assess_tomato_leaf_image

        start_time = time.time()
        logger.info("Processing classification request for: %s", image_path)

        try:
            validate_image_strict(image_path)
        except Exception as exc:
            logger.warning("Image validation failed: %s", exc)
            return jsonify({
                "success": False,
                "error": "Xác thực ảnh thất bại",
                "details": str(exc),
            }), 400

        leaf_assessment = assess_tomato_leaf_image(image_path)
        if not leaf_assessment["accepted"]:
            logger.warning("Rejected non-leaf image: %s", leaf_assessment)
            return jsonify({
                "success": False,
                "error": "Ảnh không phù hợp",
                "code": "NOT_TOMATO_LEAF",
                "details": (
                    "Không nhận diện được lá cây trong ảnh. "
                    "Vui lòng tải ảnh cận cảnh một lá cà chua, đủ sáng và rõ nét."
                ),
                "ood_detection": {
                    "is_ood": True,
                    "confidence_level": "VERY_LOW",
                    "ood_score": round(1.0 - leaf_assessment["score"], 4),
                    "action": "REJECT",
                    "metrics": leaf_assessment["metrics"],
                },
            }), 422

        classifier = get_classifier()
        image_path_for_classification = _prepare_classification_image(image_path, classifier)
        classification_result = classifier.predict_top_k(
            image_path_for_classification,
            k=3,
        )

        predicted_class = classification_result["predicted_class"]
        confidence = classification_result["confidence"]
        raw_confidence = classification_result.get("raw_confidence", confidence)
        top_k = classification_result["top_k_predictions"]
        warnings = classification_result.get("warnings", [])
        is_reliable = classification_result.get("is_reliable", True)
        ood_detection = classification_result.get("ood_detection", {})
        quality_check = classification_result.get("quality_check", {})

        if ood_detection.get("action") == "REJECT":
            logger.warning("Rejected uncertain/OOD inference: %s", ood_detection)
            return jsonify({
                "success": False,
                "error": "Không thể xác nhận đây là lá cà chua",
                "code": "OUT_OF_DISTRIBUTION",
                "details": (
                    "Mô hình không phát hiện được lá cà chua hoặc vùng bệnh đủ tin cậy. "
                    "Vui lòng dùng ảnh cận cảnh một lá cà chua."
                ),
                "ood_detection": ood_detection,
            }), 422

        logger.info(
            "Classification: %s (%.2f%% calibrated, %.2f%% raw)",
            predicted_class,
            confidence,
            raw_confidence,
        )
        if warnings:
            logger.warning("Warnings detected: %s issues", len(warnings))
        if not is_reliable:
            logger.warning("Diagnosis marked as unreliable")

        heatmap_path, overlay_path, severity_result = _generate_heatmap(
            classifier,
            image_path,
            predicted_class,
            classification_result,
        )

        recommendation = _get_recommendation(
            image_path,
            predicted_class,
            classification_result,
            confidence,
            top_k,
            is_reliable,
            warnings,
            heatmap_path,
        )

        processing_time = time.time() - start_time

        response = {
            "success": True,
            "disease_class": predicted_class,
            "disease_name_vi": classification_result["predicted_class_vi"],
            "disease_name_en": classification_result["predicted_class_en"],
            "confidence": round(confidence, 2),
            "raw_confidence": round(raw_confidence, 2),
            "is_reliable": bool(is_reliable),
            "top3_predictions": [
                {
                    "class": pred["class"],
                    "name_vi": pred["class_vi"],
                    "name_en": pred["class_en"],
                    "confidence": round(pred["confidence"], 2),
                    "raw_confidence": round(pred.get("raw_confidence", pred["confidence"]), 2),
                    "evidence_source": pred.get("evidence_source", "detector"),
                }
                for pred in top_k
            ],
            "recommendation": recommendation,
            "processing_time": round(processing_time, 2),
            "warnings": warnings,
            "ood_detection": {
                "is_ood": bool(ood_detection.get("is_ood", False)),
                "confidence_level": ood_detection.get("confidence_level", "HIGH"),
                "ood_score": ood_detection.get("ood_score", 0.0),
                "action": ood_detection.get("action", "ACCEPT"),
            },
            "quality_check": {
                "overall_quality": quality_check.get("overall_quality", "GOOD"),
                "quality_score": quality_check.get("quality_score", 1.0),
                "action": quality_check.get("action", "ACCEPT"),
                "issues": quality_check.get("issues", []),
            },
            "calibration": classification_result.get("calibration", {}),
            "severity": severity_result or {
                "severity": "unknown",
                "severity_vi": "Chưa xác định",
                "severity_en": "Unknown",
                "severity_level": -1,
                "affected_percentage": 0.0,
                "max_activation": 0.0,
                "mean_activation": 0.0,
            },
            "detections": classification_result.get("detections", []),
            "detection_summary": classification_result.get("detection_summary", {}),
        }

        if heatmap_path:
            response["heatmap_path"] = str(heatmap_path)
        if overlay_path:
            response["heatmap_overlay_path"] = str(overlay_path)

        logger.info("Classification request completed successfully")
        return jsonify(response), 200

    except ImportError as exc:
        logger.error("Required component is missing: %s", exc)
        return jsonify({
            "success": False,
            "error": "Các thành phần ML service chưa được triển khai đầy đủ",
            "details": str(exc),
        }), 501
    except Exception as exc:
        logger.exception("Classification request failed")
        return jsonify({
            "success": False,
            "error": "Classification failed",
            "details": str(exc),
            "traceback": traceback.format_exc(),
        }), 500


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """Submit user feedback for a wrong prediction."""
    try:
        payload = request.get_json(force=True, silent=False)
        required_fields = [
            "image_path",
            "predicted_class",
            "predicted_confidence",
            "correct_class",
        ]
        for field in required_fields:
            if field not in payload:
                return jsonify({
                    "success": False,
                    "error": f"Missing required field: {field}",
                }), 400

        from feedback_system import get_feedback_stats, get_feedback_system

        system = get_feedback_system()
        result = system.submit_feedback(
            image_path=payload["image_path"],
            predicted_class=payload["predicted_class"],
            predicted_confidence=payload["predicted_confidence"],
            correct_class=payload["correct_class"],
            user_comment=payload.get("user_comment", ""),
            user_id=payload.get("user_id", "anonymous"),
        )

        if not result["success"]:
            return jsonify({
                "success": False,
                "error": result["reason"],
                "metadata": result["metadata"],
            }), 400

        stats = get_feedback_stats()
        message = (
            "Feedback đã được ghi nhận và đang chờ xem xét. Cảm ơn bạn!"
            if result.get("requires_review")
            else "Cảm ơn bạn đã báo cáo. Phản hồi sẽ giúp cải thiện model."
        )

        return jsonify({
            "success": True,
            "feedback_id": result["feedback_id"],
            "message": message,
            "requires_review": result.get("requires_review", False),
            "stats": {
                "total_feedback": stats["total_feedback"],
                "unused_feedback": stats["unused_feedback"],
                "ready_for_retrain": stats["ready_for_retrain"],
            },
            "validation": {
                "checks_passed": result["metadata"].get("checks_passed", []),
                "user_reputation": result["metadata"].get("user_reputation", 1.0),
            },
        }), 200

    except Exception as exc:
        logger.exception("Feedback submission failed")
        return jsonify({
            "success": False,
            "error": "Failed to submit feedback",
            "details": str(exc),
        }), 500


@app.route("/api/feedback/stats", methods=["GET"])
def get_feedback_stats_endpoint():
    """Get feedback statistics."""
    try:
        from feedback_system import get_feedback_stats

        return jsonify({
            "success": True,
            "stats": get_feedback_stats(),
        }), 200
    except Exception as exc:
        logger.exception("Failed to get feedback stats")
        return jsonify({
            "success": False,
            "error": str(exc),
        }), 500


@app.route("/", methods=["GET"])
def index():
    """Root service information."""
    return jsonify({
        "service": "Tomato Disease Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "classify": "POST /api/classify",
            "feedback": "POST /api/feedback",
            "feedback_stats": "GET /api/feedback/stats",
        },
        "documentation": "See README.md for API documentation",
    }), 200


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found",
        "details": str(error),
    }), 404


@app.errorhandler(500)
def internal_error(error):
    logger.exception("Internal server error")
    return jsonify({
        "success": False,
        "error": "Internal server error",
        "details": str(error),
    }), 500


if __name__ == "__main__":
    logger.info("=" * 80)
    logger.info("Starting Tomato Disease Detection API Server")
    logger.info("Host: %s", API_HOST)
    logger.info("Port: %s", API_PORT)
    logger.info("Number of classes: %s", NUM_CLASSES)
    logger.info("=" * 80)

    app.run(
        host=API_HOST,
        port=API_PORT,
        debug=False,
        threaded=True,
    )

"""
Flask service cho ML inference
- Preload models khi khởi động (dùng code hiện có trong predict.py)
- Endpoint:
  GET  /health   -> kiểm tra models đã load
  POST /predict  -> nhận JSON payload, trả về kết quả giống hàm predict(payload)
Chạy: python server.py  (đặt trong thư mục ml_service)
"""
import logging
from flask import Flask, request, jsonify
from predict import predict, MODELS, MODELS_ERROR  # MODELS được load khi import predict.py

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    if MODELS_ERROR:
        return jsonify({
            "status": "error",
            "message": MODELS_ERROR
        }), 500
    if not MODELS:
        return jsonify({
            "status": "loading",
            "message": "Models chưa sẵn sàng"
        }), 503
    return jsonify({
        "status": "ok",
        "models_loaded": list(MODELS.keys())
    })


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        payload = request.get_json(force=True, silent=False)
    except Exception as e:
        return jsonify({"error": "Invalid JSON", "details": str(e)}), 400

    if not isinstance(payload, dict):
        return jsonify({"error": "Payload must be a JSON object"}), 400

    try:
        result = predict(payload)
        status_code = 200 if not result.get("error") else 500
        return jsonify(result), status_code
    except Exception as e:
        logging.exception("Prediction failed")
        return jsonify({"error": "Prediction failed", "details": str(e)}), 500


if __name__ == "__main__":
    # Mặc định chạy trên port 7000
    app.run(host="0.0.0.0", port=7000)

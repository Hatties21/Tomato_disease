# Tomato Disease Detection ML Service

Flask service for tomato leaf disease detection. It receives an image path,
validates image quality, runs YOLOv8 detection/classification, generates optional
heatmap/severity outputs, and returns treatment/prevention recommendations.

## Current Runtime

- Active checkpoint: `models/yolo_best.pt`
- Checkpoint source: `../../../runs/tomato_disease_v1/weights/best.pt`
- Model type: YOLOv8 detection via `ultralytics`
- API host/port: `0.0.0.0:7000` by default
- LLM recommendations: disabled by default; static `data/recommendations.json` is used

## Run Service

```bash
pip install -r requirements.txt
copy .env.example .env
python server.py
```

Default URL: `http://localhost:7000`.

## API Contract

### Health Check

```http
GET /health
```

Successful response includes service status and class list:

```json
{
  "status": "ok",
  "message": "Service is ready",
  "service": "Tomato Disease Detection",
  "num_classes": 10,
  "classes": ["Bacterial_Spot", "Early_Blight"]
}
```

### Classify Image

```http
POST /api/classify
Content-Type: application/json
```

```json
{
  "image_path": "/absolute/path/to/tomato_leaf.jpg"
}
```

Main response fields:

```json
{
  "success": true,
  "disease_class": "Early_Blight",
  "disease_name_vi": "Bệnh héo sớm",
  "disease_name_en": "Early Blight",
  "confidence": 91.2,
  "raw_confidence": 96.4,
  "is_reliable": true,
  "top3_predictions": [],
  "recommendation": {},
  "processing_time": 1.23,
  "warnings": [],
  "ood_detection": {},
  "quality_check": {},
  "severity": {},
  "detections": [],
  "detection_summary": {}
}
```

### Feedback

```http
POST /api/feedback
GET  /api/feedback/stats
```

Required feedback fields:

```json
{
  "image_path": "/absolute/path/to/tomato_leaf.jpg",
  "predicted_class": "Early_Blight",
  "predicted_confidence": 91.2,
  "correct_class": "Late_Blight",
  "user_comment": "optional",
  "user_id": "optional"
}
```

## Supported Classes

1. `Bacterial_Spot` - Đốm vi khuẩn
2. `Early_Blight` - Bệnh héo sớm
3. `Healthy` - Khỏe mạnh
4. `Late_Blight` - Bệnh héo muộn
5. `Leaf_Mold` - Nấm lá
6. `Mosaic_Virus` - Virus khảm lá
7. `Septoria_Leaf_Spot` - Đốm lá Septoria
8. `Spider_Mites` - Nhện đỏ
9. `Target_Spot` - Đốm mục tiêu
10. `Yellow_Leaf_Curl_Virus` - Virus xoăn lá vàng

## Important Files

```text
tomato/
├── server.py                    # Flask API
├── classifier.py                # Compatibility wrapper using YOLO detector
├── yolo_detector.py             # Active YOLO inference implementation
├── config.py                    # Paths, class order, runtime parameters
├── image_validator.py           # Image format/size validation
├── image_quality_checker.py     # Blur/brightness/contrast/color checks
├── ood_detector.py              # Out-of-distribution warning logic
├── leaf_masked_gradcam.py       # Optional heatmap generation
├── severity_estimator.py        # Severity estimation from heatmap
├── recommendation_engine.py     # Static recommendations from JSON
├── data/recommendations.json    # Vietnamese/English recommendation content
├── models/yolo_best.pt          # Active YOLOv8 v1 checkpoint
├── models/class_mapping.json    # Class order for API responses
└── scripts/verify_artifacts.py  # Artifact verification helper
```

## Backend / Frontend Integration Notes

- FE should upload images to BE first; BE stores the file and sends its absolute path to ML service.
- BE should call `GET /health` before enabling diagnosis features.
- BE should treat `success=false` as an ML failure and pass `error/details` to logs.
- CORS currently allows local FE origins `localhost:3000`, `localhost:3001`, and `localhost:5000`.

## Artifact Check

```bash
python scripts/verify_artifacts.py
```

The verifier should confirm `models/yolo_best.pt`, `models/class_mapping.json`,
and `data/recommendations.json` before deployment.

# Tomato ML Service

The active ML layer is the tomato leaf disease detector in `ml_service/tomato`.
It exposes a Flask API for backend/frontend integration and currently uses the
stable YOLOv8 v1 checkpoint.

## Active Runtime Model

- Runtime model: `tomato/models/yolo_best.pt`
- Source checkpoint: `runs/tomato_disease_v1/weights/best.pt`
- Model family: YOLOv8 detection (`ultralytics`)
- Classes: 10 tomato leaf disease classes

`YOLO_MODEL_PATH` can override the model path. If it is not set, the service
falls back to `tomato/models/yolo_best.pt`.

## Run Locally

```bash
cd ml_service/tomato
pip install -r requirements.txt
copy .env.example .env
python server.py
```

Default API URL: `http://localhost:7000`.

## API

- Health: `GET http://localhost:7000/health`
- Classification: `POST http://localhost:7000/api/classify`
- Feedback: `POST http://localhost:7000/api/feedback`
- Feedback stats: `GET http://localhost:7000/api/feedback/stats`

Classification request body:

```json
{
  "image_path": "/absolute/path/to/tomato_leaf.jpg"
}
```

The service expects an image path that is readable by the machine running the ML
service. If the frontend uploads files, the backend should save the image first
and pass the saved absolute path to this API.

## Required Artifacts

- `tomato/models/yolo_best.pt`
- `tomato/models/class_mapping.json`
- `tomato/data/recommendations.json`

Optional but recommended:

- `tomato/models/evaluation_results.json`
- `tomato/MODEL_CARD.md`
- `tomato/outputs/heatmaps/`
- `tomato/outputs/predictions/`

## Environment

See `tomato/.env.example` for the handoff-ready defaults:

```env
API_HOST=0.0.0.0
API_PORT=7000
YOLO_MODEL_PATH=./models/yolo_best.pt
USE_LEAF_SEGMENTATION=true
USE_LLM_RECOMMENDATIONS=false
```

## Verify Artifacts

```bash
cd ml_service/tomato
python scripts/verify_artifacts.py
```

The verification script should be kept aligned with the YOLO runtime artifacts.

# ML Service

The active ML service for this repository is the tomato disease detector in `ml_service/tomato`.

Legacy cardiopulmonary/clinical modules may still exist in sibling folders while the repository is being cleaned up, but they are not part of the current app path, Docker image, backend API contract, or frontend workflow.

## Active Service

```bash
cd ml_service/tomato
pip install -r requirements.txt
python server.py
```

Default URL:

- Health: `http://localhost:7000/health`
- Classification: `POST http://localhost:7000/api/classify`

## Required Artifacts

- `tomato/models/best_model.pth`
- `tomato/models/class_mapping.json`
- `tomato/data/recommendations.json`

Optional but recommended:

- `tomato/models/evaluation_results.json`
- `tomato/models/confusion_matrix.png`
- `tomato/models/training_history.png`
- `tomato/MODEL_CARD.md`

## Verify Artifacts

```bash
python tomato/scripts/verify_artifacts.py
```

The script checks that model, class mapping, recommendation data, and evaluation metadata are present and internally consistent.

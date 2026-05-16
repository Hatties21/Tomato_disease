# Tomato Disease Model Card

## Status

This is the active model card for the tomato disease classifier used by `ml_service/tomato`.

Current artifact set:

- Model checkpoint: `models/best_model.pth`
- Class mapping: `models/class_mapping.json`
- Recommendation data: `data/recommendations.json`
- Evaluation summary: `models/evaluation_results.json`
- Visual artifacts: `models/confusion_matrix.png`, `models/training_history.png`

## Intended Use

The model supports tomato leaf disease screening from single leaf images. It is intended for decision support and triage, not as a replacement for agronomist inspection.

Supported classes:

1. `Bacterial_Spot`
2. `Early_Blight`
3. `Healthy`
4. `Late_Blight`
5. `Leaf_Mold`
6. `Mosaic_Virus`
7. `Septoria_Leaf_Spot`
8. `Spider_Mites`
9. `Target_Spot`
10. `Yellow_Leaf_Curl_Virus`

## Model And Inputs

- Architecture: `densenet121` by default, configurable through `MODEL_ARCHITECTURE`.
- Input size: `224x224`.
- Normalization: ImageNet mean/std from `config.py`.
- Runtime device: `DEVICE=auto` by default.
- API endpoint: `POST /api/classify` on the ML service.

## Training Data

The current class mapping records the dataset as `PlantVillage (organized)` with anti-shortcut augmentation:

- background replacement
- CutMix
- random erasing
- label smoothing

The roadmap recommends adding a real-world tomato validation set before making field-performance claims, because PlantVillage-style images can overestimate performance on controlled backgrounds.

Dataset reproducibility should be tracked with `data/dataset_manifest.json`. Generate it after adding train/val/test folders:

```bash
python scripts/build_dataset_manifest.py --dataset-root data/plantvillage
```

If filenames encode original leaf or capture IDs, pass `--group-regex` with a named group called `group` so the manifest can detect possible train/val/test leakage:

```bash
python scripts/build_dataset_manifest.py --group-regex "^(?P<group>[^_]+)"
```

## Evaluation Snapshot

The available `models/evaluation_results.json` reports:

- Overall accuracy: `96.44%`
- Total samples: `450`
- Correct predictions: `434`
- Average confidence: `97.60%`
- Average confidence on incorrect predictions: `82.95%`

Most common confusions in the available evaluation file:

- `Early_blight` predicted as `Leaf_Mold`: `5`
- `Leaf_Mold` predicted as `Early_blight`: `3`
- `healthy` predicted as `Leaf_Mold`: `2`

Important caveat: `best_model.pth` and `class_mapping.json` are newer than `evaluation_results.json` in the current checkout. Treat the evaluation file as the best available snapshot, not a fully verified metric for the exact current checkpoint, until evaluation is rerun.

`evaluate_model.py` has been updated to load `models/class_mapping.json`, accept canonical or legacy PlantVillage folder names, and write metadata for the checkpoint, class mapping, architecture, device, and dataset path. Rerun it with a real test folder before publishing final metrics:

```bash
python evaluate_model.py --test-data data/plantvillage/test
```

The updated evaluation script also writes:

- `models/classification_report.json`
- `models/classification_report.csv`
- `models/confusion_matrix.csv`
- `models/confusion_matrix.png`
- `models/calibration_curve.json`
- `models/reliability_diagram.png`

Use `--skip-plots` if running in a minimal environment without plotting libraries.

## Reliability Features

The current inference path includes:

- top-3 predictions
- confidence calibration metadata
- image quality checks
- out-of-distribution checks
- Grad-CAM heatmap generation
- treatment/prevention recommendations by class

## Known Limitations

- Performance is primarily validated on organized PlantVillage-style data.
- Real field images with cluttered backgrounds, mixed disease symptoms, lighting issues, or multiple leaves may reduce accuracy.
- Some visually similar classes are confused, especially `Early_Blight` and `Leaf_Mold`.
- Recommendations are general guidance and should be reviewed against local agricultural extension guidance before field use.

## Required Follow-Up

- Rerun evaluation against the exact current checkpoint and class mapping.
- Generate and commit `data/dataset_manifest.json` for the exact train/val/test split.
- Save classification report and reliability/calibration curve from the rerun evaluation.
- Add real-world validation data.
- Track Grad-CAM focus quality so heatmaps stay on leaf/lesion regions instead of background.

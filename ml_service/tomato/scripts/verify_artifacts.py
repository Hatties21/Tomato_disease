"""Verify tomato ML artifacts without importing heavyweight ML libraries."""

from __future__ import annotations

import json
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

EXPECTED_CLASSES = [
    "Bacterial_Spot",
    "Early_Blight",
    "Healthy",
    "Late_Blight",
    "Leaf_Mold",
    "Mosaic_Virus",
    "Septoria_Leaf_Spot",
    "Spider_Mites",
    "Target_Spot",
    "Yellow_Leaf_Curl_Virus",
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def check_file(path: Path, label: str, required: bool = True) -> bool:
    exists = path.exists()
    if exists:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"OK   {label}: {path.relative_to(BASE_DIR)} ({size_mb:.2f} MB)")
        return True

    level = "FAIL" if required else "WARN"
    print(f"{level} {label}: missing {path.relative_to(BASE_DIR)}")
    return not required


def resolve_artifact_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else BASE_DIR / path


def main() -> int:
    ok = True

    model_path = MODELS_DIR / "best_model.pth"
    mapping_path = MODELS_DIR / "class_mapping.json"
    recommendations_path = DATA_DIR / "recommendations.json"
    manifest_path = DATA_DIR / "dataset_manifest.json"
    evaluation_path = MODELS_DIR / "evaluation_results.json"
    model_card_path = BASE_DIR / "MODEL_CARD.md"

    ok &= check_file(model_path, "model checkpoint")
    ok &= check_file(mapping_path, "class mapping")
    ok &= check_file(recommendations_path, "recommendations")
    check_file(manifest_path, "dataset manifest", required=False)
    check_file(evaluation_path, "evaluation summary", required=False)
    check_file(model_card_path, "model card", required=False)

    if mapping_path.exists():
        mapping = load_json(mapping_path)
        class_names = mapping.get("class_names", [])
        if class_names == EXPECTED_CLASSES:
            print("OK   class order matches expected tomato API order")
        else:
            ok = False
            print("FAIL class order does not match expected tomato API order")
            print(f"     actual:   {class_names}")
            print(f"     expected: {EXPECTED_CLASSES}")

    if recommendations_path.exists():
        recommendations = load_json(recommendations_path)
        missing = [name for name in EXPECTED_CLASSES if name not in recommendations]
        if not missing:
            print("OK   recommendations cover all expected classes")
        else:
            ok = False
            print(f"FAIL recommendations missing classes: {', '.join(missing)}")

    if evaluation_path.exists():
        evaluation = load_json(evaluation_path)
        accuracy = evaluation.get("overall_accuracy")
        total = evaluation.get("total_samples")
        if accuracy is not None and total:
            print(f"OK   evaluation snapshot: accuracy={accuracy:.2f}% samples={total}")
        else:
            ok = False
            print("FAIL evaluation_results.json missing overall_accuracy or total_samples")

        if model_path.exists() and evaluation_path.stat().st_mtime < model_path.stat().st_mtime:
            print("WARN evaluation summary is older than best_model.pth; rerun evaluation before claiming final metrics")
        if mapping_path.exists() and evaluation_path.stat().st_mtime < mapping_path.stat().st_mtime:
            print("WARN evaluation summary is older than class_mapping.json; verify class order before reporting metrics")

        metadata = evaluation.get("metadata")
        if not metadata:
            print("WARN evaluation summary has no metadata; rerun evaluate_model.py to record checkpoint, class mapping, and dataset path")
        else:
            for artifact_name, artifact_path in (metadata.get("artifact_paths") or {}).items():
                resolved = resolve_artifact_path(artifact_path)
                if resolved.exists():
                    print(f"OK   evaluation artifact {artifact_name}: {artifact_path}")
                else:
                    print(f"WARN evaluation artifact {artifact_name} missing: {artifact_path}")

        if "classification_report" not in evaluation:
            print("WARN evaluation summary lacks classification_report; rerun evaluate_model.py")
        if "calibration" not in evaluation:
            print("WARN evaluation summary lacks calibration metrics; rerun evaluate_model.py")
        if "top_k_accuracy" not in evaluation:
            print("WARN evaluation summary lacks top-k accuracy; rerun evaluate_model.py")

        per_class = evaluation.get("per_class_accuracy") or {}
        plantvillage_keys = [name for name in per_class if name.startswith("Tomato___")]
        if plantvillage_keys:
            print("WARN evaluation summary uses original PlantVillage class names; rerun evaluate_model.py for canonical class names")

    if manifest_path.exists():
        manifest = load_json(manifest_path)
        manifest_classes = manifest.get("classes", [])
        if manifest_classes == EXPECTED_CLASSES:
            print("OK   dataset manifest class order matches expected tomato API order")
        else:
            ok = False
            print("FAIL dataset manifest class order does not match expected tomato API order")

        total_images = (manifest.get("summary") or {}).get("total_images", 0)
        if total_images:
            print(f"OK   dataset manifest records {total_images} images")
        else:
            print("WARN dataset manifest records no images")

        warnings = manifest.get("warnings") or []
        for warning in warnings:
            print(f"WARN manifest {warning.get('code', 'UNKNOWN')}: {warning.get('message', '')}")
    else:
        print("WARN dataset manifest missing; run scripts/build_dataset_manifest.py after adding train/val/test data")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

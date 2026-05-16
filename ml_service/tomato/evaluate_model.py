"""Evaluate the active tomato disease classifier on an ImageFolder test set.

The script is intentionally artifact-aware:
- loads class order from models/class_mapping.json
- accepts canonical or legacy PlantVillage folder names
- writes checkpoint/dataset metadata into evaluation_results.json
- writes classification, confusion, and calibration artifacts

Example:
    python evaluate_model.py --test-data data/plantvillage/test
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_model.pth"
DEFAULT_MAPPING_PATH = BASE_DIR / "models" / "class_mapping.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "models" / "evaluation_results.json"
DEFAULT_ARTIFACTS_DIR = BASE_DIR / "models"
DEFAULT_TEST_PATHS = [
    BASE_DIR / "data" / "plantvillage" / "test",
    BASE_DIR / "data" / "side_prepared" / "test",
]

LEGACY_CLASS_MAP = {
    "Tomato___Bacterial_spot": "Bacterial_Spot",
    "Tomato___Early_blight": "Early_Blight",
    "Tomato___healthy": "Healthy",
    "Tomato___Late_blight": "Late_Blight",
    "Tomato___Leaf_Mold": "Leaf_Mold",
    "Tomato___Tomato_mosaic_virus": "Mosaic_Virus",
    "Tomato___Septoria_leaf_spot": "Septoria_Leaf_Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider_Mites",
    "Tomato___Target_Spot": "Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow_Leaf_Curl_Virus",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tomato disease model")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--test-data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--architecture", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def resolve_test_path(path: Path | None) -> Path:
    if path is not None:
        resolved = path if path.is_absolute() else BASE_DIR / path
        if not resolved.exists():
            raise FileNotFoundError(f"Test dataset not found: {resolved}")
        return resolved

    for candidate in DEFAULT_TEST_PATHS:
        if candidate.exists():
            return candidate

    options = ", ".join(str(p.relative_to(BASE_DIR)) for p in DEFAULT_TEST_PATHS)
    raise FileNotFoundError(
        "No default test dataset found. Pass --test-data explicitly. "
        f"Checked: {options}"
    )


def load_class_mapping(path: Path) -> tuple[list[str], dict[str, int], dict]:
    if not path.exists():
        raise FileNotFoundError(f"Class mapping not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)

    class_names = mapping.get("class_names")
    class_to_idx = mapping.get("class_to_idx")
    if not class_names or not class_to_idx:
        raise ValueError("class_mapping.json must contain class_names and class_to_idx")

    return class_names, {str(k): int(v) for k, v in class_to_idx.items()}, mapping


def canonicalize_dataset_class(name: str) -> str:
    if name in LEGACY_CLASS_MAP:
        return LEGACY_CLASS_MAP[name]
    return name


def build_dataset_label_map(dataset_classes: list[str], class_to_idx: dict[str, int]) -> list[int]:
    label_map = []
    unknown = []

    for class_name in dataset_classes:
        canonical = canonicalize_dataset_class(class_name)
        if canonical not in class_to_idx:
            unknown.append(class_name)
            continue
        label_map.append(class_to_idx[canonical])

    if unknown:
        raise ValueError(
            "Dataset contains classes not present in class_mapping.json: "
            + ", ".join(unknown)
        )

    return label_map


def create_model(architecture: str, num_classes: int) -> nn.Module:
    if architecture == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif architecture == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return model


def load_model(path: Path, architecture: str, num_classes: int, device: torch.device) -> nn.Module:
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    model = create_model(architecture, num_classes)
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_test_data(test_path: Path, batch_size: int) -> tuple[DataLoader, datasets.ImageFolder]:
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(test_path, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return loader, dataset


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    label_map: list[int],
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    predictions = []
    labels = []
    confidences = []
    probabilities_all = []
    correct = 0
    total = 0

    label_map_tensor = torch.tensor(label_map, dtype=torch.long, device=device)

    with torch.no_grad():
        for images, dataset_labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            dataset_labels = dataset_labels.to(device)
            model_labels = label_map_tensor[dataset_labels]

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            batch_confidences, batch_predictions = probabilities.max(1)

            predictions.extend(batch_predictions.cpu().numpy())
            labels.extend(model_labels.cpu().numpy())
            confidences.extend(batch_confidences.cpu().numpy())
            probabilities_all.extend(probabilities.cpu().numpy())

            total += model_labels.size(0)
            correct += batch_predictions.eq(model_labels).sum().item()

    accuracy = 100.0 * correct / total if total else 0.0
    return (
        accuracy,
        np.array(predictions),
        np.array(labels),
        np.array(confidences),
        np.array(probabilities_all),
    )


def calculate_per_class_accuracy(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> dict:
    per_class = {}
    for idx, class_name in enumerate(class_names):
        mask = labels == idx
        if not mask.any():
            per_class[class_name] = {"accuracy": None, "correct": 0, "total": 0}
            continue
        correct = int((predictions[mask] == labels[mask]).sum())
        total = int(mask.sum())
        per_class[class_name] = {
            "accuracy": float(100.0 * correct / total),
            "correct": correct,
            "total": total,
        }
    return per_class


def calculate_confusion_pairs(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> list[dict]:
    pairs = []
    for true_idx, true_class in enumerate(class_names):
        for pred_idx, predicted_class in enumerate(class_names):
            if true_idx == pred_idx:
                continue
            count = int(((labels == true_idx) & (predictions == pred_idx)).sum())
            if count:
                pairs.append(
                    {
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "count": count,
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return pairs


def calculate_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted_label in zip(labels, predictions):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix


def calculate_classification_report(
    confusion_matrix: np.ndarray,
    class_names: list[str],
) -> dict:
    report = {}
    supports = confusion_matrix.sum(axis=1)
    total_support = int(supports.sum())

    precisions = []
    recalls = []
    f1_scores = []
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0

    for idx, class_name in enumerate(class_names):
        tp = int(confusion_matrix[idx, idx])
        fp = int(confusion_matrix[:, idx].sum() - tp)
        fn = int(confusion_matrix[idx, :].sum() - tp)
        support = int(supports[idx])

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support

        report[class_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "support": support,
        }

    accuracy = float(np.trace(confusion_matrix) / total_support) if total_support else 0.0
    report["accuracy"] = accuracy
    report["macro_avg"] = {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1_score": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "support": total_support,
    }
    report["weighted_avg"] = {
        "precision": float(weighted_precision / total_support) if total_support else 0.0,
        "recall": float(weighted_recall / total_support) if total_support else 0.0,
        "f1_score": float(weighted_f1 / total_support) if total_support else 0.0,
        "support": total_support,
    }
    return report


def calculate_top_k_accuracy(
    probabilities: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = (1, 3),
) -> dict:
    if len(labels) == 0:
        return {f"top_{k}": 0.0 for k in ks}

    metrics = {}
    max_k = min(max(ks), probabilities.shape[1])
    top_indices = np.argsort(probabilities, axis=1)[:, -max_k:]
    for k in ks:
        effective_k = min(k, probabilities.shape[1])
        hits = [
            int(label) in row[-effective_k:]
            for label, row in zip(labels, top_indices)
        ]
        metrics[f"top_{k}"] = float(np.mean(hits) * 100.0)
    return metrics


def calculate_calibration(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    bins: int,
) -> dict:
    if bins <= 0:
        raise ValueError("--calibration-bins must be greater than zero")

    correct = predictions == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_stats = []
    expected_calibration_error = 0.0

    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        if index == bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)

        count = int(mask.sum())
        if count:
            accuracy = float(correct[mask].mean())
            avg_confidence = float(confidences[mask].mean())
            expected_calibration_error += (count / len(confidences)) * abs(accuracy - avg_confidence)
        else:
            accuracy = None
            avg_confidence = None

        bin_stats.append(
            {
                "bin": index,
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "accuracy": accuracy,
                "avg_confidence": avg_confidence,
            }
        )

    return {
        "expected_calibration_error": float(expected_calibration_error),
        "bins": bin_stats,
    }


def analyze_confidence(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
) -> dict:
    correct_mask = predictions == labels
    correct_conf = confidences[correct_mask]
    incorrect_conf = confidences[~correct_mask]
    return {
        "avg_confidence": float(confidences.mean() * 100) if len(confidences) else 0.0,
        "avg_correct_confidence": float(correct_conf.mean() * 100) if len(correct_conf) else 0.0,
        "avg_incorrect_confidence": float(incorrect_conf.mean() * 100) if len(incorrect_conf) else 0.0,
    }


def write_confusion_matrix_csv(path: Path, matrix: np.ndarray, class_names: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\predicted", *class_names])
        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name, *[int(value) for value in row]])


def write_classification_report_csv(path: Path, report: dict, class_names: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1_score", "support"])
        for class_name in class_names:
            row = report[class_name]
            writer.writerow([class_name, row["precision"], row["recall"], row["f1_score"], row["support"]])
        for aggregate_name in ("macro_avg", "weighted_avg"):
            row = report[aggregate_name]
            writer.writerow([aggregate_name, row["precision"], row["recall"], row["f1_score"], row["support"]])
        writer.writerow(["accuracy", "", "", report["accuracy"], report["weighted_avg"]["support"]])


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def plot_confusion_matrix(path: Path, matrix: np.ndarray, class_names: list[str]) -> bool:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("WARN matplotlib/seaborn not installed; skipping confusion matrix plot")
        return False

    size = max(8, len(class_names) * 0.9)
    plt.figure(figsize=(size, size))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title("Tomato Disease Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return True


def plot_reliability_diagram(path: Path, calibration: dict) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARN matplotlib not installed; skipping reliability diagram")
        return False

    populated_bins = [item for item in calibration["bins"] if item["count"]]
    confidences = [item["avg_confidence"] for item in populated_bins]
    accuracies = [item["accuracy"] for item in populated_bins]

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    plt.plot(confidences, accuracies, marker="o", label="Model")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(f"Reliability Diagram (ECE={calibration['expected_calibration_error']:.4f})")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return True


def get_architecture(requested: str | None, mapping: dict) -> str:
    if requested:
        return requested
    training_info = mapping.get("training_info") or {}
    return training_info.get("model_architecture") or "densenet121"


def main() -> int:
    args = parse_args()
    model_path = args.model if args.model.is_absolute() else BASE_DIR / args.model
    mapping_path = args.class_mapping if args.class_mapping.is_absolute() else BASE_DIR / args.class_mapping
    output_path = args.output if args.output.is_absolute() else BASE_DIR / args.output
    artifacts_dir = args.artifacts_dir if args.artifacts_dir.is_absolute() else BASE_DIR / args.artifacts_dir
    test_path = resolve_test_path(args.test_data)
    device = resolve_device(args.device)

    class_names, class_to_idx, mapping = load_class_mapping(mapping_path)
    architecture = get_architecture(args.architecture, mapping)

    print("=" * 80)
    print("TOMATO MODEL EVALUATION")
    print("=" * 80)
    print(f"Model:       {model_path}")
    print(f"Classes:     {mapping_path}")
    print(f"Test data:   {test_path}")
    print(f"Architecture:{architecture}")
    print(f"Device:      {device}")

    loader, dataset = load_test_data(test_path, args.batch_size)
    label_map = build_dataset_label_map(dataset.classes, class_to_idx)

    model = load_model(model_path, architecture, len(class_names), device)
    accuracy, predictions, labels, confidences, probabilities = evaluate(model, loader, label_map, device)

    correct_predictions = int((predictions == labels).sum())
    per_class_accuracy = calculate_per_class_accuracy(predictions, labels, class_names)
    confusion_pairs = calculate_confusion_pairs(predictions, labels, class_names)
    confusion_matrix = calculate_confusion_matrix(predictions, labels, len(class_names))
    classification_report = calculate_classification_report(confusion_matrix, class_names)
    confidence_stats = analyze_confidence(confidences, predictions, labels)
    top_k_accuracy = calculate_top_k_accuracy(probabilities, labels)
    calibration = calculate_calibration(confidences, predictions, labels, args.calibration_bins)

    results = {
        "metadata": {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "model_path": display_path(model_path),
            "model_mtime": datetime.fromtimestamp(model_path.stat().st_mtime, timezone.utc).isoformat(),
            "class_mapping_path": display_path(mapping_path),
            "class_mapping_mtime": datetime.fromtimestamp(mapping_path.stat().st_mtime, timezone.utc).isoformat(),
            "test_data_path": display_path(test_path),
            "architecture": architecture,
            "device": str(device),
            "dataset_classes": dataset.classes,
            "model_classes": class_names,
            "artifact_paths": {
                "classification_report_json": display_path(artifacts_dir / "classification_report.json"),
                "classification_report_csv": display_path(artifacts_dir / "classification_report.csv"),
                "confusion_matrix_csv": display_path(artifacts_dir / "confusion_matrix.csv"),
                "confusion_matrix_png": display_path(artifacts_dir / "confusion_matrix.png"),
                "calibration_curve_json": display_path(artifacts_dir / "calibration_curve.json"),
                "reliability_diagram_png": display_path(artifacts_dir / "reliability_diagram.png"),
            },
        },
        "overall_accuracy": float(accuracy),
        "total_samples": int(len(labels)),
        "correct_predictions": correct_predictions,
        "per_class_accuracy": per_class_accuracy,
        "confusion_pairs": confusion_pairs[:20],
        "confidence_stats": confidence_stats,
        "top_k_accuracy": top_k_accuracy,
        "calibration": calibration,
        "classification_report": classification_report,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    save_json(output_path, results)
    save_json(artifacts_dir / "classification_report.json", classification_report)
    save_json(artifacts_dir / "calibration_curve.json", calibration)
    write_classification_report_csv(artifacts_dir / "classification_report.csv", classification_report, class_names)
    write_confusion_matrix_csv(artifacts_dir / "confusion_matrix.csv", confusion_matrix, class_names)

    plot_outputs = []
    if not args.skip_plots:
        if plot_confusion_matrix(artifacts_dir / "confusion_matrix.png", confusion_matrix, class_names):
            plot_outputs.append(artifacts_dir / "confusion_matrix.png")
        if plot_reliability_diagram(artifacts_dir / "reliability_diagram.png", calibration):
            plot_outputs.append(artifacts_dir / "reliability_diagram.png")

    print("\nResults")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Top-3:    {top_k_accuracy['top_3']:.2f}%")
    print(f"ECE:      {calibration['expected_calibration_error']:.4f}")
    print(f"Correct:  {correct_predictions}/{len(labels)}")
    print(f"Saved:    {output_path}")
    print(f"Artifacts:{artifacts_dir}")
    if plot_outputs:
        print("Plots:    " + ", ".join(display_path(path) for path in plot_outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a reproducible manifest for tomato ImageFolder datasets.

The manifest records split, canonical class, label index, file hash, and a
group id for leakage checks. It does not move or modify dataset files.

Examples:
    python scripts/build_dataset_manifest.py
    python scripts/build_dataset_manifest.py --dataset-root data/plantvillage
    python scripts/build_dataset_manifest.py --group-regex "^(?P<group>[^_]+)"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = BASE_DIR / "data" / "plantvillage"
DEFAULT_CLASS_MAPPING = BASE_DIR / "models" / "class_mapping.json"
DEFAULT_OUTPUT = BASE_DIR / "data" / "dataset_manifest.json"
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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

PLANTVILLAGE_CLASS_MAP = {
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
    parser = argparse.ArgumentParser(description="Build tomato dataset manifest")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_CLASS_MAPPING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-regex",
        default=None,
        help="Optional regex with a named group 'group' applied to filename stems.",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="Skip SHA256 hashing for faster dry runs on very large datasets.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else BASE_DIR / path


def load_class_mapping(path: Path) -> tuple[list[str], dict[str, int]]:
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            mapping = json.load(handle)
        class_names = mapping.get("class_names") or EXPECTED_CLASSES
        class_to_idx = mapping.get("class_to_idx") or {
            name: idx for idx, name in enumerate(class_names)
        }
        return class_names, {str(k): int(v) for k, v in class_to_idx.items()}

    return EXPECTED_CLASSES, {name: idx for idx, name in enumerate(EXPECTED_CLASSES)}


def canonicalize_class(name: str) -> str:
    return PLANTVILLAGE_CLASS_MAP.get(name, name)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_group_id(path: Path, canonical_class: str, group_pattern: re.Pattern | None) -> str:
    stem = path.stem
    if group_pattern:
        match = group_pattern.search(stem)
        if match and "group" in match.groupdict():
            return f"{canonical_class}:{match.group('group')}"
    return f"{canonical_class}:{stem}"


def find_split_dirs(dataset_root: Path) -> dict[str, Path]:
    split_dirs = {split: dataset_root / split for split in SPLITS}
    existing = {split: path for split, path in split_dirs.items() if path.exists()}
    if existing:
        return existing
    raise FileNotFoundError(
        f"No split directories found under {dataset_root}. Expected one of: "
        + ", ".join(SPLITS)
    )


def iter_image_files(split_dir: Path):
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield class_dir.name, path


def build_manifest(args: argparse.Namespace) -> dict:
    dataset_root = resolve_path(args.dataset_root)
    class_mapping = resolve_path(args.class_mapping)
    output_path = resolve_path(args.output)
    class_names, class_to_idx = load_class_mapping(class_mapping)
    split_dirs = find_split_dirs(dataset_root)
    group_pattern = re.compile(args.group_regex) if args.group_regex else None

    records = []
    warnings = []
    seen_groups_by_split = defaultdict(set)
    unknown_classes = set()

    for split, split_dir in split_dirs.items():
        for source_class, image_path in iter_image_files(split_dir):
            canonical_class = canonicalize_class(source_class)
            if canonical_class not in class_to_idx:
                unknown_classes.add(source_class)
                continue

            group_id = infer_group_id(image_path, canonical_class, group_pattern)
            seen_groups_by_split[split].add(group_id)

            rel_path = image_path.relative_to(dataset_root).as_posix()
            record = {
                "split": split,
                "class_name": canonical_class,
                "label": class_to_idx[canonical_class],
                "source_class_name": source_class,
                "relative_path": rel_path,
                "size_bytes": image_path.stat().st_size,
                "group_id": group_id,
            }
            if not args.no_hash:
                record["sha256"] = sha256_file(image_path)
            records.append(record)

    if unknown_classes:
        warnings.append(
            {
                "code": "UNKNOWN_CLASSES",
                "message": "Some dataset folders are not present in class_mapping.json",
                "classes": sorted(unknown_classes),
            }
        )

    for left in SPLITS:
        for right in SPLITS:
            if left >= right:
                continue
            overlap = seen_groups_by_split[left] & seen_groups_by_split[right]
            if overlap:
                warnings.append(
                    {
                        "code": "GROUP_OVERLAP",
                        "message": f"Potential leakage: groups appear in both {left} and {right}",
                        "splits": [left, right],
                        "count": len(overlap),
                        "examples": sorted(overlap)[:20],
                    }
                )

    count_by_split = Counter(record["split"] for record in records)
    count_by_class = Counter(record["class_name"] for record in records)
    count_by_split_class = defaultdict(Counter)
    for record in records:
        count_by_split_class[record["split"]][record["class_name"]] += 1

    missing_classes = [name for name in class_names if count_by_class[name] == 0]
    if missing_classes:
        warnings.append(
            {
                "code": "MISSING_CLASSES",
                "message": "No images found for some expected classes",
                "classes": missing_classes,
            }
        )

    manifest = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_root": str(dataset_root),
            "class_mapping": str(class_mapping),
            "output_path": str(output_path),
            "seed": args.seed,
            "hash_algorithm": None if args.no_hash else "sha256",
            "grouping_strategy": args.group_regex or "class_name + filename stem",
            "image_extensions": sorted(IMAGE_EXTENSIONS),
        },
        "classes": class_names,
        "class_to_idx": class_to_idx,
        "summary": {
            "total_images": len(records),
            "by_split": dict(sorted(count_by_split.items())),
            "by_class": {name: count_by_class[name] for name in class_names},
            "by_split_class": {
                split: {name: count_by_split_class[split][name] for name in class_names}
                for split in SPLITS
                if split in split_dirs
            },
        },
        "warnings": warnings,
        "files": records,
    }
    return manifest


def main() -> int:
    args = parse_args()
    output_path = resolve_path(args.output)
    try:
        manifest = build_manifest(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"OK   manifest written: {output_path}")
    print(f"OK   total images: {manifest['summary']['total_images']}")
    for warning in manifest["warnings"]:
        print(f"WARN {warning['code']}: {warning['message']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

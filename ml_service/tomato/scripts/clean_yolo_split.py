"""Create a cleaned YOLO detection split without modifying the source dataset.

The cleaner removes cross-split leakage by assigning every source image group to
one split only. It is designed for Roboflow-style filenames that end in
``.rf.<hash>`` and keeps matching image/label pairs together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    split: str
    image_path: Path
    label_path: Path
    stem: str
    group_key: str
    image_hash: str


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean a YOLO detection dataset by removing split leakage."
    )
    parser.add_argument("--src", required=True, type=Path, help="Source dataset root")
    parser.add_argument("--dst", required=True, type=Path, help="Output dataset root")
    parser.add_argument(
        "--copy-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="Use hardlinks when possible to save disk space, or full file copies.",
    )
    return parser.parse_args()


def canonical_group_key(stem: str) -> str:
    """Return a stable source-image key for common Roboflow filenames."""
    key = re.sub(r"\.rf\.[^.]+$", "", stem)
    key = re.sub(r"_(flipLR|flipUD|flipHV|flip|rot\d+|rotate\d+)(?=(_|$))", "", key)
    return key


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_samples(root: Path) -> list[Sample]:
    samples: list[Sample] = []
    missing_labels: list[str] = []

    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")

        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                missing_labels.append(str(image_path.relative_to(root)))
                continue
            samples.append(
                Sample(
                    split=split,
                    image_path=image_path,
                    label_path=label_path,
                    stem=image_path.stem,
                    group_key=canonical_group_key(image_path.stem),
                    image_hash=sha256_file(image_path),
                )
            )

    if missing_labels:
        preview = "\n".join(missing_labels[:20])
        raise RuntimeError(f"Images missing labels: {len(missing_labels)}\n{preview}")

    return samples


def choose_split(samples: list[Sample]) -> str:
    """Assign a group to a single split.

    Priority intentionally keeps train-contaminating groups in train, so validation
    and test become cleaner instead of preserving every contaminated eval sample.
    """
    split_counts = Counter(sample.split for sample in samples)
    for split in SPLITS:
        if split_counts[split]:
            return split
    raise ValueError("Cannot choose split for empty sample group")


def ensure_empty_destination(dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(
            f"Destination already exists: {dst}\n"
            "Choose a new --dst path or remove it manually after reviewing."
        )
    for split in SPLITS:
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)


def transfer_file(src: Path, dst: Path, copy_mode: str) -> str:
    if copy_mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy"
    shutil.copy2(src, dst)
    return "copy"


def read_class_names(data_yaml: Path) -> list[str]:
    text = data_yaml.read_text(encoding="utf-8")
    match = re.search(r"names:\s*\[(.*?)\]", text, re.S)
    if not match:
        return []
    return [
        item.strip().strip("'\"")
        for item in match.group(1).split(",")
        if item.strip()
    ]


def count_label_objects(dst: Path, num_classes: int) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_counts = {str(index): 0 for index in range(num_classes)}
        for label_path in (dst / split / "labels").glob("*.txt"):
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                class_id = int(parts[0])
                split_counts[str(class_id)] += 1
        counts[split] = split_counts
    return counts


def main() -> int:
    args = parse_args()
    src = args.src.resolve()
    dst = args.dst.resolve()

    samples = collect_samples(src)
    ensure_empty_destination(dst)

    by_group: dict[str, list[int]] = defaultdict(list)
    by_hash: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        by_group[sample.group_key].append(index)
        by_hash[sample.image_hash].append(index)

    dsu = DisjointSet(len(samples))
    for indexes in list(by_group.values()) + list(by_hash.values()):
        first = indexes[0]
        for index in indexes[1:]:
            dsu.union(first, index)

    by_component: dict[int, list[int]] = defaultdict(list)
    for index in range(len(samples)):
        by_component[dsu.find(index)].append(index)

    chosen_by_component = {
        component: choose_split([samples[index] for index in component_indexes])
        for component, component_indexes in by_component.items()
    }

    copied = []
    removed = []
    transfer_modes = Counter()
    for index, sample in enumerate(samples):
        component = dsu.find(index)
        chosen_split = chosen_by_component[component]
        if sample.split != chosen_split:
            removed.append(
                {
                    "source_split": sample.split,
                    "kept_split": chosen_split,
                    "stem": sample.stem,
                    "group_key": sample.group_key,
                    "image_hash": sample.image_hash,
                    "reason": "cross_split_component",
                }
            )
            continue

        target_image = dst / sample.split / "images" / sample.image_path.name
        target_label = dst / sample.split / "labels" / sample.label_path.name
        transfer_modes[transfer_file(sample.image_path, target_image, args.copy_mode)] += 1
        transfer_modes[transfer_file(sample.label_path, target_label, args.copy_mode)] += 1
        copied.append(sample)

    for file_name in ("data.yaml", "merge_report.txt"):
        source_file = src / file_name
        if source_file.exists():
            shutil.copy2(source_file, dst / file_name)

    class_names = read_class_names(dst / "data.yaml")
    copied_by_hash: dict[str, set[str]] = defaultdict(set)
    copied_by_group: dict[str, set[str]] = defaultdict(set)
    for sample in copied:
        copied_by_hash[sample.image_hash].add(sample.split)
        copied_by_group[sample.group_key].add(sample.split)

    report = {
        "source": str(src),
        "destination": str(dst),
        "copy_mode_requested": args.copy_mode,
        "transfer_modes": dict(transfer_modes),
        "input_images": len(samples),
        "output_images": len(copied),
        "removed_images": len(removed),
        "groups_total": len(by_group),
        "groups_seen_in_multiple_splits_before": sum(
            1 for indexes in by_group.values()
            if len({samples[index].split for index in indexes}) > 1
        ),
        "exact_hashes_seen_in_multiple_splits_before": sum(
            1 for indexes in by_hash.values()
            if len({samples[index].split for index in indexes}) > 1
        ),
        "components_total": len(by_component),
        "components_seen_in_multiple_splits_before": sum(
            1 for indexes in by_component.values()
            if len({samples[index].split for index in indexes}) > 1
        ),
        "groups_seen_in_multiple_splits_after": sum(
            1 for splits in copied_by_group.values() if len(splits) > 1
        ),
        "exact_hashes_seen_in_multiple_splits_after": sum(
            1 for splits in copied_by_hash.values() if len(splits) > 1
        ),
        "images_by_split_before": Counter(sample.split for sample in samples),
        "images_by_split_after": Counter(sample.split for sample in copied),
        "objects_by_split_after": count_label_objects(dst, len(class_names)),
        "class_names": class_names,
        "removed_preview": removed[:100],
    }

    report_path = dst / "clean_split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

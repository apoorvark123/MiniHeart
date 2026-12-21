"""Grouped, stratified 70/15/15 train/validation/test splitting.

Prevents data leakage by keeping all recordings/segments from the same patient
(or base recording ID when patient IDs are unavailable) in a single split while
preserving class balance as closely as possible.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    DEFAULT_FEATURES_FILE,
    DEFAULT_SPLITS_FILE,
    LABEL_MAP,
    RESULTS_DIR,
    ProjectConfig,
)


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {total:.6f}"
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")


def create_grouped_stratified_split(
    labels: np.ndarray,
    groups: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sample indices into train/val/test without group leakage.

    Args:
        labels: 1D binary integer array (0=Normal, 1=Abnormal).
        groups: 1D array of patient/recording group identifiers.
        train_ratio: Target fraction for training set (default 0.70).
        val_ratio: Target fraction for validation set (default 0.15).
        test_ratio: Target fraction for test set (default 0.15).
        random_seed: Fixed random seed for reproducibility.

    Returns:
        (train_idx, val_idx, test_idx) as sorted 1D integer numpy arrays.
    """
    _validate_ratios(train_ratio, val_ratio, test_ratio)

    labels = np.asarray(labels, dtype=np.int32)
    groups = np.asarray(groups, dtype=str)
    if labels.shape[0] != groups.shape[0]:
        raise ValueError("`labels` and `groups` must have the same length.")

    unique_groups = np.unique(groups)
    if unique_groups.size < 3:
        raise ValueError(
            f"Need at least 3 distinct groups for train/val/test split, found {unique_groups.size}."
        )

    rng = np.random.default_rng(random_seed)
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    split_names = ("train", "val", "test")

    # Map each group -> indices and dominant class label
    group_to_indices: Dict[str, List[int]] = {}
    group_to_label: Dict[str, int] = {}
    for g in unique_groups:
        idxs = np.where(groups == g)[0].tolist()
        group_to_indices[g] = idxs
        cls_vals, cls_counts = np.unique(labels[idxs], return_counts=True)
        group_to_label[g] = int(cls_vals[np.argmax(cls_counts)])

    # Group the groups by class label
    class_to_groups: Dict[int, List[str]] = {}
    for g, cls_label in group_to_label.items():
        class_to_groups.setdefault(cls_label, []).append(g)

    assigned_groups: Dict[str, List[str]] = {name: [] for name in split_names}

    for cls_label in sorted(class_to_groups.keys()):
        cls_groups = list(class_to_groups[cls_label])
        rng.shuffle(cls_groups)
        # Assign larger groups first (within shuffled order) for tighter target ratios
        cls_groups.sort(key=lambda g: len(group_to_indices[g]), reverse=True)

        total_cls_samples = sum(len(group_to_indices[g]) for g in cls_groups)
        target_cls_counts = {
            name: ratios[name] * total_cls_samples for name in split_names
        }
        current_cls_counts = {name: 0 for name in split_names}
        current_group_counts = {name: 0 for name in split_names}

        for g in cls_groups:
            g_size = len(group_to_indices[g])
            # Guarantee every split receives at least one group of this class when possible
            empty_splits = [s for s in split_names if current_group_counts[s] == 0]
            if empty_splits and len(cls_groups) >= 3:
                chosen = max(
                    empty_splits,
                    key=lambda s: target_cls_counts[s] - current_cls_counts[s],
                )
            else:
                # Choose split with largest remaining sample deficit relative to target
                chosen = max(
                    split_names,
                    key=lambda s: (target_cls_counts[s] - current_cls_counts[s])
                    / max(target_cls_counts[s], 1.0),
                )
            assigned_groups[chosen].append(g)
            current_cls_counts[chosen] += g_size
            current_group_counts[chosen] += 1

    split_indices: Dict[str, np.ndarray] = {}
    for name in split_names:
        idxs: List[int] = []
        for g in assigned_groups[name]:
            idxs.extend(group_to_indices[g])
        split_indices[name] = np.sort(np.asarray(idxs, dtype=np.int32))

    # Strict leakage verification
    verify_no_leakage(
        train_idx=split_indices["train"],
        val_idx=split_indices["val"],
        test_idx=split_indices["test"],
        groups=groups,
    )

    return split_indices["train"], split_indices["val"], split_indices["test"]


def verify_no_leakage(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
    recording_ids: Optional[np.ndarray] = None,
) -> None:
    """Assert zero index overlap and zero group overlap across splits."""
    idx_sets = {
        "train": set(map(int, train_idx)),
        "val": set(map(int, val_idx)),
        "test": set(map(int, test_idx)),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if idx_sets[a] & idx_sets[b]:
            raise RuntimeError(f"Index leakage detected between {a} and {b} splits.")

    grp_sets = {
        "train": set(groups[train_idx].tolist()),
        "val": set(groups[val_idx].tolist()),
        "test": set(groups[test_idx].tolist()),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = grp_sets[a] & grp_sets[b]
        if overlap:
            raise RuntimeError(
                f"Patient/group leakage detected between {a} and {b}: {sorted(overlap)[:5]}"
            )

    if recording_ids is not None:
        rec_sets = {
            "train": set(recording_ids[train_idx].tolist()),
            "val": set(recording_ids[val_idx].tolist()),
            "test": set(recording_ids[test_idx].tolist()),
        }
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            rec_overlap = rec_sets[a] & rec_sets[b]
            if rec_overlap:
                raise RuntimeError(
                    f"Recording ID leakage detected between {a} and {b}: {sorted(rec_overlap)[:5]}"
                )


def summarize_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    random_seed: int,
) -> Dict[str, object]:
    """Build a structured summary of sample counts, group counts, and class balance."""
    total_samples = int(len(labels))
    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    summary: Dict[str, object] = {
        "random_seed": int(random_seed),
        "total_samples": total_samples,
        "total_groups": int(len(np.unique(groups))),
        "splits": {},
    }

    splits_dict: Dict[str, Dict[str, object]] = {}
    for name, idxs in splits.items():
        y_split = labels[idxs]
        g_split = groups[idxs]
        n_total = int(len(idxs))
        n_normal = int(np.sum(y_split == 0))
        n_abnormal = int(np.sum(y_split == 1))
        splits_dict[name] = {
            "num_samples": n_total,
            "sample_pct": round(100.0 * n_total / max(total_samples, 1), 2),
            "num_groups": int(len(np.unique(g_split))),
            "normal_count": n_normal,
            "abnormal_count": n_abnormal,
            "normal_pct": round(100.0 * n_normal / max(n_total, 1), 2),
            "abnormal_pct": round(100.0 * n_abnormal / max(n_total, 1), 2),
        }

    summary["splits"] = splits_dict
    summary["label_map"] = {str(k): v for k, v in LABEL_MAP.items()}
    return summary


def save_split_outputs(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    summary: Dict[str, object],
    splits_path: Path = DEFAULT_SPLITS_FILE,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Path]:
    """Persist split indices (.npz) and class-balance summaries (.json and .csv)."""
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        splits_path,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        random_seed=np.int32(summary["random_seed"]),
    )

    summary_json = results_dir / "split_summary.json"
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    summary_csv = results_dir / "split_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "split",
                "num_samples",
                "sample_pct",
                "num_groups",
                "normal_count",
                "abnormal_count",
                "normal_pct",
                "abnormal_pct",
            ]
        )
        for name, stats in summary["splits"].items():  # type: ignore[union-attr]
            writer.writerow(
                [
                    name,
                    stats["num_samples"],
                    stats["sample_pct"],
                    stats["num_groups"],
                    stats["normal_count"],
                    stats["abnormal_count"],
                    stats["normal_pct"],
                    stats["abnormal_pct"],
                ]
            )

    return {
        "splits_npz": splits_path,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
    }


def print_split_summary(summary: Dict[str, object]) -> None:
    print(
        f"\nDataset Split Summary (seed={summary['random_seed']}, "
        f"total={summary['total_samples']} samples, {summary['total_groups']} groups):"
    )
    print(f"  {'Split':<8} {'Samples':>8} {'Pct':>7} {'Groups':>8} {'Normal(0)':>11} {'Abnormal(1)':>13}")
    for name in ("train", "val", "test"):
        s = summary["splits"][name]  # type: ignore[index]
        print(
            f"  {name:<8} {s['num_samples']:>8} {s['sample_pct']:>6.2f}% "
            f"{s['num_groups']:>8} {s['normal_count']:>6} ({s['normal_pct']:>4.1f}%) "
            f"{s['abnormal_count']:>5} ({s['abnormal_pct']:>4.1f}%)"
        )


def run_data_split(
    features_path: Path = DEFAULT_FEATURES_FILE,
    splits_path: Path = DEFAULT_SPLITS_FILE,
    results_dir: Path = RESULTS_DIR,
    config: Optional[ProjectConfig] = None,
) -> Dict[str, object]:
    """Load extracted features archive, create grouped stratified split, and save it."""
    cfg = config or ProjectConfig()
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Features file not found: {features_path}. Run feature_extraction.py first."
        )

    with np.load(features_path, allow_pickle=False) as data:
        labels = data["labels"]
        patient_ids = data["patient_ids"]
        recording_ids = data["recording_ids"]

    groups = patient_ids if len(patient_ids) == len(labels) else recording_ids
    train_idx, val_idx, test_idx = create_grouped_stratified_split(
        labels=labels,
        groups=groups,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        random_seed=cfg.random_seed,
    )
    verify_no_leakage(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        groups=groups,
        recording_ids=recording_ids,
    )

    summary = summarize_splits(
        labels=labels,
        groups=groups,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        random_seed=cfg.random_seed,
    )
    paths = save_split_outputs(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        summary=summary,
        splits_path=splits_path,
        results_dir=results_dir,
    )
    print_split_summary(summary)
    print(f"  Saved split indices : {paths['splits_npz']}")
    print(f"  Saved split summary : {paths['summary_json']}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leak-free grouped stratified 70/15/15 train/val/test splits."
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLITS_FILE)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--train-ratio", type=float, default=ProjectConfig.train_ratio)
    parser.add_argument("--val-ratio", type=float, default=ProjectConfig.val_ratio)
    parser.add_argument("--test-ratio", type=float, default=ProjectConfig.test_ratio)
    parser.add_argument("--seed", type=int, default=ProjectConfig.random_seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )
    run_data_split(
        features_path=args.features,
        splits_path=args.output,
        results_dir=args.results_dir,
        config=cfg,
    )


if __name__ == "__main__":
    main()

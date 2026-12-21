"""Feature extraction pipeline for PhysioNet/CinC 2016 heart sound (PCG) recordings.

Produces fixed-size log-Mel spectrograms and MFCCs, saves numpy feature archives,
metadata CSVs, feature configuration JSON, and example visualization plots.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from src.config import (
    DEFAULT_FEATURE_CONFIG_PATH,
    DEFAULT_FEATURES_FILE,
    DEFAULT_METADATA_CSV,
    LABEL_MAP,
    LABEL_TO_INDEX,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    ProjectConfig,
    ensure_directories,
)

# Regex to strip common segment/chunk suffixes so segments of the same recording
# stay grouped together in the same dataset split.
_SEGMENT_SUFFIX_RE = re.compile(
    r"[_-](?:seg|segment|chunk|part|clip|win|window|slice)[_-]?\d+$",
    re.IGNORECASE,
)


@dataclass
class AudioRecord:
    """Metadata describing a single PCG WAV recording (or segment)."""

    wav_path: Path
    label: int
    recording_id: str
    patient_id: str
    subset: str = "unknown"


def infer_recording_id(file_stem: str) -> str:
    """Infer the base recording ID from a filename stem, stripping segment suffixes."""
    cleaned = file_stem.strip()
    while True:
        updated = _SEGMENT_SUFFIX_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned or file_stem.strip()


def normalize_label(raw_label: object) -> int:
    """Convert raw dataset label strings/numbers to binary 0 (Normal) or 1 (Abnormal)."""
    key = str(raw_label).strip().lower()
    if key in LABEL_TO_INDEX:
        return LABEL_TO_INDEX[key]
    raise ValueError(
        f"Unrecognized label '{raw_label}'. Expected Normal (0/-1) or Abnormal (1/+1)."
    )


def _zscore_normalize(matrix: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = float(np.mean(matrix))
    std = float(np.std(matrix))
    if std < eps:
        return np.zeros_like(matrix, dtype=np.float32)
    return ((matrix - mean) / std).astype(np.float32)


def _pad_or_crop(signal: np.ndarray, target_length: int, mode: str = "center") -> np.ndarray:
    """Ensure a 1D waveform has exact length `target_length` via padding or cropping."""
    length = signal.shape[0]
    if length == target_length:
        return signal.astype(np.float32, copy=False)

    if length < target_length:
        pad_total = target_length - length
        if mode == "center":
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
        elif mode == "start":
            pad_left = 0
            pad_right = pad_total
        else:
            raise ValueError(f"Unsupported pad_crop_mode '{mode}'. Use 'center' or 'start'.")
        return np.pad(signal, (pad_left, pad_right), mode="constant").astype(np.float32)

    # Crop when recording is longer than target_length
    if mode == "center":
        start = (length - target_length) // 2
    elif mode == "start":
        start = 0
    else:
        raise ValueError(f"Unsupported pad_crop_mode '{mode}'. Use 'center' or 'start'.")
    return signal[start : start + target_length].astype(np.float32)


def load_and_standardize_audio(
    wav_path: Path | str,
    target_sr: int = 2000,
    duration_seconds: float = 5.0,
    mode: str = "center",
    peak_normalize: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load a WAV file, convert to mono, resample, normalize, and pad/crop to fixed length."""
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        audio, sr = librosa.load(str(path), sr=None, mono=False)

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        # Handle both (samples, channels) from soundfile and (channels, samples) from librosa
        if audio.shape[1] <= 8 and audio.shape[0] > audio.shape[1]:
            audio = np.mean(audio, axis=1)
        else:
            audio = np.mean(audio, axis=0)
    elif audio.ndim != 1:
        raise ValueError(f"Unexpected audio shape {audio.shape} for {path}")

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    if int(sr) != int(target_sr):
        audio = librosa.resample(y=audio, orig_sr=int(sr), target_sr=int(target_sr))
        sr = int(target_sr)

    if peak_normalize:
        max_abs = float(np.max(np.abs(audio)))
        if max_abs > 1e-8:
            audio = audio / max_abs

    target_length = int(round(target_sr * duration_seconds))
    audio = _pad_or_crop(audio, target_length=target_length, mode=mode)
    return audio.astype(np.float32), int(sr)


def extract_log_mel_spectrogram(
    signal: np.ndarray,
    config: ProjectConfig,
) -> np.ndarray:
    """Compute a fixed-size log-Mel spectrogram (n_mels, expected_frames)."""
    fmax = min(float(config.fmax), float(config.sample_rate) / 2.0)
    mel_power = librosa.feature.melspectrogram(
        y=signal,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max).astype(np.float32)

    if log_mel.shape[1] != config.expected_frames:
        if log_mel.shape[1] < config.expected_frames:
            pad_w = config.expected_frames - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad_w)), mode="edge")
        else:
            log_mel = log_mel[:, : config.expected_frames]

    if config.normalize_features == "per_sample_zscore":
        log_mel = _zscore_normalize(log_mel)
    elif config.normalize_features != "none":
        raise ValueError(
            f"Unsupported normalize_features '{config.normalize_features}'."
        )

    return log_mel.astype(np.float32)


def extract_mfcc(
    signal: np.ndarray,
    config: ProjectConfig,
) -> np.ndarray:
    """Compute fixed-size MFCCs (n_mfcc, expected_frames)."""
    fmax = min(float(config.fmax), float(config.sample_rate) / 2.0)
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=config.sample_rate,
        n_mfcc=config.n_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=fmax,
    ).astype(np.float32)

    if mfcc.shape[1] != config.expected_frames:
        if mfcc.shape[1] < config.expected_frames:
            pad_w = config.expected_frames - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_w)), mode="edge")
        else:
            mfcc = mfcc[:, : config.expected_frames]

    if config.normalize_features == "per_sample_zscore":
        mfcc = _zscore_normalize(mfcc)
    elif config.normalize_features != "none":
        raise ValueError(
            f"Unsupported normalize_features '{config.normalize_features}'."
        )

    return mfcc.astype(np.float32)


def extract_features_from_wav(
    wav_path: Path | str,
    config: Optional[ProjectConfig] = None,
) -> Dict[str, object]:
    """Reusable single-file feature extraction for training and future predictions."""
    cfg = config or ProjectConfig()
    signal, sr = load_and_standardize_audio(
        wav_path=wav_path,
        target_sr=cfg.sample_rate,
        duration_seconds=cfg.duration_seconds,
        mode=cfg.pad_crop_mode,
        peak_normalize=cfg.peak_normalize_audio,
    )
    log_mel = extract_log_mel_spectrogram(signal, cfg)
    mfcc = extract_mfcc(signal, cfg)
    return {
        "signal": signal,
        "sample_rate": sr,
        "log_mel": log_mel,
        "mfcc": mfcc,
    }


def prepare_model_input(
    wav_path: Path | str,
    config: Optional[ProjectConfig] = None,
    config_path: Optional[Path | str] = None,
    feature_type: str = "log_mel",
) -> np.ndarray:
    """Convert a new WAV file into the exact batched CNN input shape (1, H, W, 1).

    This function is designed to be imported directly by the backend teammate.
    """
    if config is not None:
        cfg = config
    elif config_path is not None:
        cfg = ProjectConfig.from_json(config_path)
    elif DEFAULT_FEATURE_CONFIG_PATH.is_file():
        cfg = ProjectConfig.from_json(DEFAULT_FEATURE_CONFIG_PATH)
    else:
        cfg = ProjectConfig()

    if feature_type not in {"log_mel", "mfcc"}:
        raise ValueError(
            f"Unsupported feature_type '{feature_type}'. Expected 'log_mel' or 'mfcc'."
        )

    extracted = extract_features_from_wav(wav_path=wav_path, config=cfg)
    feature = np.asarray(extracted[feature_type], dtype=np.float32)
    expected_shape = cfg.input_shape_for(feature_type)
    batched = feature[np.newaxis, ..., np.newaxis]
    if batched.shape[1:] != expected_shape:
        raise ValueError(
            f"Prepared feature shape {batched.shape[1:]} does not match "
            f"expected model input shape {expected_shape}."
        )
    return batched


def _find_wav_file(data_dir: Path, name: str) -> Optional[Path]:
    candidate = Path(name)
    if candidate.is_file():
        return candidate
    if not candidate.suffix:
        candidate = Path(f"{name}.wav")

    direct = data_dir / candidate
    if direct.is_file():
        return direct

    matches = list(data_dir.rglob(candidate.name))
    return matches[0] if matches else None


def _load_from_physionet_reference(ref_csv: Path, data_dir: Path) -> List[AudioRecord]:
    """Load records from an official PhysioNet/CinC 2016 REFERENCE.csv file."""
    records: List[AudioRecord] = []
    subset_name = ref_csv.parent.name if ref_csv.parent != data_dir else "root"

    with ref_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or len(row) < 2:
                continue
            record_name = row[0].strip()
            raw_label = row[1].strip()
            if record_name.lower() in {"record", "recording_id", "filename", "file"}:
                continue

            wav_path = _find_wav_file(ref_csv.parent, record_name)
            if wav_path is None:
                wav_path = _find_wav_file(data_dir, record_name)
            if wav_path is None:
                continue

            label = normalize_label(raw_label)
            rec_id = infer_recording_id(wav_path.stem)
            records.append(
                AudioRecord(
                    wav_path=wav_path,
                    label=label,
                    recording_id=rec_id,
                    patient_id=rec_id,
                    subset=subset_name,
                )
            )
    return records


def load_records_from_manifest(manifest_csv: Path, data_dir: Path) -> List[AudioRecord]:
    """Load records from a custom CSV manifest created by the preprocessing teammate.

    Accepted header aliases:
      - file path: filename, file, wav_path, path, audio_path
      - label: label, class, target, diagnosis
      - recording id (optional): recording_id, record_id, record
      - patient/group id (optional): patient_id, subject_id, group_id, group
      - subset (optional): subset, source, dataset
    """
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")

    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        sample = fh.read(2048)
        fh.seek(0)
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        # Detect headerless PhysioNet REFERENCE.csv style: "a0001,-1"
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) == 2 and parts[1].lower() in {"-1", "1", "+1", "0"}:
            return _load_from_physionet_reference(manifest_csv, data_dir)

        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Manifest CSV has no header: {manifest_csv}")

        norm_fields = {name.strip().lower(): name for name in reader.fieldnames}

        def pick_col(candidates: Sequence[str]) -> Optional[str]:
            for cand in candidates:
                if cand in norm_fields:
                    return norm_fields[cand]
            return None

        file_col = pick_col(["filename", "file", "wav_path", "path", "audio_path"])
        label_col = pick_col(["label", "class", "target", "diagnosis"])
        rec_col = pick_col(["recording_id", "record_id", "record"])
        pat_col = pick_col(["patient_id", "subject_id", "group_id", "group"])
        sub_col = pick_col(["subset", "source", "dataset"])

        if label_col is None:
            raise ValueError(
                f"Manifest {manifest_csv} must include a label column "
                f"(e.g. 'label', 'class', or 'target'). Found: {reader.fieldnames}"
            )
        if file_col is None and rec_col is None:
            raise ValueError(
                f"Manifest {manifest_csv} must include a filename or recording_id column. "
                f"Found: {reader.fieldnames}"
            )

        records: List[AudioRecord] = []
        missing_count = 0
        for row in reader:
            name_val = (row.get(file_col) if file_col else None) or row.get(rec_col or "")
            if not name_val:
                continue
            wav_path = _find_wav_file(manifest_csv.parent, name_val.strip())
            if wav_path is None:
                wav_path = _find_wav_file(data_dir, name_val.strip())
            if wav_path is None:
                missing_count += 1
                continue

            label = normalize_label(row[label_col])
            raw_rec_id = row[rec_col].strip() if rec_col and row.get(rec_col) else ""
            rec_id = raw_rec_id or infer_recording_id(wav_path.stem)
            raw_pat_id = row[pat_col].strip() if pat_col and row.get(pat_col) else ""
            pat_id = raw_pat_id or rec_id
            subset = (
                row[sub_col].strip()
                if sub_col and row.get(sub_col)
                else wav_path.parent.name
            )
            records.append(
                AudioRecord(
                    wav_path=wav_path,
                    label=label,
                    recording_id=rec_id,
                    patient_id=pat_id,
                    subset=subset,
                )
            )

    if missing_count:
        print(f"[WARNING] Skipped {missing_count} manifest rows with missing WAV files.")
    return records


def discover_records(data_dir: Path, manifest_csv: Optional[Path] = None) -> List[AudioRecord]:
    """Discover labeled PCG WAV recordings from manifest, REFERENCE.csv, or class folders."""
    if manifest_csv is not None:
        return load_records_from_manifest(manifest_csv, data_dir)

    if not data_dir.exists():
        return []

    # 1. Check for official PhysioNet REFERENCE.csv files anywhere inside data_dir
    ref_files = sorted(data_dir.rglob("REFERENCE.csv"))
    if ref_files:
        records: List[AudioRecord] = []
        for ref_csv in ref_files:
            records.extend(_load_from_physionet_reference(ref_csv, data_dir))
        if records:
            return records

    # 2. Check for class subfolders: normal/ and abnormal/
    records = []
    for class_name, label_idx in (("normal", 0), ("abnormal", 1)):
        for folder in data_dir.iterdir():
            if folder.is_dir() and folder.name.lower() == class_name:
                for wav_path in sorted(folder.rglob("*.wav")):
                    rec_id = infer_recording_id(wav_path.stem)
                    records.append(
                        AudioRecord(
                            wav_path=wav_path,
                            label=label_idx,
                            recording_id=rec_id,
                            patient_id=rec_id,
                            subset=folder.name,
                        )
                    )
    return records


def plot_example_features(
    log_mel_features: np.ndarray,
    mfcc_features: np.ndarray,
    labels: np.ndarray,
    recording_ids: np.ndarray,
    config: ProjectConfig,
    output_dir: Path = RESULTS_DIR,
) -> Optional[Path]:
    """Generate side-by-side example plots of log-Mel spectrogram and MFCC features."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(labels) == 0:
        return None

    examples: List[Tuple[int, str]] = []
    for cls_idx, cls_name in LABEL_MAP.items():
        matches = np.where(labels == cls_idx)[0]
        if matches.size > 0:
            examples.append((int(matches[0]), cls_name))

    if not examples:
        return None

    n_rows = len(examples)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4.2 * n_rows), squeeze=False)
    fmax = min(float(config.fmax), float(config.sample_rate) / 2.0)

    for row_idx, (sample_idx, cls_name) in enumerate(examples):
        rec_id = str(recording_ids[sample_idx])

        # Log-Mel spectrogram
        ax_mel = axes[row_idx, 0]
        img_mel = librosa.display.specshow(
            log_mel_features[sample_idx],
            sr=config.sample_rate,
            hop_length=config.hop_length,
            x_axis="time",
            y_axis="mel",
            fmin=config.fmin,
            fmax=fmax,
            ax=ax_mel,
            cmap="magma",
        )
        ax_mel.set_title(f"{cls_name} — Log-Mel Spectrogram ({rec_id})")
        fig.colorbar(img_mel, ax=ax_mel, format="%+.1f")

        # MFCCs
        ax_mfcc = axes[row_idx, 1]
        img_mfcc = librosa.display.specshow(
            mfcc_features[sample_idx],
            sr=config.sample_rate,
            hop_length=config.hop_length,
            x_axis="time",
            ax=ax_mfcc,
            cmap="coolwarm",
        )
        ax_mfcc.set_ylabel("MFCC Coefficient")
        ax_mfcc.set_title(f"{cls_name} — MFCCs ({rec_id})")
        fig.colorbar(img_mfcc, ax=ax_mfcc, format="%+.1f")

    fig.suptitle(
        "Example Heart Sound Features (Normalized)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = output_dir / "example_features_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_feature_extraction(
    data_dir: Path = PROCESSED_DATA_DIR,
    manifest_csv: Optional[Path] = None,
    output_features_path: Path = DEFAULT_FEATURES_FILE,
    output_metadata_csv: Path = DEFAULT_METADATA_CSV,
    feature_config_path: Path = DEFAULT_FEATURE_CONFIG_PATH,
    results_dir: Path = RESULTS_DIR,
    config: Optional[ProjectConfig] = None,
    generate_plots: bool = True,
) -> Dict[str, object]:
    """Run batch feature extraction over all labeled WAV recordings and save outputs."""
    cfg = config or ProjectConfig()
    ensure_directories()

    records = discover_records(data_dir=data_dir, manifest_csv=manifest_csv)
    if not records:
        raise FileNotFoundError(
            f"No labeled WAV recordings found in '{data_dir}'. "
            "Place PhysioNet/CinC 2016 folders (with REFERENCE.csv), "
            "normal/ & abnormal/ subfolders, or pass --manifest path/to/labels.csv. "
            "See README.md for official dataset download and import instructions."
        )

    log_mel_list: List[np.ndarray] = []
    mfcc_list: List[np.ndarray] = []
    labels_list: List[int] = []
    rec_ids: List[str] = []
    patient_ids: List[str] = []
    filenames: List[str] = []
    subsets: List[str] = []
    skipped = 0

    for idx, rec in enumerate(records, start=1):
        try:
            feats = extract_features_from_wav(rec.wav_path, config=cfg)
        except Exception as exc:
            skipped += 1
            print(f"[WARNING] Skipping unreadable file {rec.wav_path}: {exc}")
            continue

        log_mel_list.append(feats["log_mel"])  # type: ignore[arg-type]
        mfcc_list.append(feats["mfcc"])  # type: ignore[arg-type]
        labels_list.append(rec.label)
        rec_ids.append(rec.recording_id)
        patient_ids.append(rec.patient_id)
        filenames.append(str(rec.wav_path))
        subsets.append(rec.subset)

        if idx % 250 == 0 or idx == len(records):
            print(f"Processed {idx}/{len(records)} recordings...")

    if not labels_list:
        raise RuntimeError("No valid WAV files could be processed.")

    log_mel_arr = np.stack(log_mel_list, axis=0).astype(np.float32)
    mfcc_arr = np.stack(mfcc_list, axis=0).astype(np.float32)
    labels_arr = np.asarray(labels_list, dtype=np.int32)
    rec_ids_arr = np.asarray(rec_ids, dtype=str)
    patient_ids_arr = np.asarray(patient_ids, dtype=str)
    filenames_arr = np.asarray(filenames, dtype=str)
    subsets_arr = np.asarray(subsets, dtype=str)

    output_features_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_features_path,
        log_mel=log_mel_arr,
        mfcc=mfcc_arr,
        labels=labels_arr,
        recording_ids=rec_ids_arr,
        patient_ids=patient_ids_arr,
        filenames=filenames_arr,
        subsets=subsets_arr,
    )

    output_metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_metadata_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["index", "recording_id", "patient_id", "label", "label_name", "subset", "filename"]
        )
        for i in range(len(labels_arr)):
            writer.writerow(
                [
                    i,
                    rec_ids[i],
                    patient_ids[i],
                    int(labels_arr[i]),
                    LABEL_MAP[int(labels_arr[i])],
                    subsets[i],
                    filenames[i],
                ]
            )

    cfg.save(feature_config_path)

    plot_path: Optional[Path] = None
    if generate_plots:
        plot_path = plot_example_features(
            log_mel_features=log_mel_arr,
            mfcc_features=mfcc_arr,
            labels=labels_arr,
            recording_ids=rec_ids_arr,
            config=cfg,
            output_dir=results_dir,
        )

    normal_count = int(np.sum(labels_arr == 0))
    abnormal_count = int(np.sum(labels_arr == 1))
    print("\nFeature extraction complete:")
    print(f"  Samples saved   : {len(labels_arr)} (skipped: {skipped})")
    print(f"  Normal (0)      : {normal_count}")
    print(f"  Abnormal (1)    : {abnormal_count}")
    print(f"  log_mel shape   : {log_mel_arr.shape}")
    print(f"  mfcc shape      : {mfcc_arr.shape}")
    print(f"  Features archive: {output_features_path}")
    print(f"  Metadata CSV    : {output_metadata_csv}")
    print(f"  Feature config  : {feature_config_path}")
    if plot_path is not None:
        print(f"  Example plot    : {plot_path}")

    return {
        "num_samples": int(len(labels_arr)),
        "skipped": skipped,
        "normal_count": normal_count,
        "abnormal_count": abnormal_count,
        "log_mel_shape": log_mel_arr.shape,
        "mfcc_shape": mfcc_arr.shape,
        "features_path": str(output_features_path),
        "metadata_csv": str(output_metadata_csv),
        "feature_config_path": str(feature_config_path),
        "plot_path": str(plot_path) if plot_path else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract log-Mel spectrograms and MFCCs from cleaned PCG WAV files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory containing cleaned WAV files (default: data/processed).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional CSV manifest or PhysioNet REFERENCE.csv mapping WAV files to labels.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FEATURES_FILE,
        help="Output .npz path for extracted features (default: data/features/features.npz).",
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=DEFAULT_METADATA_CSV,
        help="Output CSV metadata path (default: data/features/metadata.csv).",
    )
    parser.add_argument(
        "--config-out",
        type=Path,
        default=DEFAULT_FEATURE_CONFIG_PATH,
        help="Output feature_config.json path (default: models/feature_config.json).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for example feature plots (default: results).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=ProjectConfig.sample_rate,
        help="Target sample rate in Hz (default: 2000).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=ProjectConfig.duration_seconds,
        help="Fixed audio duration in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--pad-crop-mode",
        choices=["center", "start"],
        default=ProjectConfig.pad_crop_mode,
        help="How to pad/crop recordings to fixed length (default: center).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving example spectrogram and MFCC plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig(
        sample_rate=args.sample_rate,
        duration_seconds=args.duration,
        pad_crop_mode=args.pad_crop_mode,
    )
    run_feature_extraction(
        data_dir=args.data_dir,
        manifest_csv=args.manifest,
        output_features_path=args.output,
        output_metadata_csv=args.metadata_out,
        feature_config_path=args.config_out,
        results_dir=args.results_dir,
        config=cfg,
        generate_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()

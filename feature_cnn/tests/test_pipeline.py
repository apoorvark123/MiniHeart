"""Unit tests and synthetic end-to-end smoke test for the heart sound ML pipeline.

All synthetic test files and temporary model checkpoints are created inside a
TemporaryDirectory and deleted automatically, so real `data/`, `models/`, and
`results/` directories are never polluted with fake metrics.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
import wave
import struct

from src.config import LABEL_MAP, POSITIVE_CLASS_INDEX, POSITIVE_CLASS_NAME, ProjectConfig


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _write_synthetic_wav(path: Path, sample_rate: int, duration: float, freq_hz: float) -> None:
    """Write a simple mono 16-bit PCM WAV using only Python stdlib."""
    n_samples = int(round(sample_rate * duration))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sample_rate
            # Heartbeat-like amplitude envelope around carrier tone
            envelope = 0.5 * (1.0 + math.sin(2.0 * math.pi * 1.2 * t))
            val = 0.6 * envelope * math.sin(2.0 * math.pi * freq_hz * t)
            pcm = int(max(-32767, min(32767, val * 32767)))
            frames.extend(struct.pack("<h", pcm))
        wf.writeframes(bytes(frames))


class TestProjectConfig(unittest.TestCase):
    def test_config_shapes_and_roundtrip(self) -> None:
        cfg = ProjectConfig()
        self.assertEqual(cfg.target_num_samples, 10000)
        self.assertEqual(cfg.log_mel_input_shape, (64, 157, 1))
        self.assertEqual(cfg.mfcc_input_shape, (40, 157, 1))
        self.assertEqual(LABEL_MAP[0], "Normal")
        self.assertEqual(LABEL_MAP[1], "Abnormal")
        self.assertEqual(POSITIVE_CLASS_INDEX, 1)
        self.assertEqual(POSITIVE_CLASS_NAME, "Abnormal")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "feature_config.json"
            cfg.save(cfg_path)
            loaded = ProjectConfig.from_json(cfg_path)
            self.assertEqual(loaded.sample_rate, cfg.sample_rate)
            self.assertEqual(loaded.n_mels, cfg.n_mels)
            self.assertEqual(loaded.n_mfcc, cfg.n_mfcc)
            self.assertEqual(loaded.random_seed, cfg.random_seed)


@unittest.skipUnless(_has_module("numpy"), "numpy is not installed")
class TestDataSplit(unittest.TestCase):
    def test_grouped_stratified_split_has_no_leakage(self) -> None:
        import numpy as np
        from src.data_split import create_grouped_stratified_split, verify_no_leakage

        # 20 patients, 3 segments each (60 samples total), 50/50 classes
        labels = []
        groups = []
        for pid in range(20):
            cls = 0 if pid < 10 else 1
            for _ in range(3):
                labels.append(cls)
                groups.append(f"p{pid:03d}")

        labels_arr = np.asarray(labels, dtype=np.int32)
        groups_arr = np.asarray(groups, dtype=str)

        train_idx, val_idx, test_idx = create_grouped_stratified_split(
            labels=labels_arr,
            groups=groups_arr,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42,
        )
        verify_no_leakage(train_idx, val_idx, test_idx, groups_arr)
        self.assertEqual(len(train_idx) + len(val_idx) + len(test_idx), 60)
        # Reproducibility with same seed
        t2, v2, te2 = create_grouped_stratified_split(labels_arr, groups_arr, random_seed=42)
        self.assertTrue(np.array_equal(train_idx, t2))
        self.assertTrue(np.array_equal(val_idx, v2))
        self.assertTrue(np.array_equal(test_idx, te2))
        # Both classes present in every split
        for idxs in (train_idx, val_idx, test_idx):
            self.assertIn(0, labels_arr[idxs])
            self.assertIn(1, labels_arr[idxs])


@unittest.skipUnless(
    all(_has_module(m) for m in ("numpy", "librosa", "soundfile", "matplotlib")),
    "audio/plotting dependencies are not installed",
)
class TestFeatureExtraction(unittest.TestCase):
    def test_extract_and_prepare_model_input(self) -> None:
        from src.feature_extraction import (
            infer_recording_id,
            prepare_model_input,
            run_feature_extraction,
        )

        self.assertEqual(infer_recording_id("a0001_seg02"), "a0001")
        self.assertEqual(infer_recording_id("b0012_chunk_1"), "b0012")
        self.assertEqual(infer_recording_id("c0005"), "c0005")

        cfg = ProjectConfig(sample_rate=2000, duration_seconds=5.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "processed"
            # Create PhysioNet-style folder with REFERENCE.csv + varying durations & sample rates
            subset = data_dir / "training-a"
            subset.mkdir(parents=True)
            ref_lines = []
            for i in range(6):
                name = f"a000{i}"
                is_abn = i >= 3
                sr = 2000 if i % 2 == 0 else 4000
                dur = 3.0 if i == 0 else (7.0 if i == 1 else 5.0)
                freq = 180.0 if is_abn else 70.0
                _write_synthetic_wav(subset / f"{name}.wav", sr, dur, freq)
                ref_lines.append(f"{name},{1 if is_abn else -1}\n")
            (subset / "REFERENCE.csv").write_text("".join(ref_lines), encoding="utf-8")

            features_path = root / "features.npz"
            meta_path = root / "metadata.csv"
            cfg_path = root / "feature_config.json"
            results_dir = root / "results"

            summary = run_feature_extraction(
                data_dir=data_dir,
                output_features_path=features_path,
                output_metadata_csv=meta_path,
                feature_config_path=cfg_path,
                results_dir=results_dir,
                config=cfg,
                generate_plots=True,
            )
            self.assertEqual(summary["num_samples"], 6)
            self.assertTrue(features_path.is_file())
            self.assertTrue(meta_path.is_file())
            self.assertTrue(cfg_path.is_file())
            self.assertTrue((results_dir / "example_features_comparison.png").is_file())

            # Reusable single-file inference input matches expected CNN shape
            x_mel = prepare_model_input(subset / "a0000.wav", config_path=cfg_path, feature_type="log_mel")
            x_mfcc = prepare_model_input(subset / "a0000.wav", config_path=cfg_path, feature_type="mfcc")
            self.assertEqual(x_mel.shape, (1, *cfg.log_mel_input_shape))
            self.assertEqual(x_mfcc.shape, (1, *cfg.mfcc_input_shape))


@unittest.skipUnless(
    all(_has_module(m) for m in ("numpy", "librosa", "soundfile", "matplotlib", "sklearn", "tensorflow")),
    "full ML dependencies (including tensorflow) are not installed",
)
class TestEndToEndSmoke(unittest.TestCase):
    def test_synthetic_train_reload_evaluate_predict(self) -> None:
        from src.data_split import run_data_split
        from src.feature_extraction import run_feature_extraction
        from src.predict import load_heart_model_bundle, predict_heart_sound
        from src.train import train_and_evaluate

        cfg = ProjectConfig(
            sample_rate=2000,
            duration_seconds=5.0,
            epochs=2,
            batch_size=4,
            early_stopping_patience=2,
            random_seed=42,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "processed"
            normal_dir = data_dir / "normal"
            abn_dir = data_dir / "abnormal"
            # 10 Normal + 10 Abnormal synthetic recordings (10 distinct groups per class)
            for i in range(10):
                _write_synthetic_wav(normal_dir / f"n{i:03d}_seg1.wav", 2000, 4.0, 65.0)
                _write_synthetic_wav(abn_dir / f"a{i:03d}_seg1.wav", 2000, 6.0, 220.0)

            features_path = root / "features.npz"
            splits_path = root / "splits.npz"
            meta_csv = root / "metadata.csv"
            cfg_path = root / "feature_config.json"
            model_path = root / "heart_model.keras"
            model_meta_path = root / "model_metadata.json"
            results_dir = root / "results"

            run_feature_extraction(
                data_dir=data_dir,
                output_features_path=features_path,
                output_metadata_csv=meta_csv,
                feature_config_path=cfg_path,
                results_dir=results_dir,
                config=cfg,
            )
            run_data_split(
                features_path=features_path,
                splits_path=splits_path,
                results_dir=results_dir,
                config=cfg,
            )
            meta = train_and_evaluate(
                features_path=features_path,
                splits_path=splits_path,
                feature_config_path=cfg_path,
                model_path=model_path,
                metadata_path=model_meta_path,
                results_dir=results_dir,
                feature_type="log_mel",
                config=cfg,
            )

            self.assertTrue(model_path.is_file())
            self.assertTrue(model_meta_path.is_file())
            self.assertTrue((results_dir / "training_curves.png").is_file())
            self.assertTrue((results_dir / "confusion_matrix.png").is_file())
            self.assertTrue((results_dir / "evaluation_metrics.json").is_file())
            self.assertTrue((results_dir / "classification_report.txt").is_file())
            self.assertEqual(meta["positive_class_name"], "Abnormal")

            # Verify saved model reloads and predicts cleanly on a new WAV
            bundle = load_heart_model_bundle(
                model_path=model_path,
                feature_config_path=cfg_path,
                metadata_path=model_meta_path,
            )
            pred = predict_heart_sound(normal_dir / "n000_seg1.wav", bundle=bundle)
            self.assertIn(pred["label"], {"Normal", "Abnormal"})
            self.assertGreaterEqual(pred["probability_abnormal"], 0.0)
            self.assertLessEqual(pred["probability_abnormal"], 1.0)
            self.assertGreaterEqual(pred["confidence"], 0.5)
            self.assertLessEqual(pred["confidence"], 1.0)
            # Confirm JSON-serializable for backend integration
            json.dumps(pred)


if __name__ == "__main__":
    unittest.main()

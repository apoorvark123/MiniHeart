"""Training, checkpointing, reload verification, and held-out test evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from src.cnn_model import build_cnn_model
from src.config import (
    DEFAULT_FEATURE_CONFIG_PATH,
    DEFAULT_FEATURES_FILE,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_SPLITS_FILE,
    DISCLAIMER,
    LABEL_MAP,
    POSITIVE_CLASS_INDEX,
    POSITIVE_CLASS_NAME,
    RESULTS_DIR,
    ProjectConfig,
    ensure_directories,
)
from src.data_split import run_data_split


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and TensorFlow seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def compute_training_class_weights(y_train: np.ndarray) -> Optional[Dict[int, float]]:
    """Compute balanced class weights strictly from the training labels."""
    classes = np.unique(y_train)
    if classes.size < 2:
        return None
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def plot_training_curves(
    history_dict: Dict[str, list],
    output_path: Path,
    title_suffix: str = "",
) -> Path:
    """Plot training and validation accuracy and loss curves."""
    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Accuracy
    ax_acc = axes[0]
    ax_acc.plot(epochs, history_dict.get("accuracy", []), label="Train Accuracy", marker="o", markersize=3)
    ax_acc.plot(epochs, history_dict.get("val_accuracy", []), label="Val Accuracy", marker="s", markersize=3)
    ax_acc.set_title(f"Training vs Validation Accuracy{title_suffix}")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend()

    # Loss
    ax_loss = axes[1]
    ax_loss.plot(epochs, history_dict.get("loss", []), label="Train Loss", marker="o", markersize=3)
    ax_loss.plot(epochs, history_dict.get("val_loss", []), label="Val Loss", marker="s", markersize=3)
    ax_loss.set_title(f"Training vs Validation Loss{title_suffix}")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Binary Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    title: str = "Test Set Confusion Matrix",
) -> Path:
    """Save an annotated confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    class_names = [LABEL_MAP[0], LABEL_MAP[1]]
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"{title}\n(Positive class: {POSITIVE_CLASS_NAME} = {POSITIVE_CLASS_INDEX})",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_on_test_set(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.50,
    feature_type: str = "log_mel",
    results_dir: Path = RESULTS_DIR,
    prefix: str = "",
) -> Dict[str, object]:
    """Evaluate a loaded Keras model on the held-out test set and save all metrics."""
    y_prob = model.predict(x_test, verbose=0).reshape(-1)
    y_pred = (y_prob >= threshold).astype(np.int32)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=POSITIVE_CLASS_INDEX, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=POSITIVE_CLASS_INDEX, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=POSITIVE_CLASS_INDEX, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    roc_auc: Optional[float]
    if np.unique(y_test).size == 2:
        roc_auc = float(roc_auc_score(y_test, y_prob))
    else:
        roc_auc = None

    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        zero_division=0,
        digits=4,
    )

    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    metrics: Dict[str, object] = {
        "feature_type": feature_type,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "positive_class_index": POSITIVE_CLASS_INDEX,
        "positive_class_name": POSITIVE_CLASS_NAME,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "decision_threshold": float(threshold),
        "test_samples": int(len(y_test)),
        "test_class_counts": {
            LABEL_MAP[0]: int(np.sum(y_test == 0)),
            LABEL_MAP[1]: int(np.sum(y_test == 1)),
        },
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "confusion_matrix": {
            "labels_order": [LABEL_MAP[0], LABEL_MAP[1]],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "disclaimer": DISCLAIMER,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"{prefix}evaluation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    report_path = results_dir / f"{prefix}classification_report.txt"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write(f"Feature type      : {feature_type}\n")
        fh.write(f"Positive class    : {POSITIVE_CLASS_NAME} (label = {POSITIVE_CLASS_INDEX})\n")
        fh.write(f"Decision threshold: {threshold:.2f}\n")
        fh.write(f"Test samples      : {len(y_test)}\n\n")
        fh.write(report_text + "\n")
        fh.write("Confusion Matrix (rows=True, cols=Predicted) [Normal, Abnormal]:\n")
        fh.write(f"  [[{tn}, {fp}],\n   [{fn}, {tp}]]\n")
        fh.write(f"\nDisclaimer: {DISCLAIMER}\n")

    cm_path = plot_confusion_matrix(
        cm=cm,
        output_path=results_dir / f"{prefix}confusion_matrix.png",
        title=f"Test Set Confusion Matrix ({feature_type})",
    )

    print("\nHeld-Out Test Set Evaluation:")
    print(f"  Positive class : {POSITIVE_CLASS_NAME} (label = {POSITIVE_CLASS_INDEX})")
    print(f"  Threshold      : {threshold:.2f}")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  Precision      : {prec:.4f}")
    print(f"  Recall         : {rec:.4f}")
    print(f"  F1-score       : {f1:.4f}")
    if roc_auc is not None:
        print(f"  ROC-AUC        : {roc_auc:.4f}")
    print(f"  Confusion Mat  : [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")
    print(f"  Metrics JSON   : {metrics_path}")
    print(f"  Report TXT     : {report_path}")
    print(f"  Confusion Plot : {cm_path}")

    return metrics


def load_dataset_splits(
    features_path: Path,
    splits_path: Path,
    feature_type: str,
    config: ProjectConfig,
    results_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load feature arrays and apply precomputed leak-free split indices."""
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Features file not found: {features_path}. Run `python -m src.feature_extraction` first."
        )

    if not splits_path.is_file():
        print(f"Split file '{splits_path}' not found; generating grouped stratified 70/15/15 split...")
        run_data_split(
            features_path=features_path,
            splits_path=splits_path,
            results_dir=results_dir,
            config=config,
        )

    with np.load(features_path, allow_pickle=False) as feat_data:
        if feature_type not in feat_data:
            raise KeyError(
                f"Feature '{feature_type}' not found in {features_path}. "
                f"Available keys: {list(feat_data.keys())}"
            )
        features = feat_data[feature_type].astype(np.float32)
        labels = feat_data["labels"].astype(np.int32)

    with np.load(splits_path, allow_pickle=False) as split_data:
        train_idx = split_data["train_idx"]
        val_idx = split_data["val_idx"]
        test_idx = split_data["test_idx"]

    # Add channel dimension for Conv2D: (N, H, W, 1)
    if features.ndim == 3:
        features = features[..., np.newaxis]

    return (
        features[train_idx],
        labels[train_idx],
        features[val_idx],
        labels[val_idx],
        features[test_idx],
        labels[test_idx],
    )


def train_and_evaluate(
    features_path: Path = DEFAULT_FEATURES_FILE,
    splits_path: Path = DEFAULT_SPLITS_FILE,
    feature_config_path: Path = DEFAULT_FEATURE_CONFIG_PATH,
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    results_dir: Path = RESULTS_DIR,
    feature_type: str = "log_mel",
    config: Optional[ProjectConfig] = None,
) -> Dict[str, object]:
    """Full training pipeline: load splits -> train CNN -> reload checkpoint -> test eval."""
    if feature_type not in {"log_mel", "mfcc"}:
        raise ValueError(f"Unsupported feature_type '{feature_type}'. Choose 'log_mel' or 'mfcc'.")

    ensure_directories()
    if config is not None:
        cfg = config
    elif feature_config_path.is_file():
        cfg = ProjectConfig.from_json(feature_config_path)
    else:
        cfg = ProjectConfig()

    set_global_seed(cfg.random_seed)

    prefix = "" if feature_type == "log_mel" else f"{feature_type}_"
    target_model_path = (
        model_path
        if model_path is not None
        else (DEFAULT_MODEL_PATH if feature_type == "log_mel" else DEFAULT_MODEL_PATH.with_name(f"heart_model_{feature_type}.keras"))
    )
    target_metadata_path = (
        metadata_path
        if metadata_path is not None
        else (
            DEFAULT_MODEL_METADATA_PATH
            if feature_type == "log_mel"
            else DEFAULT_MODEL_METADATA_PATH.with_name(f"model_metadata_{feature_type}.json")
        )
    )
    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_val, y_val, x_test, y_test = load_dataset_splits(
        features_path=features_path,
        splits_path=splits_path,
        feature_type=feature_type,
        config=cfg,
        results_dir=results_dir,
    )

    input_shape = tuple(int(dim) for dim in x_train.shape[1:])
    print(f"\nTraining configuration:")
    print(f"  Feature type : {feature_type}")
    print(f"  Input shape  : {input_shape}")
    print(f"  Train / Val / Test: {len(y_train)} / {len(y_val)} / {len(y_test)}")
    print(f"  Random seed  : {cfg.random_seed}")

    class_weights = (
        compute_training_class_weights(y_train) if cfg.use_class_weights else None
    )
    print(f"  Class weights: {class_weights}")

    model = build_cnn_model(
        input_shape=input_shape,  # type: ignore[arg-type]
        learning_rate=cfg.learning_rate,
        dropout_rate=cfg.dropout_rate,
        model_name=f"heart_sound_cnn_{feature_type}",
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(target_model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=cfg.reduce_lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    history_dict = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    history_path = results_dir / f"{prefix}training_history.json"
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, indent=2)

    curves_path = plot_training_curves(
        history_dict=history_dict,
        output_path=results_dir / f"{prefix}training_curves.png",
        title_suffix=f" ({feature_type})",
    )
    print(f"  Saved training curves : {curves_path}")
    print(f"  Saved history JSON    : {history_path}")

    # Reload best checkpoint from disk to verify saved artifact integrity
    if not target_model_path.is_file():
        model.save(str(target_model_path))
    reloaded_model = tf.keras.models.load_model(str(target_model_path))
    print(f"  Reload verification OK: {target_model_path}")

    # Evaluate strictly on the held-out test set
    metrics = evaluate_on_test_set(
        model=reloaded_model,
        x_test=x_test,
        y_test=y_test,
        threshold=cfg.decision_threshold,
        feature_type=feature_type,
        results_dir=results_dir,
        prefix=prefix,
    )

    # Save feature contract & model metadata for backend integration
    cfg.save(feature_config_path)
    val_losses = history_dict.get("val_loss", [])
    best_epoch = int(np.argmin(val_losses) + 1) if val_losses else 0
    best_val_loss = float(np.min(val_losses)) if val_losses else None

    metadata = {
        "model_path": str(target_model_path),
        "feature_config_path": str(feature_config_path),
        "feature_type": feature_type,
        "input_shape": list(input_shape),
        "batch_input_shape": [1, *input_shape],
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "positive_class_index": POSITIVE_CLASS_INDEX,
        "positive_class_name": POSITIVE_CLASS_NAME,
        "decision_threshold": float(cfg.decision_threshold),
        "epochs_trained": len(val_losses),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6) if best_val_loss is not None else None,
        "class_weights": class_weights,
        "random_seed": cfg.random_seed,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
        },
        "disclaimer": DISCLAIMER,
    }
    target_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with target_metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"  Saved model metadata  : {target_metadata_path}")

    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the lightweight 2D CNN heart sound classifier."
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_FILE)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_FILE)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG_PATH)
    parser.add_argument(
        "--feature-type",
        choices=["log_mel", "mfcc"],
        default="log_mel",
        help="Input feature representation (default: log_mel; use 'mfcc' for separate experiment).",
    )
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--metadata-out", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = (
        ProjectConfig.from_json(args.feature_config)
        if args.feature_config.is_file()
        else ProjectConfig()
    )
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.seed is not None:
        cfg.random_seed = args.seed
    if args.threshold is not None:
        cfg.decision_threshold = args.threshold
    if args.no_class_weights:
        cfg.use_class_weights = False

    train_and_evaluate(
        features_path=args.features,
        splits_path=args.splits,
        feature_config_path=args.feature_config,
        model_path=args.model_out,
        metadata_path=args.metadata_out,
        results_dir=args.results_dir,
        feature_type=args.feature_type,
        config=cfg,
    )


if __name__ == "__main__":
    main()

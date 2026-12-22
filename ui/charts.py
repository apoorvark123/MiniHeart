"""Interactive Apache ECharts (Streamlit native) and themed Librosa spectrogram charts."""

from __future__ import annotations

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ui.config import DATASET_STATS, SR
from ui.styles import ThemePalette


def build_waveform_spec(
    audio: np.ndarray,
    sr: int,
    palette: ThemePalette,
    max_points: int = 1200,
) -> dict:
    """Build an interactive ECharts waveform option with zoom slider."""
    total_len = len(audio)
    if total_len > max_points:
        step = total_len / max_points
        indices = np.floor(np.arange(max_points) * step).astype(int)
        indices = np.clip(indices, 0, total_len - 1)
        times = np.round(indices / sr, 3)
        amps = np.round(audio[indices], 4)
    else:
        times = np.round(np.arange(total_len) / sr, 3)
        amps = np.round(audio, 4)

    df = pd.DataFrame({"Time (s)": times, "Amplitude": amps})
    line_color = "#52B788" if palette.is_dark else "#1B4332"
    area_top = "rgba(82, 183, 136, 0.30)" if palette.is_dark else "rgba(45, 106, 79, 0.24)"
    area_bottom = "rgba(82, 183, 136, 0.02)" if palette.is_dark else "rgba(45, 106, 79, 0.01)"

    return {
        "backgroundColor": "transparent",
        "animationDuration": 450,
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "line"},
        },
        "grid": {"left": 50, "right": 20, "top": 24, "bottom": 62},
        "dataset": {"source": df},
        "xAxis": {
            "type": "category",
            "name": "Time (s)",
            "nameLocation": "middle",
            "nameGap": 26,
            "boundaryGap": False,
            "axisLine": {"lineStyle": {"color": palette.chart_axis}},
            "axisLabel": {"color": palette.chart_axis},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "min": -1.05,
            "max": 1.05,
            "name": "Amplitude",
            "nameTextStyle": {"color": palette.chart_axis},
            "axisLabel": {"color": palette.chart_axis},
            "splitLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "dataZoom": [
            {"type": "inside"},
            {
                "type": "slider",
                "height": 18,
                "bottom": 8,
                "borderColor": palette.chart_grid,
                "fillerColor": "rgba(82, 183, 136, 0.22)",
                "handleStyle": {"color": line_color},
            },
        ],
        "series": [
            {
                "type": "line",
                "name": "Normalized PCG",
                "showSymbol": False,
                "smooth": False,
                "sampling": "lttb",
                "lineStyle": {"color": line_color, "width": 1.6},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 0,
                        "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": area_top},
                            {"offset": 1, "color": area_bottom},
                        ],
                    }
                },
                "encode": {"x": "Time (s)", "y": "Amplitude"},
            }
        ],
    }


def build_probability_gauge_spec(
    abnormal_probability: float,
    threshold: float,
    is_abnormal: bool,
    palette: ThemePalette,
) -> dict:
    """Build a crisp medical gauge showing abnormality probability vs active threshold."""
    pct = round(abnormal_probability * 100, 1)
    thresh_ratio = max(0.01, min(0.99, threshold))
    normal_color = "#52B788" if palette.is_dark else "#1F6E4A"
    abnormal_color = "#E56B6F" if palette.is_dark else "#B42318"
    pointer_color = abnormal_color if is_abnormal else normal_color

    return {
        "backgroundColor": "transparent",
        "series": [
            {
                "type": "gauge",
                "startAngle": 195,
                "endAngle": -15,
                "min": 0,
                "max": 100,
                "splitNumber": 5,
                "radius": "94%",
                "center": ["50%", "64%"],
                "axisLine": {
                    "lineStyle": {
                        "width": 16,
                        "color": [
                            [thresh_ratio, normal_color],
                            [1, abnormal_color],
                        ],
                    }
                },
                "pointer": {
                    "icon": "path://M12.8,0.7l12,40.1H0.7L12.8,0.7z",
                    "length": "64%",
                    "width": 7,
                    "offsetCenter": [0, "-12%"],
                    "itemStyle": {"color": pointer_color},
                },
                "axisTick": {
                    "distance": -16,
                    "length": 5,
                    "lineStyle": {"color": palette.canvas, "width": 1.2},
                },
                "splitLine": {
                    "distance": -16,
                    "length": 16,
                    "lineStyle": {"color": palette.canvas, "width": 2},
                },
                "axisLabel": {
                    "distance": 22,
                    "color": palette.chart_axis,
                    "fontSize": 11,
                },
                "title": {
                    "offsetCenter": [0, "18%"],
                    "fontSize": 12,
                    "color": palette.text_muted,
                },
                "detail": {
                    "valueAnimation": True,
                    "formatter": "{value}%",
                    "color": palette.text_primary,
                    "fontSize": 28,
                    "fontWeight": 700,
                    "offsetCenter": [0, "-4%"],
                },
                "data": [
                    {
                        "value": pct,
                        "name": f"Threshold: {threshold * 100:.1f}%",
                    }
                ],
            }
        ],
    }


def build_threshold_bar_spec(
    abnormal_probability: float,
    threshold: float,
    is_abnormal: bool,
    palette: ThemePalette,
) -> dict:
    """Build a horizontal bar comparing Normal vs Abnormal model outputs."""
    normal_prob = round((1.0 - abnormal_probability) * 100, 2)
    abnormal_prob = round(abnormal_probability * 100, 2)
    normal_color = "#52B788" if palette.is_dark else "#2D6A4F"
    abnormal_color = "#E56B6F" if palette.is_dark else "#B42318"
    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "{b}: {c}%",
        },
        "grid": {"left": 108, "right": 42, "top": 28, "bottom": 34},
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {"color": palette.chart_axis, "formatter": "{value}%"},
            "splitLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "yAxis": {
            "type": "category",
            "data": ["Normal (1 - p)", "Abnormal (p)"],
            "axisLabel": {"color": palette.text_primary, "fontWeight": 600},
            "axisLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "series": [
            {
                "type": "bar",
                "barWidth": 26,
                "label": {
                    "show": True,
                    "position": "right",
                    "color": palette.text_primary,
                    "formatter": "{c}%",
                },
                "data": [
                    {"value": normal_prob, "itemStyle": {"color": normal_color}},
                    {
                        "value": abnormal_prob,
                        "itemStyle": {
                            "color": abnormal_color if is_abnormal else "#C58B4D"
                        },
                    },
                ],
                "markLine": {
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": palette.accent_text, "width": 1.8},
                    "label": {
                        "formatter": f"Threshold {threshold*100:.0f}%",
                        "color": palette.text_primary,
                        "position": "end",
                    },
                    "data": [{"xAxis": round(threshold * 100, 1)}],
                },
            }
        ],
    }


def build_dataset_donut_spec(palette: ThemePalette) -> dict:
    """Build a donut chart showing Normal vs Abnormal dataset distribution."""
    normal_color = "#40916C" if palette.is_dark else "#1B4332"
    abnormal_color = "#E09145" if palette.is_dark else "#B45309"
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} recordings ({d}%)"},
        "legend": {
            "bottom": 0,
            "textStyle": {"color": palette.text_secondary},
        },
        "series": [
            {
                "name": "Dataset class balance",
                "type": "pie",
                "radius": ["52%", "76%"],
                "center": ["50%", "44%"],
                "avoidLabelOverlap": True,
                "itemStyle": {
                    "borderRadius": 8,
                    "borderColor": palette.canvas,
                    "borderWidth": 3,
                },
                "label": {
                    "show": True,
                    "formatter": "{d}%",
                    "color": palette.text_primary,
                    "fontWeight": 600,
                },
                "data": [
                    {
                        "value": DATASET_STATS["normal_count"],
                        "name": "Normal",
                        "itemStyle": {"color": normal_color},
                    },
                    {
                        "value": DATASET_STATS["abnormal_count"],
                        "name": "Abnormal",
                        "itemStyle": {"color": abnormal_color},
                    },
                ],
            }
        ],
    }


def build_metrics_comparison_spec(
    accuracy: float,
    precision: float,
    recall: float,
    f1_score: float,
    palette: ThemePalette,
) -> dict:
    """Build a grouped comparison bar chart for V2 test metrics."""
    df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Abnormal Precision", "Abnormal Recall", "Abnormal F1-score"],
            "Score (%)": [accuracy, precision, recall, f1_score],
        }
    )
    bar_colors = (
        ["#52B788", "#95D5B2", "#74C69D", "#E09145"]
        if palette.is_dark
        else ["#1B4332", "#2D6A4F", "#40916C", "#B45309"]
    )
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 48, "right": 24, "top": 28, "bottom": 36},
        "xAxis": {
            "type": "category",
            "data": df["Metric"].tolist(),
            "axisLabel": {"color": palette.text_secondary, "fontWeight": 600},
            "axisLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {"color": palette.chart_axis, "formatter": "{value}%"},
            "splitLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "series": [
            {
                "type": "bar",
                "barWidth": "46%",
                "label": {
                    "show": True,
                    "position": "top",
                    "formatter": "{c}%",
                    "color": palette.text_primary,
                    "fontWeight": 600,
                },
                "data": [
                    {"value": round(val, 2), "itemStyle": {"color": col}}
                    for val, col in zip(df["Score (%)"].tolist(), bar_colors)
                ],
            }
        ],
    }


def build_confusion_matrix_spec(cm: list[list[int]], palette: ThemePalette) -> dict:
    """Build an interactive ECharts confusion matrix heatmap from real evaluation counts."""
    tn, fp = cm[0]
    fn, tp = cm[1]
    max_val = max(tn, fp, fn, tp, 1)

    # ECharts heatmap coordinates: [predicted_x, actual_y, value]
    # y=1 is Actual Normal (top row), y=0 is Actual Abnormal (bottom row)
    def cell_label_color(val: int) -> str:
        ratio = val / max_val
        if palette.is_dark:
            return "#0F1713" if ratio >= 0.55 else "#EDF2EE"
        return "#FFFFFF" if ratio >= 0.45 else "#18241E"

    data = [
        {"value": [0, 1, tn], "label": {"color": cell_label_color(tn)}},
        {"value": [1, 1, fp], "label": {"color": cell_label_color(fp)}},
        {"value": [0, 0, fn], "label": {"color": cell_label_color(fn)}},
        {"value": [1, 0, tp], "label": {"color": cell_label_color(tp)}},
    ]
    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "position": "top",
            "formatter": "{c} recordings",
        },
        "grid": {"left": 118, "right": 34, "top": 24, "bottom": 62},
        "xAxis": {
            "type": "category",
            "data": ["Predicted Normal", "Predicted Abnormal"],
            "axisLabel": {"color": palette.text_primary, "fontWeight": 600},
            "splitArea": {"show": False},
            "axisLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "yAxis": {
            "type": "category",
            "data": ["Actual Abnormal", "Actual Normal"],
            "axisLabel": {"color": palette.text_primary, "fontWeight": 600},
            "splitArea": {"show": False},
            "axisLine": {"lineStyle": {"color": palette.chart_grid}},
        },
        "visualMap": {
            "min": 0,
            "max": max_val,
            "show": False,
            "inRange": {
                "color": [palette.heatmap_low, palette.heatmap_mid, palette.heatmap_high],
            },
        },
        "series": [
            {
                "name": "Confusion Matrix",
                "type": "heatmap",
                "data": data,
                "itemStyle": {
                    "borderColor": palette.canvas,
                    "borderWidth": 6,
                    "borderRadius": 10,
                },
                "label": {
                    "show": True,
                    "fontSize": 22,
                    "fontWeight": 700,
                },
            }
        ],
    }


def make_spectrogram_figure(
    matrix: np.ndarray,
    *,
    mode: str,
    palette: ThemePalette,
    cmap: str = "YlGn",
) -> plt.Figure:
    """Create a clean, theme-matched Matplotlib figure for Mel/STFT spectrogram or MFCC."""
    bg = "#19241F" if palette.is_dark else "#FFFDF9"
    fg = "#DCE7E0" if palette.is_dark else "#1F3027"
    muted = "#94A89D" if palette.is_dark else "#5E6E66"

    fig, ax = plt.subplots(figsize=(8.6, 3.1), dpi=130)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    if mode == "mel":
        img = librosa.display.specshow(
            matrix,
            sr=SR,
            hop_length=64,
            x_axis="time",
            y_axis="mel",
            fmax=SR // 2,
            cmap=cmap,
            ax=ax,
        )
        cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)
        cbar.ax.tick_params(colors=muted, labelsize=8)
        cbar.outline.set_edgecolor(muted)
        ax.set_title("Log-mel spectrogram (0–1,000 Hz)", color=fg, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Frequency (Hz)", color=muted, fontsize=9)
        ax.set_xlabel("Time (s)", color=muted, fontsize=9)
    elif mode == "stft":
        img = librosa.display.specshow(
            matrix,
            sr=SR,
            hop_length=64,
            x_axis="time",
            y_axis="hz",
            cmap=cmap,
            ax=ax,
        )
        cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)
        cbar.ax.tick_params(colors=muted, labelsize=8)
        cbar.outline.set_edgecolor(muted)
        ax.set_title("STFT power spectrogram", color=fg, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Frequency (Hz)", color=muted, fontsize=9)
        ax.set_xlabel("Time (s)", color=muted, fontsize=9)
    else:
        img = ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
        )
        cbar = fig.colorbar(img, ax=ax, pad=0.02)
        cbar.ax.tick_params(colors=muted, labelsize=8)
        cbar.outline.set_edgecolor(muted)
        ax.set_title("Model input: 40 MFCCs × 160 frames", color=fg, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("MFCC coefficient", color=muted, fontsize=9)
        ax.set_xlabel("Frame index (padded / truncated to 160)", color=muted, fontsize=9)

    ax.tick_params(colors=muted, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(muted)
        spine.set_alpha(0.35)

    fig.tight_layout()
    return fig

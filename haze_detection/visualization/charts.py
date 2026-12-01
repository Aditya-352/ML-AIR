"""
Visualization Engine for Atmospheric Haze Detection.

Produces publication-grade diagnostic plots:
- Confusion Matrix Heatmaps
- Feature Importance Rankings
- Cross-Model Benchmark Comparisons
- Feature Distribution Boxplots across 5 Haze Tiers
- Multi-Panel Image Degradation Visualizations
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[Path] = None
) -> plt.Figure:
    """Renders a clean annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Haze Category", fontsize=12, labelpad=8)
    ax.set_ylabel("True Ground-Truth Category", fontsize=12, labelpad=8)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_importances(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 12,
    title: str = "Top Mathematical Features by Model Importance",
    save_path: Optional[Path] = None
) -> plt.Figure:
    """Plots horizontal bar chart of the highest-impact physical formula features."""
    indices = np.argsort(importances)[::-1][:top_n]
    sorted_features = [feature_names[i].replace("_", " ").title() for i in indices]
    sorted_scores = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(range(len(indices)), sorted_scores[::-1], color="#2b5c8f", edgecolor="none", height=0.65)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(sorted_features[::-1], fontsize=11)
    ax.set_xlabel("Relative Importance (Gini Impurity)", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    # Annotate value at end of each bar
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2.0, f"{w:.3f}", va="center", fontsize=9, color="#333333")

    ax.set_xlim(0, max(sorted_scores) * 1.18)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_model_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[Path] = None
) -> plt.Figure:
    """Plots comparative bar chart comparing RF, SVM, and Logistic Regression."""
    models = list(metrics_dict.keys())
    pretty_names = [m.replace("_", " ").title() for m in models]
    accuracies = [metrics_dict[m]["test_accuracy"] * 100 for m in models]
    f1_scores = [metrics_dict[m]["test_f1"] * 100 for m in models]
    cv_accs = [metrics_dict[m]["cv_accuracy_mean"] * 100 for m in models]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width, cv_accs, width, label="5-Fold CV Acc (%)", color="#3274a1")
    rects2 = ax.bar(x, accuracies, width, label="Test Accuracy (%)", color="#e1812c")
    rects3 = ax.bar(x + width, f1_scores, width, label="Test F1-Score (%)", color="#3a923a")

    ax.set_ylabel("Performance (%)", fontsize=11)
    ax.set_title("Machine Learning Algorithm Benchmark Comparison", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(pretty_names, fontsize=11)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", frameon=True)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_image_analysis_panel(
    original_rgb: np.ndarray,
    dark_channel: np.ndarray,
    saturation: np.ndarray,
    luminance: np.ndarray,
    predicted_class: str,
    haze_index: float,
    confidence: float
) -> plt.Figure:
    """Renders a 4-panel diagnostic inspection visual for a single test image."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    # 1. Input Image
    axes[0].imshow(original_rgb)
    axes[0].set_title(f"Input Image\n{predicted_class} (HI: {haze_index:.1f})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Dark Channel Prior
    im1 = axes[1].imshow(dark_channel, cmap="hot")
    axes[1].set_title("Dark Channel Prior Map\n(Brighter = Denser Haze)", fontsize=11)
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. Saturation Map
    im2 = axes[2].imshow(saturation, cmap="viridis")
    axes[2].set_title("Color Saturation Map\n(Darker = Washed Out)", fontsize=11)
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # 4. Luminance / Contrast Map
    im3 = axes[3].imshow(luminance, cmap="gray")
    axes[3].set_title(f"Luminance Map\nConfidence: {confidence * 100:.1f}%", fontsize=11)
    axes[3].axis("off")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig

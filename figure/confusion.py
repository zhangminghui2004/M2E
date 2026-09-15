#!/usr/bin/env python3
"""Plot confusion matrices from the fixed-anchor and MEFlowNet LOSO results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


SCRIPT_DIR = Path(__file__).resolve().parent
CLASS_NAMES = ("negative", "positive", "surprise")
CLASS_LABELS = ("Neg.", "Pos.", "Surp.")
DATASETS = (
    ("smic", "SMIC"),
    ("camse2", "CASME II"),
    ("samm", "SAMM"),
)


def existing_or_fallback(primary: Path, fallback: Path) -> Path:
    """Prefer results stored beside an input strategy, with legacy fallback."""
    return primary if primary.is_dir() else fallback


DEFAULT_FIXED_RESULTS = existing_or_fallback(
    SCRIPT_DIR / "main_exp" / "10_1" / "svm_results",
    SCRIPT_DIR / "main_exp" / "svm_results",
)
DEFAULT_MEFLOWNET_RESULTS = SCRIPT_DIR / "main_exp" / "3_1" / "svm_results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create row-normalized confusion matrices from LOSO predictions "
            "for fixed-anchor and MEFlowNet compensation."
        )
    )
    parser.add_argument(
        "--fixed-results-dir",
        type=Path,
        default=DEFAULT_FIXED_RESULTS,
        help=f"Fixed-anchor svm_results directory. Default: {DEFAULT_FIXED_RESULTS}",
    )
    parser.add_argument(
        "--meflownet-results-dir",
        type=Path,
        default=DEFAULT_MEFLOWNET_RESULTS,
        help=f"MEFlowNet svm_results directory. Default: {DEFAULT_MEFLOWNET_RESULTS}",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=SCRIPT_DIR / "all_confusion",
        help="Output path without extension; both PDF and PNG are generated.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def prediction_csv_path(results_dir: Path, dataset_key: str) -> Path:
    return (
        results_dir
        / f"raw_uv_regions_{dataset_key}"
        / "loso_predictions.csv"
    )


def load_confusion_from_predictions(
    csv_path: Path,
) -> tuple[np.ndarray, np.ndarray, set[tuple[str, str]]]:
    """Return count matrix, row-normalized matrix and evaluated sample keys."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"LOSO prediction CSV does not exist: {csv_path}")

    label_to_index = {label: index for index, label in enumerate(CLASS_NAMES)}
    counts = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    sample_keys: set[tuple[str, str]] = set()

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = {"sample_path", "emotion", "pred_emotion"}
        missing = required_columns.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{csv_path} is missing required columns: {sorted(missing)}"
            )

        for line_number, row in enumerate(reader, start=2):
            true_label = str(row["emotion"]).strip().lower()
            predicted_label = str(row["pred_emotion"]).strip().lower()
            if true_label not in label_to_index:
                raise ValueError(
                    f"Unknown true label {true_label!r} at {csv_path}:{line_number}"
                )
            if predicted_label not in label_to_index:
                raise ValueError(
                    f"Unknown predicted label {predicted_label!r} "
                    f"at {csv_path}:{line_number}"
                )

            sample_path = str(row["sample_path"]).strip().replace("\\", "/")
            sample_key = (sample_path, true_label)
            if sample_key in sample_keys:
                raise ValueError(
                    f"Duplicate prediction for {sample_key!r} in {csv_path}"
                )
            sample_keys.add(sample_key)
            counts[
                label_to_index[true_label], label_to_index[predicted_label]
            ] += 1

    row_totals = counts.sum(axis=1, keepdims=True)
    if not sample_keys:
        raise ValueError(f"No prediction rows found in {csv_path}")
    if np.any(row_totals == 0):
        missing_classes = [
            CLASS_NAMES[index]
            for index, total in enumerate(row_totals[:, 0])
            if total == 0
        ]
        raise ValueError(
            f"No true samples for classes {missing_classes} in {csv_path}"
        )

    normalized = counts.astype(np.float64) / row_totals
    return counts, normalized, sample_keys


def load_result_set(
    results_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, set]]:
    results_dir = results_dir.expanduser().resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError(f"SVM results directory does not exist: {results_dir}")

    count_matrices: dict[str, np.ndarray] = {}
    normalized_matrices: dict[str, np.ndarray] = {}
    sample_keys_by_dataset: dict[str, set] = {}
    for dataset_key, _ in DATASETS:
        counts, normalized, sample_keys = load_confusion_from_predictions(
            prediction_csv_path(results_dir, dataset_key)
        )
        count_matrices[dataset_key] = counts
        normalized_matrices[dataset_key] = normalized
        sample_keys_by_dataset[dataset_key] = sample_keys
    return count_matrices, normalized_matrices, sample_keys_by_dataset


def validate_comparable_samples(
    fixed_samples: dict[str, set], meflownet_samples: dict[str, set]
) -> None:
    """Require both strategies to contain the same labeled test samples."""
    for dataset_key, _ in DATASETS:
        fixed = fixed_samples[dataset_key]
        meflownet = meflownet_samples[dataset_key]
        if fixed != meflownet:
            fixed_only = sorted(fixed - meflownet)[:5]
            meflownet_only = sorted(meflownet - fixed)[:5]
            raise ValueError(
                f"Prediction samples differ for {dataset_key}. "
                f"fixed_only={fixed_only}, meflownet_only={meflownet_only}"
            )


def configure_plot_style() -> None:
    sns.set_theme(style="white", context="paper")
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_confusion_matrices(
    normalized_by_method: dict[str, dict[str, np.ndarray]],
    output_prefix: Path,
    dpi: int,
) -> tuple[Path, Path]:
    configure_plot_style()
    methods = tuple(normalized_by_method)
    cmap = LinearSegmentedColormap.from_list(
        "paper_blue",
        ["#f7fbff", "#d6e6f2", "#8fbcd4", "#3f88b5", "#0b4f7a"],
    )
    figure, axes = plt.subplots(
        len(methods),
        len(DATASETS),
        figsize=(7.2, 4.25),
        constrained_layout=False,
        squeeze=False,
    )

    for row_index, method in enumerate(methods):
        for column_index, (dataset_key, display_name) in enumerate(DATASETS):
            axis = axes[row_index, column_index]
            matrix = normalized_by_method[method][dataset_key]
            sns.heatmap(
                matrix,
                ax=axis,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                square=True,
                cbar=False,
                annot=True,
                fmt=".2f",
                linewidths=0.45,
                linecolor="white",
                annot_kws={"fontsize": 7.5, "fontweight": "semibold"},
            )
            for text in axis.texts:
                value = float(text.get_text())
                text.set_color("white" if value >= 0.50 else "#1f2933")

            axis.set_xticklabels(CLASS_LABELS, rotation=0)
            axis.set_yticklabels(CLASS_LABELS, rotation=0)
            axis.tick_params(axis="both", length=0, pad=2)
            if row_index == 0:
                axis.set_title(display_name, pad=7, fontweight="semibold")
            axis.set_ylabel(
                method if column_index == 0 else "",
                labelpad=8,
                fontsize=10,
                fontweight="semibold",
            )
            axis.set_xlabel("")

    colorbar_axis = figure.add_axes([0.925, 0.14, 0.018, 0.72])
    colorbar = figure.colorbar(axes[0, 0].collections[0], cax=colorbar_axis)
    colorbar.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    colorbar.ax.tick_params(labelsize=7, width=0.5, length=2.5, pad=2)
    # colorbar.set_label("Row proportion", fontsize=8, labelpad=5)
    colorbar.outline.set_linewidth(0.5)

    figure.subplots_adjust(
        left=0.12,
        right=0.90,
        top=0.90,
        bottom=0.105,
        wspace=0.22,
        hspace=0.18,
    )
    # figure.text(0.50, 0.018, "Predicted class", ha="center", va="bottom")
    # figure.text(
    #     0.012,
    #     0.50,
    #     "True class",
    #     ha="left",
    #     va="center",
    #     rotation=90,
    # )
    figure.canvas.draw()

    output_prefix = output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
        edgecolor="none",
    )
    figure.savefig(
        png_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
        edgecolor="none",
    )
    plt.close(figure)
    return pdf_path, png_path


def print_matrices(
    method_name: str,
    results_dir: Path,
    count_matrices: dict[str, np.ndarray],
    normalized_matrices: dict[str, np.ndarray],
) -> None:
    print(f"\n[{method_name}] source: {results_dir.resolve()}")
    for dataset_key, display_name in DATASETS:
        counts = count_matrices[dataset_key]
        normalized = normalized_matrices[dataset_key]
        print(f"{display_name}: samples={int(counts.sum())}")
        print(f"counts=\n{counts}")
        print(f"row-normalized=\n{np.round(normalized, 4)}")


def main() -> None:
    args = parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be greater than 0")

    fixed_counts, fixed_normalized, fixed_samples = load_result_set(
        args.fixed_results_dir
    )
    meflownet_counts, meflownet_normalized, meflownet_samples = load_result_set(
        args.meflownet_results_dir
    )
    validate_comparable_samples(fixed_samples, meflownet_samples)

    print_matrices(
        "Anchors_based", args.fixed_results_dir, fixed_counts, fixed_normalized
    )
    print_matrices(
        "MEFlowNet", args.meflownet_results_dir,
        meflownet_counts, meflownet_normalized,
    )
    pdf_path, png_path = plot_confusion_matrices(
        {
            "Anchors_based": fixed_normalized,
            "MEFlowNet": meflownet_normalized,
        },
        args.output_prefix,
        args.dpi,
    )
    print(f"\nSaved: {pdf_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()

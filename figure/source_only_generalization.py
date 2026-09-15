from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
METRICS = ("ACC", "F1", "UF1", "UAR")

RESULTS = {
    "MMEW": {
        "Anchor-based": (77.78, 78.11, 75.63, 78.38),
        "MEFlowNet-based": (79.06, 79.21, 76.70, 79.57),
    },
    "CK+": {
        "No compensation": (94.46, 94.45, 94.54, 95.95),
        "MEFlowNet-based": (94.12, 94.10, 94.19, 95.71),
    },
}

BASELINE_COLOR = "#9DBFDB"
MEFLOWNET_COLOR = "#F08C8E"
BASELINE_TEXT_COLOR = "#537FA3"
MEFLOWNET_TEXT_COLOR = "#C45B60"


def annotate_bars(axis: plt.Axes, bars, text_color: str) -> None:

    for bar in bars:
        height = float(bar.get_height())
        axis.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=text_color,
        )


def plot_dataset(axis: plt.Axes, dataset: str) -> tuple[object, object]:
    configurations = list(RESULTS[dataset])
    baseline_name, meflownet_name = configurations
    x = np.arange(len(METRICS), dtype=np.float64)
    width = 0.34

    baseline_bars = axis.bar(
        x - width / 2.0,
        RESULTS[dataset][baseline_name],
        width,
        color=BASELINE_COLOR,
        edgecolor="black",
        linewidth=0.7,
        label=baseline_name,
        zorder=3,
    )
    meflownet_bars = axis.bar(
        x + width / 2.0,
        RESULTS[dataset][meflownet_name],
        width,
        color=MEFLOWNET_COLOR,
        edgecolor="black",
        linewidth=0.7,
        label=meflownet_name,
        zorder=3,
    )

    annotate_bars(axis, baseline_bars, BASELINE_TEXT_COLOR)
    annotate_bars(axis, meflownet_bars, MEFLOWNET_TEXT_COLOR)

    axis.set_xticks(x, METRICS)
    axis.set_ylim(74.0, 102.0)
    axis.set_yticks(np.arange(70.0, 95.1, 5.0))
    axis.set_xlim(-0.38, len(METRICS) - 0.62)
    axis.tick_params(axis="both", labelsize=12.5)
    axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45, zorder=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    return baseline_bars, meflownet_bars


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(9.0, 4.5),
        sharey=True,
        constrained_layout=False,
    )
    plot_dataset(axes[0], "MMEW")
    plot_dataset(axes[1], "CK+")

    axes[0].set_ylabel("Performance (%)", fontsize=14, fontweight="bold")
    axes[0].legend(
        title="MMEW configuration",
        loc="upper right",
        bbox_to_anchor=(1.0, 0.998),
        fontsize=12.5,
        title_fontsize=12.5,
        frameon=False,
        ncol=2,
        columnspacing=1.0,
    )
    axes[1].legend(
        title="CK+ configuration",
        loc="upper right",
        bbox_to_anchor=(1.0, 0.998),
        fontsize=12.5,
        title_fontsize=12.5,
        frameon=False,
        ncol=2,
        columnspacing=1.0,
    )

    figure.subplots_adjust(left=0.052, right=0.999, bottom=0.075, top=0.999, wspace=0.055)

    png_path = SCRIPT_DIR / "source_only_generalization.png"
    pdf_path = SCRIPT_DIR / "source_only_generalization.pdf"
    figure.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0)
    plt.close(figure)

    print(f"PNG saved to: {png_path}")
    print(f"PDF saved to: {pdf_path}")


if __name__ == "__main__":
    main()

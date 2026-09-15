from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
METRICS = ("UF1", "UAR")
METHODS = ("STSTNet", "Anchor-based", "MEFlowNet-based")

RESULTS = {
    "MMEW-only Training Pool": {
        "STSTNet": (70.00, 69.92),
        "Anchor-based": (71.39, 74.32),
        "MEFlowNet-based": (73.88, 78.56),
    },
    "Shared Training Pool": {
        "STSTNet": (65.93, 65.58),
        "Anchor-based": (78.13, 80.28),
        "MEFlowNet-based": (80.37, 82.60),
    },
}

METRIC_COLORS = {
    "UF1": "#8CC8B5",
    "UAR": "#F2B277",
}

METRIC_TEXT_COLORS = {
    "UF1": "#2F7968",
    "UAR": "#B76A2C",
}

def annotate_bars(axis: plt.Axes, bars, metric: str) -> None:

    for bar in bars:
        y_value = float(bar.get_y() + bar.get_height())
        axis.annotate(
            f"{y_value:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, y_value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=METRIC_TEXT_COLORS[metric],
        )


def plot_training_pool(axis: plt.Axes, pool_name: str) -> None:
    x = np.arange(len(METHODS), dtype=np.float64)
    width = 0.34
    baseline = 60.0

    uf1_values = np.asarray(
        [RESULTS[pool_name][method][0] for method in METHODS],
        dtype=np.float64,
    )
    uar_values = np.asarray(
        [RESULTS[pool_name][method][1] for method in METHODS],
        dtype=np.float64,
    )
    uf1_bars = axis.bar(
            x - width / 2.0,
            uf1_values - baseline,
            width,
            bottom=baseline,
            label="UF1",
            color=METRIC_COLORS["UF1"],
            edgecolor="black",
            linewidth=0.75,
            zorder=3,
    )
    uar_bars = axis.bar(
            x + width / 2.0,
            uar_values - baseline,
            width,
            bottom=baseline,
            label="UAR",
            color=METRIC_COLORS["UAR"],
            edgecolor="black",
            linewidth=0.75,
            zorder=3,
    )
    annotate_bars(axis, uf1_bars, "UF1")
    annotate_bars(axis, uar_bars, "UAR")

    axis.set_title(pool_name, fontsize=14, fontweight="bold", pad=8)
    axis.set_xticks(x, METHODS)
    axis.set_xlim(-0.42, len(METHODS) - 0.58)
    axis.set_ylim(baseline, 86.0)
    axis.set_yticks(np.arange(60.0, 85.1, 5.0))
    axis.grid(axis="y", linestyle="--", linewidth=0.75, alpha=0.45, zorder=0)
    axis.tick_params(axis="both", labelsize=11.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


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
        figsize=(6.8, 3),
        sharey=True,
        constrained_layout=False,
    )
    plot_training_pool(axes[0], "MMEW-only Training Pool")
    plot_training_pool(axes[1], "Shared Training Pool")

    axes[0].set_ylabel("Performance (%)", fontsize=13, fontweight="bold")
    axes[0].legend(
        loc="upper right",
        fontsize=11,
        frameon=False,
        ncol=2,
        columnspacing=1.2,
        handlelength=2.0,
    )

    figure.subplots_adjust(left=0.065, right=0.998, bottom=0.12, top=0.91, wspace=0.08)

    png_path = SCRIPT_DIR / "cross_dataset_mmew.png"
    pdf_path = SCRIPT_DIR / "cross_dataset_mmew.pdf"
    figure.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0)
    plt.close(figure)

    print(f"PNG saved to: {png_path}")
    print(f"PDF saved to: {pdf_path}")


if __name__ == "__main__":
    main()

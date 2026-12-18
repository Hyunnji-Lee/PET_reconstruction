"""Create paired seed plots for the static-versus-adjoint factorial study."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "runs/experiments/qoi_directional_factorial_v2"
DEFAULT_OUT = ROOT / "runs/comparisons/main_and_adjoint_summary/adjoint_paired_effects"

METHODS = {
    ("GT", "Static"): "static",
    ("GT", "Adjoint"): "gt_adjoint",
    ("Teacher", "Static"): "teacher_static",
    ("Teacher", "Adjoint"): "adjoint",
}
COLORS = {"GT": "#277DA1", "Teacher": "#D97732"}
MARKERS = {2027: "o", 2028: "s"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_metrics() -> dict[tuple[int, str, str], float]:
    values: dict[tuple[int, str, str], float] = {}
    for row in read_rows(RESULTS / "factorial_summary.csv"):
        values[(int(row["seed"]), row["method"], "ratio")] = float(row["mean_qoi_abs_error"])
    for row in read_rows(RESULTS / "factorial_physics_summary.csv"):
        values[(int(row["seed"]), row["method"], "deviance")] = float(row["expected_deviance"])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    values = load_metrics()
    seeds = sorted({key[0] for key in values})
    if seeds != [2027, 2028]:
        raise ValueError(f"Expected paired seeds 2027 and 2028, found {seeds}")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), constrained_layout=True)
    xbase = {("GT", "Static"): 0.0, ("GT", "Adjoint"): 1.0,
             ("Teacher", "Static"): 3.0, ("Teacher", "Adjoint"): 4.0}
    panels = [
        (axes[0], "ratio", "Ratio MAE ↓", False),
        (axes[1], "deviance", "Expected sinogram deviance ↓ · log scale", True),
    ]

    for ax, metric, title, log_scale in panels:
        for endpoint in ("GT", "Teacher"):
            for seed, marker, xshift in ((2027, "o", -0.055), (2028, "s", 0.055)):
                xs, ys = [], []
                for transport in ("Static", "Adjoint"):
                    method = METHODS[(endpoint, transport)]
                    xs.append(xbase[(endpoint, transport)] + xshift)
                    ys.append(values[(seed, method, metric)])
                ax.plot(xs, ys, color=COLORS[endpoint], marker=marker,
                        markersize=6.5, linewidth=1.6, alpha=0.9, zorder=3)
                for x, y in zip(xs, ys):
                    label = f"{y:.3f}"
                    offset = (0, 8 if metric == "deviance" or seed == 2027 else -13)
                    ax.annotate(label, (x, y), xytext=offset,
                                textcoords="offset points", ha="center",
                                va="bottom" if metric == "deviance" or seed == 2027 else "top", fontsize=8)
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(0.04, 3.0)
        ax.set_title(title, fontsize=12, weight="medium")
        ax.set_xticks([0, 1, 3, 4], ["Static", "Adjoint", "Static", "Adjoint"])
        ax.set_xlim(-0.55, 4.55)
        ax.set_ylabel("Absolute ratio error" if metric == "ratio" else "Deviance")
        ax.grid(axis="y", color="#D9DDE1", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(2, color="#A8ADB3", linewidth=0.8, linestyle="--")
        if metric == "ratio":
            ymin = min(values[(s, m, metric)] for s in seeds for m in set(METHODS.values()))
            ymax = max(values[(s, m, metric)] for s in seeds for m in set(METHODS.values()))
            ax.set_ylim(ymin - 0.018, ymax + 0.025)
        ax.text(0.5, -0.24, "GT endpoint", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9)
        ax.text(3.5, -0.24, "Teacher endpoint", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9)

    legend = [
        Line2D([0], [0], color=COLORS["GT"], lw=2, label="GT sensitivity source"),
        Line2D([0], [0], color=COLORS["Teacher"], lw=2, label="Teacher sensitivity source"),
        Line2D([0], [0], color="#555555", marker=MARKERS[2027], lw=0, label="Seed 2027"),
        Line2D([0], [0], color="#555555", marker=MARKERS[2028], lw=0, label="Seed 2028"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1.12),
               ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Static-to-adjoint changes by sensitivity endpoint",
                 fontsize=14, weight="medium", y=1.19)
    fig.savefig(args.out.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.out.with_suffix(".png"))
    print(args.out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()

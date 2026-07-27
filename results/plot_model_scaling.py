"""
Figure: RAG's retention benefit vs model capacity.

Reads the sweep CSV (written by run_llm_sweep.py --csv) and plots, as small
multiples (one column per model), on-profile retention and allocation
efficiency vs catalogue size N, with error bars (std over seeds). Two
redundantly-encoded series (full-catalogue vs RAG: colour + linestyle +
marker) so it reads under colour-vision deficiency.

    python results/plot_model_scaling.py [results/sweep_10seed.csv]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CSV model id -> display label, in ascending-capacity order.
MODEL_LABELS = [
    ("qwen3:0.6b", "Qwen3 0.6B"),
    ("qwen3:1.7b", "Qwen3 1.7B"),
    ("qwen3:8b", "Qwen3 8B"),
]

FULL_C = "#0072B2"   # Okabe-Ito blue
RAG_C = "#D55E00"    # Okabe-Ito vermillion
INK = "#222222"
MUTED = "#8a8a8a"


MODEL_ALIASES = {"qwen3:latest": "qwen3:8b", "qwen3": "qwen3:8b"}


def load(csv_path):
    rows = defaultdict(list)
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            r["model"] = MODEL_ALIASES.get(r["model"], r["model"])
            rows[r["model"]].append(r)
    for model in rows:
        rows[model].sort(key=lambda r: int(r["N"]))
    return rows


def series(rows, mean_key, std_key):
    N = [int(r["N"]) for r in rows]
    mean = [float(r[mean_key]) * 100 for r in rows]
    # "zero" is a sentinel for series that have no dispersion to show.
    std = [0.0] * len(rows) if std_key == "zero" else [float(r[std_key]) * 100 for r in rows]
    return N, mean, std


def plot_panel(ax, rows, full_mean, full_std, rag_mean, rag_std):
    N, fm, fs = series(rows, full_mean, full_std)
    _, rm, rs = series(rows, rag_mean, rag_std)
    ax.errorbar(N, fm, yerr=fs, color=FULL_C, marker="o", markersize=5, linewidth=2,
                linestyle="-", capsize=3, label="Off-the-shelf (full catalogue)")
    ax.errorbar(N, rm, yerr=rs, color=RAG_C, marker="s", markersize=5, linewidth=2,
                linestyle="--", capsize=3, label="RAG (top-8 window)")
    ax.set_xticks(N)
    ax.set_ylim(0, 100)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "sweep_10seed.csv"
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path} — run run_llm_sweep.py --csv {csv_path} first")

    data = load(csv_path)
    seeds = next(iter(data.values()))[0]["seeds"]

    models = [(mid, label) for mid, label in MODEL_LABELS if mid in data]
    # de-dup labels (qwen3:latest / qwen3 both map to 8B)
    seen, ordered = set(), []
    for mid, label in models:
        if label not in seen:
            seen.add(label)
            ordered.append((mid, label))
    models = ordered

    has_abstain = "full_abstain_rate" in next(iter(data.values()))[0]
    n_rows = 3 if has_abstain else 2

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(n_rows, len(models),
                             figsize=(3.7 * len(models), 3.2 * n_rows),
                             sharex=True, sharey="row", squeeze=False)

    for col, (mid, label) in enumerate(models):
        rows = data[mid]
        plot_panel(axes[0][col], rows, "full_onprofile_mean", "full_onprofile_std",
                   "rag_onprofile_mean", "rag_onprofile_std")
        if has_abstain:
            # No SE column for a rate over bidders; pass the mean twice and
            # zero the bars by reusing the same key.
            plot_panel(axes[1][col], rows, "full_abstain_rate", "zero",
                       "rag_abstain_rate", "zero")
        plot_panel(axes[n_rows - 1][col], rows, "full_eff_mean", "full_eff_std",
                   "rag_eff_mean", "rag_eff_std")
        axes[0][col].set_title(label, fontsize=12, color=INK, pad=8,
                               fontweight="bold" if "0.6B" in label else "normal")

    axes[0][0].set_ylabel("On-profile picks (%)\n(when a bid is made)", fontsize=10, color=INK)
    if has_abstain:
        axes[1][0].set_ylabel("Abstention rate (%)\n(no bid produced)", fontsize=10, color=INK)
    axes[n_rows - 1][0].set_ylabel("Allocation efficiency (%)\n(vs oracle; noisier)",
                                   fontsize=10, color=INK)
    for col in range(len(models)):
        axes[n_rows - 1][col].set_xlabel("Catalogue size N", fontsize=10, color=INK)
        for row in range(n_rows):
            axes[row][col].axvspan(20, 28, color="#f2c94c", alpha=0.12, zorder=0)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Retrieval lets small models bid at all: abstention collapses, "
                 "and picks stay on-profile",
                 fontsize=13, color=INK, fontweight="bold", y=1.0)
    fig.text(0.5, 0.005,
             f"Auction 1 (28-item catalogue), N=6-28, fixed RAG window top_k=8, {seeds} seeds. "
             "On-profile is micro-averaged over pooled picks (bars = binomial SE) and is "
             "conditional on a bid being made; abstention is reported separately. "
             "Shaded = 20+ item regime.",
             ha="center", fontsize=8, color=MUTED)

    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    out = Path(__file__).resolve().parent
    fig.savefig(out / "model_scaling.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "model_scaling.svg", bbox_inches="tight")
    print(f"wrote {out / 'model_scaling.png'} and .svg  (from {csv_path.name}, {seeds} seeds)")


if __name__ == "__main__":
    main()

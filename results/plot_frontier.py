"""
Figure: welfare against elicitation cost.

Each point is one configuration: model x retrieval x bidding format. Up and to
the left is better, meaning more welfare for fewer tokens. The line joining a
model's 1-bundle point to its 5-bundle point shows what the richer bidding
language bought it.

The x axis is log scale because the full-catalogue conditions cost roughly ten
times what the RAG conditions cost. On a linear axis they would all pile up
against the right edge and the differences between them would vanish.

Everything is encoded twice so the figure survives being printed in greyscale
or read by someone with colour-vision deficiency:
  colour      -> model size
  fill        -> hollow is full catalogue, solid is RAG
  shape       -> circle is 1 bundle, square is 5 bundles

    python results/plot_frontier.py [results/xor_results.csv]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODEL_COLOR = {           # Okabe-Ito
    "qwen3:0.6b": "#0072B2",   # blue
    "qwen3:1.7b": "#E69F00",   # orange
    "qwen3:8b": "#009E73",     # green
}
MODEL_LABEL = {"qwen3:0.6b": "Qwen3 0.6B", "qwen3:1.7b": "Qwen3 1.7B", "qwen3:8b": "Qwen3 8B"}
INK, MUTED = "#222222", "#8a8a8a"

# The CSV records whatever OLLAMA_MODEL was set to, so the 8B arrives under
# several tags. Normalise to the canonical ids used above.
MODEL_ALIASES = {"qwen3:latest": "qwen3:8b", "qwen3": "qwen3:8b", "qwen3:8b": "qwen3:8b"}


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["model"] = MODEL_ALIASES.get(r["model"], r["model"])
            if r["model"] not in MODEL_COLOR:
                raise SystemExit(
                    f"unknown model '{r['model']}' in {path}; "
                    f"add it to MODEL_COLOR/MODEL_LABEL or MODEL_ALIASES"
                )
            r["N"] = int(r["N"])
            r["bundles"] = int(r["bundles"])
            r["welfare_pct"] = float(r["welfare_pct"])
            r["tokens"] = int(r["tokens"])
            rows.append(r)
    return rows


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "xor_results.csv"
    rows = load(path)

    plt.rcParams["font.family"] = "DejaVu Sans"
    sizes = sorted({r["N"] for r in rows})
    fig, axes = plt.subplots(1, len(sizes), figsize=(6.2 * len(sizes), 5.4), squeeze=False)

    for col, n in enumerate(sizes):
        ax = axes[0][col]
        subset = [r for r in rows if r["N"] == n]

        # connect 1-bundle -> 5-bundle for each (model, retrieval)
        pairs = defaultdict(dict)
        for r in subset:
            pairs[(r["model"], r["retrieval"])][r["bundles"]] = r
        for (model, retrieval), byb in pairs.items():
            if 1 in byb and 5 in byb:
                ax.plot([byb[1]["tokens"], byb[5]["tokens"]],
                        [byb[1]["welfare_pct"], byb[5]["welfare_pct"]],
                        color=MODEL_COLOR[model], alpha=0.35, linewidth=1.4,
                        linestyle="-" if retrieval == "rag" else "--", zorder=1)

        for r in subset:
            filled = r["retrieval"] == "rag"
            ax.scatter(r["tokens"], r["welfare_pct"],
                       s=110 if r["bundles"] == 5 else 70,
                       marker="s" if r["bundles"] == 5 else "o",
                       facecolor=MODEL_COLOR[r["model"]] if filled else "none",
                       edgecolor=MODEL_COLOR[r["model"]], linewidth=1.8, zorder=3)

        ax.set_xscale("log")
        ax.set_xlabel("Elicitation cost (tokens per auction round, log scale)",
                      fontsize=10, color=INK)
        ax.set_ylim(0, 100)
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_title(f"N = {n} items", fontsize=12, color=INK, pad=8)

        ax.annotate("better", xy=(0.06, 0.93), xycoords="axes fraction",
                    fontsize=9, color=MUTED, style="italic")
        ax.annotate("", xy=(0.03, 0.97), xytext=(0.16, 0.88), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))

    axes[0][0].set_ylabel("Welfare (% of perfect-elicitation optimum)", fontsize=10, color=INK)

    model_handles = [Line2D([], [], color=c, marker="o", linestyle="", markersize=8,
                            label=MODEL_LABEL[m]) for m, c in MODEL_COLOR.items()]
    style_handles = [
        Line2D([], [], color=INK, marker="o", linestyle="", markerfacecolor="none",
               markersize=8, label="full catalogue"),
        Line2D([], [], color=INK, marker="o", linestyle="", markersize=8, label="RAG top-8"),
        Line2D([], [], color=INK, marker="o", linestyle="", markerfacecolor="none",
               markersize=7, label="1 bundle"),
        Line2D([], [], color=INK, marker="s", linestyle="", markerfacecolor="none",
               markersize=9, label="5 bundles (XOR)"),
    ]
    fig.legend(handles=model_handles + style_handles, loc="upper center", ncol=7,
               frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.955))

    fig.suptitle("Welfare per token: RAG + multi-bundle bidding lets small models "
                 "outperform an 8B at a fraction of the elicitation cost",
                 fontsize=12.5, color=INK, fontweight="bold", y=1.0)
    fig.text(0.5, 0.005,
             "Each point = one configuration (3 seeds). Lines join 1-bundle to 5-bundle "
             "for the same model/retrieval. Welfare is measured against the exact oracle optimum.",
             ha="center", fontsize=8.5, color=MUTED)

    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    out = Path(__file__).resolve().parent
    fig.savefig(out / "frontier.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "frontier.svg", bbox_inches="tight")
    print(f"wrote {out / 'frontier.png'} and .svg")


if __name__ == "__main__":
    main()

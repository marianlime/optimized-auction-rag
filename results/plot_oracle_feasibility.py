"""
Figure: which oracle engine is usable on which axis.

Condition (d) of the experiment plan needs an exact welfare optimum in BOTH
scenarios. Neither engine covers both axes on its own, and the reason is
structural rather than incidental:

  branch-and-bound recurses over BIDDERS, at depth equal to the bidder count,
  with each bidder's menu sorted by value and pruned by a suffix bound. More
  items make menus longer, which it prunes through. More bidders make the
  search deeper, which it cannot.

  the MILP has one binary per (bidder, bundle) pair. More bidders add columns
  linearly. More items add them combinatorially, so it drowns.

So branch-and-bound owns the catalogue-size axis and the MILP owns the
bidder-count axis. Scenario 1 varies catalogue size, which is why its
denominator is secure: the full 200-item optimum solves exactly in 50s.

Reads results/oracle_feasibility.csv. Failures are drawn as hollow markers at
the time cap, so an engine that did not finish is visible rather than absent -
a missing point reads as "not measured", which is the wrong story.

    PYTHONPATH=python python3 results/plot_oracle_feasibility.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENGINE_LABEL = {"bb": "Branch-and-bound", "milp": "MILP (HiGHS)"}
# Redundant encoding: colour + linestyle + marker, so it survives greyscale
# printing and colour-vision deficiency.
ENGINE_STYLE = {
    "bb": {"color": "#1b6ca8", "linestyle": "-", "marker": "o"},
    "milp": {"color": "#c1440e", "linestyle": "--", "marker": "s"},
}
FAIL_LABEL = {"timeout": "did not finish", "no_incumbent": "no feasible solution"}


def load(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["n_items"] = int(r["n_items"])
        r["n_bidders"] = int(r["n_bidders"])
        r["seconds"] = float(r["seconds"]) if r["seconds"] else None
        r["cap_seconds"] = float(r["cap_seconds"]) if r["cap_seconds"] else None
    return rows


def panel(ax, rows, axis, xkey, xlabel, title, subtitle):
    for engine in ("bb", "milp"):
        series = sorted(
            (r for r in rows if r["axis"] == axis and r["engine"] == engine),
            key=lambda r: r[xkey],
        )
        if not series:
            continue

        style = ENGINE_STYLE[engine]
        ok = [r for r in series if r["status"] == "optimal"]
        bad = [r for r in series if r["status"] != "optimal"]

        if ok:
            # A one-point series draws no line, so widen the marker to keep it
            # as visible as the series it is being compared against.
            ax.plot([r[xkey] for r in ok], [r["seconds"] for r in ok],
                    label=ENGINE_LABEL[engine],
                    markersize=6 if len(ok) > 1 else 9,
                    linewidth=1.8, **style)

        # Failures sit at the cap, hollow, so "tried and failed" is distinct
        # from "never run".
        for r in bad:
            y = r["cap_seconds"] or r["seconds"] or 1.0
            ax.plot([r[xkey]], [y], marker="x", markersize=9, linewidth=0,
                    markeredgewidth=2.2, color=style["color"])

        if bad:
            first = min(bad, key=lambda r: r[xkey])
            cap = first["cap_seconds"] or 0
            ax.annotate(
                f"{ENGINE_LABEL[engine]}:\n{FAIL_LABEL.get(first['status'], first['status'])}\nfrom {first[xkey]} onward",
                xy=(first[xkey], cap),
                xytext=(0.06, 0.42), textcoords="axes fraction",
                fontsize=7.5, color=style["color"],
                arrowprops=dict(arrowstyle="->", color=style["color"], lw=1.0),
            )

    caps = [r["cap_seconds"] for r in rows if r["axis"] == axis and r["cap_seconds"]]
    if caps:
        ax.axhline(max(caps), color="0.55", linewidth=0.9, linestyle=":")
        ax.text(0.98, max(caps) * 1.12, f"{max(caps):.0f}s cap", fontsize=7,
                color="0.4", ha="right", transform=ax.get_yaxis_transform())

    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, pad=12)
    ax.text(0.5, 1.015, subtitle, fontsize=7.5, color="0.35",
            ha="center", transform=ax.transAxes)
    ax.grid(True, which="major", linewidth=0.4, alpha=0.4)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/oracle_feasibility.csv")
    parser.add_argument("--out", default="results/oracle_feasibility")
    args = parser.parse_args()

    rows = load(args.csv)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)

    panel(left, rows, "items", "n_items",
          "Catalogue size (items)",
          "Scenario 1 axis: catalogue size",
          "5 bidders, bundles up to 3, auction 2")
    panel(right, rows, "bidders", "n_bidders",
          "Bidders",
          "Orthogonal axis: bidder count",
          "28 items, bundles up to 3, auction 1")

    left.set_ylabel("Solve time (s, log scale)")
    left.legend(loc="upper left", fontsize=8, frameon=False)

    fig.suptitle(
        "Exact welfare optimum: each engine covers one axis, and scenario 1 "
        "needs the one that works",
        fontsize=11, y=1.00,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out.with_suffix(f".{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

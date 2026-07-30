from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_LABELS = {
    "qwen3:0.6b": "Qwen3 0.6B",
    "qwen3:1.7b": "Qwen3 1.7B",
    "qwen3:8b": "Qwen3 8B",
}

MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", "-.", ":"]


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(
                row
                for row in csv.DictReader(handle)
                if row.get("model", "").strip()
            )

    return rows


def as_int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")

    plt.close(fig)

    print(
        f"Wrote {path.with_suffix('.pdf')} "
        f"and {path.with_suffix('.png')}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot the 28-item retrieval-budget experiment."
    )

    parser.add_argument(
        "csv",
        nargs="+",
        help="One or more sweep summary CSV files",
    )

    parser.add_argument(
        "--out-dir",
        default="results/final",
    )

    args = parser.parse_args()

    rows = read_rows([Path(path) for path in args.csv])

    baselines: dict[
        tuple[int, str, int],
        dict[str, str],
    ] = {}

    rag_rows: dict[
        tuple[int, str, int],
        dict[int, dict[str, str]],
    ] = defaultdict(dict)

    for row in rows:
        key = (
            as_int(row, "auction_id"),
            row["model"],
            as_int(row, "N"),
        )

        if row["condition"] == "full_ranked":
            baselines[key] = row

        elif row["condition"] == "rag":
            rag_rows[key][as_int(row, "top_k")] = row

    usable = [
        key
        for key in rag_rows
        if key in baselines
    ]

    if not usable:
        raise SystemExit(
            "No matching full_ranked baseline and RAG rows were found."
        )

    usable.sort(key=lambda key: (key[2], key[1]))

    out_dir = Path(args.out_dir)

    # ---------------------------------------------------------
    # Figure 1: allocation efficiency retained against baseline
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    for index, key in enumerate(usable):
        _, model, n = key

        baseline_efficiency = as_float(
            baselines[key],
            "eff_mean",
        )

        points = sorted(rag_rows[key].items())

        x = [
            top_k
            for top_k, _ in points
        ]

        y = [
            100.0
            * as_float(row, "eff_mean")
            / baseline_efficiency
            for _, row in points
        ]

        label = MODEL_LABELS.get(model, model)

        if len({entry[2] for entry in usable}) > 1:
            label = f"{label}, N={n}"

        ax.plot(
            x,
            y,
            marker=MARKERS[index % len(MARKERS)],
            linestyle=LINESTYLES[index % len(LINESTYLES)],
            linewidth=1.8,
            label=label,
        )

    ax.axhline(
        100.0,
        linewidth=1.1,
        linestyle=":",
        label="Full-ranked baseline",
    )

    ax.set_xlabel("Retrieval budget $k$")
    ax.set_ylabel("Allocation efficiency retained (%)")
    ax.set_title("Allocation performance across retrieval budgets")

    ax.set_xticks(
        sorted({
            top_k
            for rows_by_k in rag_rows.values()
            for top_k in rows_by_k
        })
    )

    ax.grid(True, linewidth=0.7, alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        out_dir / "retrieval_budget_efficiency",
    )

    # ---------------------------------------------------------
    # Figure 2: retrieval coverage and prompt-token reduction
    # ---------------------------------------------------------

    by_k: dict[int, list[tuple[float, float]]] = defaultdict(list)

    for key in usable:
        full_tokens = as_float(
            baselines[key],
            "prompt_tokens_mean",
        )

        for top_k, row in rag_rows[key].items():
            retrieval_ceiling = (
                100.0
                * as_float(row, "retrieval_ceiling_mean")
            )

            token_reduction = 100.0 * (
                1.0
                - as_float(row, "prompt_tokens_mean")
                / full_tokens
            )

            by_k[top_k].append(
                (retrieval_ceiling, token_reduction)
            )

    x = sorted(by_k)

    retrieval_ceiling = [
        mean(value[0] for value in by_k[top_k])
        for top_k in x
    ]

    token_reduction = [
        mean(value[1] for value in by_k[top_k])
        for top_k in x
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    ax.plot(
        x,
        retrieval_ceiling,
        marker="o",
        linewidth=1.8,
        label="Retrieval value ceiling",
    )

    ax.plot(
        x,
        token_reduction,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        label="Prompt-token reduction",
    )

    ax.set_xlabel("Retrieval budget $k$")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Economic coverage and context reduction")
    ax.set_xticks(x)
    ax.set_ylim(0, 105)

    ax.grid(True, linewidth=0.7, alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        out_dir / "retrieval_budget_context",
    )


if __name__ == "__main__":
    main()

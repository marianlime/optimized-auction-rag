from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_ORDER = ["qwen3:0.6b", "qwen3:1.7b", "qwen3:8b"]

MODEL_LABELS = {
    "qwen3:0.6b": "Qwen3 0.6B",
    "qwen3:1.7b": "Qwen3 1.7B",
    "qwen3:8b": "Qwen3 8B",
}


def load_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(
                row
                for row in csv.DictReader(handle)
                if row.get("model", "").strip()
            )

    return rows


def save_figure(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {output.with_suffix('.pdf')}")
    print(f"Wrote {output.with_suffix('.png')}")


def annotate_bars(ax, bars) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.annotate(
            f"{value:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot the corrected 28-item model-capacity comparison."
    )
    parser.add_argument(
        "csv",
        nargs="+",
        help="One or more corrected sweep summary files",
    )
    parser.add_argument(
        "--out-dir",
        default="results/final",
    )
    args = parser.parse_args()

    rows = load_rows([Path(path) for path in args.csv])

    selected: dict[tuple[str, str], dict[str, str]] = {}

    for row in rows:
        if int(float(row["auction_id"])) != 1:
            continue

        if int(float(row["N"])) != 28:
            continue

        condition = row["condition"]
        model = row["model"]

        if condition == "full_ranked":
            selected[(model, condition)] = row

        elif (
            condition == "rag"
            and int(float(row["top_k"])) == 5
        ):
            selected[(model, condition)] = row

    models = [
        model
        for model in MODEL_ORDER
        if (model, "full_ranked") in selected
        and (model, "rag") in selected
    ]

    if not models:
        raise SystemExit(
            "No models with matching full_ranked and top-k=8 RAG rows found."
        )

    labels = [MODEL_LABELS.get(model, model) for model in models]
    positions = list(range(len(models)))
    width = 0.36

    # Allocation-efficiency figure
    full_efficiency = [
        100.0 * float(selected[(model, "full_ranked")]["eff_mean"])
        for model in models
    ]
    rag_efficiency = [
        100.0 * float(selected[(model, "rag")]["eff_mean"])
        for model in models
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    full_bars = ax.bar(
        [position - width / 2 for position in positions],
        full_efficiency,
        width,
        label="Full relevance-ranked catalogue",
    )
    rag_bars = ax.bar(
        [position + width / 2 for position in positions],
        rag_efficiency,
        width,
        label="RAG, top-k = 5",
    )

    annotate_bars(ax, full_bars)
    annotate_bars(ax, rag_bars)

    ax.set_xticks(positions, labels)
    ax.set_ylabel("Oracle-relative allocation efficiency (%)")
    ax.set_title("Effect of retrieval-limited prompting across model sizes")
    ax.set_ylim(0, max(full_efficiency + rag_efficiency) * 1.2)
    ax.grid(axis="y", linewidth=0.7, alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        Path(args.out_dir) / "model_capacity_efficiency",
    )

    # Accepted-action figure
    full_accepted = [
        100.0
        * float(selected[(model, "full_ranked")]["accepted_rate_mean"])
        for model in models
    ]
    rag_accepted = [
        100.0
        * float(selected[(model, "rag")]["accepted_rate_mean"])
        for model in models
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    full_bars = ax.bar(
        [position - width / 2 for position in positions],
        full_accepted,
        width,
        label="Full relevance-ranked catalogue",
    )
    rag_bars = ax.bar(
        [position + width / 2 for position in positions],
        rag_accepted,
        width,
        label="RAG, top-k = 5",
    )

    annotate_bars(ax, full_bars)
    annotate_bars(ax, rag_bars)

    ax.set_xticks(positions, labels)
    ax.set_ylabel("Accepted-action rate (%)")
    ax.set_title("Action reliability across model capacities")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linewidth=0.7, alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        Path(args.out_dir) / "model_capacity_reliability",
    )


if __name__ == "__main__":
    main()

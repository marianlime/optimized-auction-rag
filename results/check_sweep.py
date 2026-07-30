"""Structural checks and comparisons for run_llm_sweep.py outputs.

Supports files containing one full-catalogue baseline and multiple RAG top-k
budgets. Candidate equality is checked only when full_ranked and RAG truly use
the same top_k and top_k >= N.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path: str) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("model", "").strip()]


def as_int(row: dict[str, str], field: str) -> int:
    return int(float(row[field]))


def as_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/sweep.csv")
    parser.add_argument("--actions", default="results/sweep_actions.csv")
    args = parser.parse_args()

    summary = load_rows(args.summary)
    actions = load_rows(args.actions)
    errors: list[str] = []
    warnings: list[str] = []

    if not summary:
        raise SystemExit("ERROR: summary CSV contains no data rows")
    if not actions:
        raise SystemExit("ERROR: actions CSV contains no data rows")

    states = Counter(row["status"] for row in actions)
    allowed = {"accepted", "invalid", "abstained"}
    unexpected = sorted(set(states) - allowed)
    if unexpected:
        errors.append(f"unexpected action states: {unexpected}")

    for line_no, row in enumerate(actions, start=2):
        status = row["status"]
        reject_codes = row.get("reject_codes", "").strip()
        if status == "accepted" and reject_codes:
            errors.append(f"actions row {line_no}: accepted action has reject codes")
        if status == "invalid" and not reject_codes:
            errors.append(f"actions row {line_no}: invalid action has no reject code")

        shown_count = len(row.get("shown_item_ids", "").split())
        n = as_int(row, "N")
        top_k = as_int(row, "top_k")
        condition = row["condition"]
        expected = min(top_k, n) if condition == "rag" else n
        if shown_count != expected:
            errors.append(
                f"actions row {line_no}: {condition} showed {shown_count} items; "
                f"expected {expected} (N={n}, top_k={top_k})"
            )

    # Exact-candidate comparison is meaningful only for a matching top_k where
    # RAG is not truncated (top_k >= N). Different retrieval budgets are meant
    # to have different candidate sets and must not be compared here.
    keyed: dict[
      tuple[str, str, str, str, str, str, str],
      dict[str, str],
    ] = {}
    duplicate_keys = 0
    for row in actions:
        key = (
          row["auction_id"],
          row["model"],
          row["N"],
          row["top_k"],
          row["seed"],
          row["bidder_id"],
          row["condition"],
        )
        if key in keyed:
            duplicate_keys += 1
        keyed[key] = row
    if duplicate_keys:
        warnings.append(
            f"{duplicate_keys} duplicate action keys found; the same model/N/top_k/seed/"
            "bidder/condition may have been appended more than once"
        )

    compared = 0
    output_mismatches = 0
    for row in actions:
        if row["condition"] != "full_ranked":
            continue
        n = as_int(row, "N")
        top_k = as_int(row, "top_k")
        if top_k < n:
            continue
        rag_key = (
          row["auction_id"],
          row["model"],
          row["N"],
          row["top_k"],
          row["seed"],
          row["bidder_id"],
          "rag",
        )
        other = keyed.get(rag_key)
        if other is None:
            # A baseline-only run is valid; there may be no RAG k=N condition.
            continue
        compared += 1
        if row["shown_item_ids"] != other["shown_item_ids"]:
            errors.append(
                "candidate mismatch for identical full-ranked/RAG input "
                f"{rag_key[:-1]}"
            )
        if (row["status"], row["raw_item_ids"]) != (
            other["status"], other["raw_item_ids"]
        ):
            output_mismatches += 1

    if compared and output_mismatches:
        warnings.append(
            f"{output_mismatches}/{compared} genuinely identical full-ranked/RAG "
            "inputs produced different outputs"
        )

    # Report seed sensitivity without treating it as a structural failure.
    prompt_groups: dict[tuple[str, ...], set[tuple[str, str, str]]] = defaultdict(set)
    for row in actions:
        prompt_key = (
          row["auction_id"],
          row["model"],
          row["N"],
          row["top_k"],
          row["condition"],
          row["bidder_id"],
          row["shown_item_ids"],
        )
        outcome = (row["status"], row["raw_item_ids"], row["reject_codes"])
        prompt_groups[prompt_key].add(outcome)
    varying_groups = sum(len(outcomes) > 1 for outcomes in prompt_groups.values())

    # Baselines are indexed by model and N; RAG is additionally indexed by k.
    full_ranked: dict[
      tuple[int, str, int],
      dict[str, str],
    ] = {}
    rag_rows: list[dict[str, str]] = []
    baseline_duplicates = Counter()
    for row in summary:
        key = (
          as_int(row, "auction_id"),
          row["model"],
          as_int(row, "N"),
      )
        if row["condition"] == "full_ranked":
            baseline_duplicates[key] += 1
            full_ranked[key] = row
        elif row["condition"] == "rag":
            rag_rows.append(row)

    for key, count in baseline_duplicates.items():
        if count > 1:
            warnings.append(
                f"{count} full_ranked summary rows found for "
                f"auction={key[0]}, model={key[1]}, N={key[2]}; "
                "using the last one"
            )

    print(
        "auction_id,model,N,k,rag/full-ranked efficiency,"
        "rag/full-ranked selected value,"
        "prompt reduction,retrieval ceiling,accepted rate"
    )
    for rag in sorted(
        rag_rows,
        key=lambda r: (
          as_int(r, "auction_id"),
          r["model"],
          as_int(r, "N"),
          as_int(r, "top_k"),
        ),
    ):
        key = (
          as_int(rag, "auction_id"),
          rag["model"],
          as_int(rag, "N"),
        )
        full = full_ranked.get(key)
        if full is None:
            warnings.append(
                f"no full_ranked baseline for auction={key[0]}, "
                f"model={key[1]}, N={key[2]}, "
                f"RAG k={rag['top_k']}"
            )
            continue

        full_eff = as_float(full, "eff_mean")
        rag_eff = as_float(rag, "eff_mean")
        full_val = as_float(full, "selected_value_retention_mean")
        rag_val = as_float(rag, "selected_value_retention_mean")
        full_tok = as_float(full, "prompt_tokens_mean")
        rag_tok = as_float(rag, "prompt_tokens_mean")

        eff_ratio = rag_eff / full_eff if full_eff else 0.0
        val_ratio = rag_val / full_val if full_val else 0.0
        token_reduction = 1.0 - rag_tok / full_tok if full_tok else 0.0

        print(
            f"{as_int(rag, 'auction_id')},{rag['model']},"
            f"{as_int(rag, 'N')},{as_int(rag, 'top_k')},"
            f"{eff_ratio:.3f},{val_ratio:.3f},{token_reduction:.3f},"
            f"{as_float(rag, 'retrieval_ceiling_mean'):.3f},"
            f"{as_float(rag, 'accepted_rate_mean'):.3f}"
        )

    print(f"\naction states: {dict(states)}")
    print(
        f"seed sensitivity: {varying_groups}/{len(prompt_groups)} identical prompt "
        "groups produced more than one outcome"
    )

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        raise SystemExit(1)
    print("PASS: structural sweep checks completed")


if __name__ == "__main__":
    main()

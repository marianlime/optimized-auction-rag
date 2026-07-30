"""
Evaluate full-catalogue and retrieval-augmented LLM bidding proxies.

The principal experiment uses a controlled 28-item combinatorial auction with
five hand-written bidder profiles. Three prompting conditions are supported:

1. full_original:
   The model receives the complete catalogue in database order.

2. full_ranked:
   The model receives the complete catalogue ordered by semantic relevance.

3. rag:
   The model receives only the top-k semantically retrieved items.

The benchmark separately measures retrieval coverage, valid-action generation,
bidder-value retention, allocation efficiency, prompt-token usage, abstention
and invalid output. Keeping these measurements separate makes it possible to
distinguish failures caused by retrieval from failures caused by the language
model or winner-determination stage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.matching import score_item_for_bidder
from auction.proxy import proxy_best_bid
from auction.validation import validate_bid, violation_codes
from auction.wdp import active_engine, solve

CONDITIONS = ("full_original", "full_ranked", "rag")


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return 0.0, 0.0
    return statistics.mean(clean), statistics.stdev(clean) if len(clean) > 1 else 0.0


def best_value(bidder: dict, candidates: list[dict], max_bundle_size: int) -> int:
    action = proxy_best_bid(bidder, candidates, max_bundle_size=max_bundle_size)
    return int(action.get("valuation_cents", 0) or 0)


def collect_allocation(
    items: list[dict],
    bidders: list[dict],
    proxy_fn: Callable[[dict, list[dict]], dict],
    retrieve_fn: Callable[[dict], list[dict]],
    max_bundle_size: int,
    full_best_by_bidder: dict[int, int],
    action_context: dict,
) -> dict:
    """Run one condition once and keep raw actions separate from accepted bids."""
    by_id = {it["item_id"]: it for it in items}
    accepted_bids: list[dict] = []
    reject_counter: Counter = Counter()
    action_rows: list[dict] = []

    raw_total_picks = 0
    raw_relevant_picks = 0
    accepted_total_picks = 0
    accepted_relevant_picks = 0

    n_abstained = 0
    n_invalid = 0
    n_accepted = 0
    n_hallucinated = 0
    total_prompt_tokens = 0

    retrieval_ceiling_ratios: list[float] = []
    selected_value_retention: list[float] = []
    conditional_reasoning_retention: list[float] = []

    for bidder in bidders:
        candidates = retrieve_fn(bidder)
        shown_ids = [it["item_id"] for it in candidates]
        shown_set = set(shown_ids)
        bidder_id = bidder["bidder_id"]

        full_best = full_best_by_bidder[bidder_id]
        shown_best = best_value(bidder, candidates, max_bundle_size)
        retrieval_ceiling_ratios.append(shown_best / full_best if full_best else 0.0)

        action = proxy_fn(bidder, candidates)
        total_prompt_tokens += int(action.get("prompt_tokens", 0) or 0)

        raw_ids = list(action.get("item_ids") or [])
        for item_id in raw_ids:
            if item_id in by_id:
                raw_total_picks += 1
                if score_item_for_bidder(by_id[item_id], bidder) > 0:
                    raw_relevant_picks += 1

        base_row = {
            **action_context,
            "bidder_id": bidder_id,
            "shown_item_ids": " ".join(map(str, shown_ids)),
            "raw_item_ids": " ".join(map(str, raw_ids)),
            "action": action.get("action", ""),
            "prompt_tokens": int(action.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(action.get("completion_tokens", 0) or 0),
            "valuation_cents": int(action.get("valuation_cents", 0) or 0),
            "full_best_cents": full_best,
            "shown_best_cents": shown_best,
        }

        if action.get("action") != "TARGET_BUNDLE":
            n_abstained += 1
            selected_value_retention.append(0.0)
            action_rows.append({
                **base_row,
                "valid": 0,
                "status": "abstained",
                "reject_codes": "",
            })
            continue

        result = validate_bid(
            item_ids=raw_ids,
            price_cents=int(action.get("valuation_cents", 0) or 0),
            bidder=bidder,
            catalogue_items=items,
            shown_item_ids=shown_ids,
            committed_cents=0,
            max_bundle_size=max_bundle_size,
            enforce_reserve=False,
        )

        if not result["valid"]:
            codes = violation_codes(result)
            reject_counter.update(codes)
            n_invalid += 1
            if "HALLUCINATED_ITEM" in codes or "UNKNOWN_ITEM" in codes:
                n_hallucinated += 1
            selected_value_retention.append(0.0)
            action_rows.append({
                **base_row,
                "valid": 0,
                "status": "invalid",
                "reject_codes": "|".join(codes),
            })
            continue

        # Only accepted bids contribute to accepted-pick relevance.
        for item_id in raw_ids:
            accepted_total_picks += 1
            if score_item_for_bidder(by_id[item_id], bidder) > 0:
                accepted_relevant_picks += 1

        value = int(action["valuation_cents"])
        n_accepted += 1
        selected_value_retention.append(value / full_best if full_best else 0.0)
        conditional_reasoning_retention.append(value / shown_best if shown_best else 0.0)

        accepted_bids.append({
            "bid_id": len(accepted_bids) + 1,
            "bidder_id": bidder_id,
            "price_cents": value,
            "item_mask": build_mask([by_id[i]["bit_index"] for i in raw_ids]),
        })
        action_rows.append({
            **base_row,
            "valid": 1,
            "status": "accepted",
            "reject_codes": "",
        })

    allocation = solve(accepted_bids, enforce_one_bundle_per_bidder=True)
    n_bidders = len(bidders)

    return {
        "welfare": allocation["total_value_cents"],
        "n_bidders": n_bidders,
        "n_abstained": n_abstained,
        "n_invalid": n_invalid,
        "n_accepted": n_accepted,
        "n_hallucinated": n_hallucinated,
        "reject_counter": reject_counter,
        "raw_total_picks": raw_total_picks,
        "raw_relevant_picks": raw_relevant_picks,
        "accepted_total_picks": accepted_total_picks,
        "accepted_relevant_picks": accepted_relevant_picks,
        "raw_onprofile": raw_relevant_picks / raw_total_picks if raw_total_picks else math.nan,
        "accepted_onprofile": (
            accepted_relevant_picks / accepted_total_picks if accepted_total_picks else math.nan
        ),
        "abstain_rate": n_abstained / n_bidders,
        "invalid_rate": n_invalid / n_bidders,
        "accepted_rate": n_accepted / n_bidders,
        "hallucination_rate": n_hallucinated / n_bidders,
        "retrieval_ceiling": statistics.mean(retrieval_ceiling_ratios),
        "selected_value_retention": statistics.mean(selected_value_retention),
        "conditional_reasoning_retention": (
            statistics.mean(conditional_reasoning_retention)
            if conditional_reasoning_retention else math.nan
        ),
        "mean_prompt_tokens": total_prompt_tokens / n_bidders,
        "action_rows": action_rows,
    }


def build_condition_functions(items: list[dict], ranker, top_k: int):
    def full_original(_bidder):
        return list(items)

    def full_ranked(bidder):
        return ranker(items, bidder)

    def rag(bidder):
        return ranker(items, bidder)[:top_k]

    return {
        "full_original": full_original,
        "full_ranked": full_ranked,
        "rag": rag,
    }


def write_action_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fieldnames = [
        "model", "auction_id", "N", "top_k", "condition", "seed", "bidder_id",
        "status", "valid", "reject_codes", "action", "raw_item_ids", "shown_item_ids",
        "valuation_cents", "full_best_cents", "shown_best_cents",
        "prompt_tokens", "completion_tokens",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def write_summary_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fieldnames = [
        "model", "auction_id", "top_k", "seeds", "N", "condition", "oracle_cents",
        "eff_mean", "eff_std",
        "accepted_rate_mean", "accepted_rate_std",
        "invalid_rate_mean", "invalid_rate_std",
        "abstain_rate_mean", "abstain_rate_std",
        "hallucination_rate_mean", "hallucination_rate_std",
        "accepted_onprofile_mean", "accepted_onprofile_std",
        "raw_onprofile_mean", "raw_onprofile_std",
        "retrieval_ceiling_mean", "retrieval_ceiling_std",
        "selected_value_retention_mean", "selected_value_retention_std",
        "conditional_reasoning_retention_mean", "conditional_reasoning_retention_std",
        "prompt_tokens_mean", "prompt_tokens_std",
        "raw_total_picks", "accepted_total_picks", "reject_counts",
    ]
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def fmt_pair(values: list[float]) -> tuple[str, str]:
    m, s = mean_std(values)
    return f"{m:.6f}", f"{s:.6f}"


def main() -> None:
    # Heavy/runtime-only imports stay here so the metric regression test does not
    # require PostgreSQL, sentence-transformers, or Ollama dependencies.
    from auction.db import get_conn
    from auction.embeddings import make_inmemory_semantic_ranker
    from auction.llm_proxy import default_model, llm_proxy_bid
    from auction.oracle import solve_oracle_allocation
    from auction.retrieval import list_items

    parser = argparse.ArgumentParser(
    description=(
        "Evaluate full-catalogue and retrieval-limited LLM bidding "
        "conditions in a combinatorial auction."
    )
    )
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--sizes", default="28")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-bundle-size", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--csv", default="results/sweep_summary.csv")
    parser.add_argument("--dump-actions", default="results/sweep_actions.csv")
    args = parser.parse_args()

    selected_conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    unknown = [x for x in selected_conditions if x not in CONDITIONS]
    if unknown:
        parser.error(f"unknown conditions: {unknown}; choose from {CONDITIONS}")

    sizes = [int(x) for x in args.sizes.split(",")]
    model = default_model()

    with get_conn() as conn:
        all_items = list_items(conn, args.auction_id)

    if max(sizes) > len(all_items):
        raise SystemExit(
            f"auction {args.auction_id} has {len(all_items)} active items, "
            f"but --sizes asks for {max(sizes)}"
        )

    print(
        f"Validated sweep: model={model}, auction={args.auction_id}, sizes={sizes}, "
        f"top_k={args.top_k}, seeds={args.seeds}, temperature={args.temperature}"
    )
    print(f"WDP engine: {active_engine()}")
    print(f"conditions: {', '.join(selected_conditions)}")

    summary_rows: list[dict] = []

    for n in sizes:
        items = all_items[:n]
        ranker = make_inmemory_semantic_ranker(items)
        retrieve = build_condition_functions(items, ranker, args.top_k)

        # Deterministic bidder-level reference values used for decomposition.
        full_best_by_bidder = {
            b["bidder_id"]: best_value(b, items, args.max_bundle_size)
            for b in SYNTHETIC_BIDDERS
        }

        print(f"\nN={n}: computing exact allocation oracle...")
        oracle_value = solve_oracle_allocation(
            items, SYNTHETIC_BIDDERS, args.max_bundle_size
        )["total_value_cents"]
        print(f"N={n}: oracle=£{oracle_value / 100:.2f}")

        # With N <= top_k, ranked-full and RAG must show identical candidates.
        if n <= args.top_k:
            for bidder in SYNTHETIC_BIDDERS:
                a = [x["item_id"] for x in retrieve["full_ranked"](bidder)]
                b = [x["item_id"] for x in retrieve["rag"](bidder)]
                if a != b:
                    raise AssertionError("full_ranked and rag candidates differ when N <= top_k")

        runs: dict[str, list[dict]] = {c: [] for c in selected_conditions}

        for seed in range(args.seeds):
            def llm(bidder, candidates, _seed=seed):
                return llm_proxy_bid(
                    bidder,
                    candidates,
                    max_bundle_size=args.max_bundle_size,
                    seed=_seed,
                    temperature=args.temperature,
                )

            for condition in selected_conditions:
                result = collect_allocation(
                    items=items,
                    bidders=SYNTHETIC_BIDDERS,
                    proxy_fn=llm,
                    retrieve_fn=retrieve[condition],
                    max_bundle_size=args.max_bundle_size,
                    full_best_by_bidder=full_best_by_bidder,
                    action_context={
                        "model": model,
                        "auction_id": args.auction_id,
                        "N": n,
                        "top_k": args.top_k,
                        "condition": condition,
                        "seed": seed,
                    },
                )
                result["efficiency"] = result["welfare"] / oracle_value if oracle_value else 0.0
                runs[condition].append(result)
                if args.dump_actions:
                    write_action_rows(Path(args.dump_actions), result["action_rows"])

        for condition in selected_conditions:
            condition_runs = runs[condition]
            reject_totals = Counter()
            for run in condition_runs:
                reject_totals.update(run["reject_counter"])

            row = {
                "model": model,
                "auction_id": args.auction_id,
                "top_k": args.top_k,
                "seeds": args.seeds,
                "N": n,
                "condition": condition,
                "oracle_cents": oracle_value,
                "raw_total_picks": sum(r["raw_total_picks"] for r in condition_runs),
                "accepted_total_picks": sum(r["accepted_total_picks"] for r in condition_runs),
                "reject_counts": json.dumps(dict(sorted(reject_totals.items())), sort_keys=True),
            }

            metric_map = {
                "eff": "efficiency",
                "accepted_rate": "accepted_rate",
                "invalid_rate": "invalid_rate",
                "abstain_rate": "abstain_rate",
                "hallucination_rate": "hallucination_rate",
                "accepted_onprofile": "accepted_onprofile",
                "raw_onprofile": "raw_onprofile",
                "retrieval_ceiling": "retrieval_ceiling",
                "selected_value_retention": "selected_value_retention",
                "conditional_reasoning_retention": "conditional_reasoning_retention",
                "prompt_tokens": "mean_prompt_tokens",
            }
            for prefix, key in metric_map.items():
                m, s = fmt_pair([r[key] for r in condition_runs])
                row[f"{prefix}_mean"] = m
                row[f"{prefix}_std"] = s

            summary_rows.append(row)
            print(
                f"  {condition:13s} "
                f"eff={float(row['eff_mean']):.1%}  "
                f"accepted={float(row['accepted_rate_mean']):.1%}  "
                f"invalid={float(row['invalid_rate_mean']):.1%}  "
                f"abstain={float(row['abstain_rate_mean']):.1%}  "
                f"value-ret={float(row['selected_value_retention_mean']):.1%}"
            )

    if args.csv:
        write_summary_rows(Path(args.csv), summary_rows)
        print(f"\nwrote {args.csv}")
    if args.dump_actions:
        print(f"wrote {args.dump_actions}")


if __name__ == "__main__":
    main()

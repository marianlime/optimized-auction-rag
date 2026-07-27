"""
LLM focus-decay experiment: Qwen full-catalogue vs Qwen + semantic RAG.

For each condition, every synthetic bidder's proxy selects a bundle; picks pass
through the validation gate (unfiltered, so hallucinations are caught and
counted); accepted bids are priced at their true value_bundle and cleared by
winner determination; the allocation is scored against the oracle optimum.

Conditions:
  deterministic + RAG : upper bound on selection (not an LLM)
  Qwen full-catalogue : sees all N items - expected to lose focus as N grows
  Qwen + semantic RAG : sees only the top-k semantically retrieved items

The thesis signal is the gap between the two Qwen rows (allocation efficiency,
hallucination rate) - and how it widens with catalogue size N.

Usage from repo root (Ollama serving):
    set -a; source .env; set +a
    PYTHONPATH=python python python/scripts/run_llm_experiment.py --auction-id 2 --top-k 15
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.db import get_conn
from auction.embeddings import make_inmemory_semantic_ranker
from auction.llm_proxy import llm_proxy_bid, default_model
from auction.oracle import solve_oracle_allocation
from auction.proxy import proxy_best_bid
from auction.retrieval import list_items
from auction.validation import validate_bid, violation_codes
from auction.wdp import solve


def money(cents):
    return f"£{cents / 100:.2f}"


def run_condition(name, items, bidders, proxy_fn, retrieve_fn, max_bundle_size):
    """proxy_fn(bidder, candidates) -> action; retrieve_fn(bidder) -> candidate items."""
    catalogue_ids = [it["item_id"] for it in items]
    by_id = {it["item_id"]: it for it in items}

    accepted = []
    reject_counter = Counter()
    n_checks = 0
    n_hallucinated = 0

    for bidder in bidders:
        candidates = retrieve_fn(bidder)
        shown_ids = [it["item_id"] for it in candidates]

        action = proxy_fn(bidder, candidates)
        if action["action"] != "TARGET_BUNDLE":
            n_checks += 1
            continue

        item_ids = action["item_ids"]
        price = action["valuation_cents"]

        result = validate_bid(
            item_ids=item_ids, price_cents=price, bidder=bidder,
            catalogue_items=items, shown_item_ids=shown_ids,
            committed_cents=0, max_bundle_size=max_bundle_size,
            enforce_reserve=False,
        )
        if not result["valid"]:
            codes = violation_codes(result)
            reject_counter.update(codes)
            if "HALLUCINATED_ITEM" in codes or "UNKNOWN_ITEM" in codes:
                n_hallucinated += 1
            continue

        bit_indexes = [by_id[i]["bit_index"] for i in item_ids]
        accepted.append({
            "bid_id": len(accepted) + 1,
            "bidder_id": bidder["bidder_id"],
            "bidder_name": bidder["name"],
            "price_cents": price,
            "item_mask": build_mask(bit_indexes),
            "item_ids": item_ids,
        })

    allocation = solve(accepted, enforce_one_bundle_per_bidder=True)

    return {
        "name": name,
        "accepted": len(accepted),
        "checks": n_checks,
        "hallucinated_bidders": n_hallucinated,
        "rejects": dict(reject_counter),
        "allocation_value": allocation["total_value_cents"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--max-bundle-size", type=int, default=3)
    parser.add_argument("--n-items", type=int, default=0,
                        help="truncate catalogue to first N items (0 = all); the focus-stress dial")
    args = parser.parse_args()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)
    if args.n_items:
        items = items[:args.n_items]

    oracle = solve_oracle_allocation(items, SYNTHETIC_BIDDERS, args.max_bundle_size)
    oracle_value = oracle["total_value_cents"]

    ranker = make_inmemory_semantic_ranker(items)

    def semantic_topk(bidder):
        return ranker(items, bidder)[:args.top_k]

    def full_catalogue(bidder):
        return items

    conditions = [
        ("deterministic + RAG", proxy_best_bid_wrapper, semantic_topk),
        ("Qwen full-catalogue", llm_proxy_wrapper, full_catalogue),
        ("Qwen + semantic RAG", llm_proxy_wrapper, semantic_topk),
    ]

    from auction.wdp import active_engine
    print(f"LLM focus-decay experiment  (auction {args.auction_id}, "
          f"{len(items)} items, top_k={args.top_k}, model={default_model()})")
    print(f"Winner-determination engine: {active_engine()}")
    print(f"Oracle optimum: {money(oracle_value)}")
    print()
    print(f"{'condition':>22} | {'accept':>6} | {'check':>5} | {'halluc.':>7} | "
          f"{'allocation':>12} | {'alloc eff.':>10} | rejects")
    print("-" * 100)

    for name, proxy_fn, retrieve_fn in conditions:
        r = run_condition(name, items, SYNTHETIC_BIDDERS, proxy_fn, retrieve_fn,
                          args.max_bundle_size)
        eff = r["allocation_value"] / oracle_value if oracle_value else 0.0
        print(f"{name:>22} | {r['accepted']:>6} | {r['checks']:>5} | "
              f"{r['hallucinated_bidders']:>7} | {money(r['allocation_value']):>12} | "
              f"{eff:>9.1%} | {r['rejects'] or '-'}")


def proxy_best_bid_wrapper(bidder, candidates):
    return proxy_best_bid(bidder, candidates, max_bundle_size=3)


def llm_proxy_wrapper(bidder, candidates):
    return llm_proxy_bid(bidder, candidates, max_bundle_size=3)


if __name__ == "__main__":
    main()

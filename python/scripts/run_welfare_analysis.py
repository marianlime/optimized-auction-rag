"""
Welfare decomposition and value per token.

Three questions, in order:

1. How much welfare is actually achieved, measured against what perfect
   preference elicitation would achieve?
2. How much of the shortfall is the agent, and how much is the bidding format?
   The deterministic rows separate these. A deterministic proxy reasons
   perfectly over whatever it can see, so any gap it still shows is caused by
   the format or by retrieval, never by bad reasoning. Whatever gap the LLM
   shows on top of that is the agent's own.
3. What does each condition cost in tokens? RAG shrinks the prompt. The
   question is what that buys, which is why welfare per 1k tokens is reported
   rather than welfare alone.

Rows:
  perfect elicitation           -> the oracle. 100% by construction
  deterministic, full catalogue -> perfect reasoning, one bundle per bidder
  deterministic, RAG top-k      -> perfect reasoning over the retrieved window
  LLM, full catalogue           -> the off-the-shelf agent
  LLM, RAG top-k                -> the retrieval-augmented agent

Usage from repo root (Ollama serving):
    PYTHONPATH=python python python/scripts/run_welfare_analysis.py \
        --auction-id 1 --n-items 28 --top-k 8 --seeds 3
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.db import get_conn
from auction.embeddings import make_inmemory_semantic_ranker
from auction.llm_proxy import default_model, llm_proxy_bid
from auction.oracle import solve_oracle_allocation
from auction.proxy import proxy_best_bid
from auction.retrieval import list_items
from auction.validation import validate_bid
from auction.wdp import active_engine, solve


def money(cents):
    return f"£{cents / 100:.2f}"


def run_condition(items, bidders, proxy_fn, retrieve_fn, mbs):
    """Returns (welfare_cents, prompt_tokens, completion_tokens)."""
    by_id = {it["item_id"]: it for it in items}
    accepted = []
    prompt_tokens = completion_tokens = 0

    for bidder in bidders:
        candidates = retrieve_fn(bidder)
        shown_ids = [it["item_id"] for it in candidates]
        action = proxy_fn(bidder, candidates)

        prompt_tokens += action.get("prompt_tokens", 0)
        completion_tokens += action.get("completion_tokens", 0)

        if action["action"] != "TARGET_BUNDLE":
            continue

        result = validate_bid(
            item_ids=action["item_ids"], price_cents=action["valuation_cents"],
            bidder=bidder, catalogue_items=items, shown_item_ids=shown_ids,
            committed_cents=0, max_bundle_size=mbs, enforce_reserve=False,
        )
        if not result["valid"]:
            continue

        accepted.append({
            "bid_id": len(accepted) + 1,
            "bidder_id": bidder["bidder_id"],
            "price_cents": action["valuation_cents"],
            "item_mask": build_mask([by_id[i]["bit_index"] for i in action["item_ids"]]),
        })

    allocation = solve(accepted, enforce_one_bundle_per_bidder=True)
    return allocation["total_value_cents"], prompt_tokens, completion_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--n-items", type=int, default=0, help="0 = whole catalogue")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-bundle-size", type=int, default=3)
    args = parser.parse_args()
    mbs = args.max_bundle_size

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)
    if args.n_items:
        items = items[:args.n_items]

    oracle = solve_oracle_allocation(items, SYNTHETIC_BIDDERS, mbs)["total_value_cents"]
    ranker = make_inmemory_semantic_ranker(items)

    def rag(bidder):
        return ranker(items, bidder)[:args.top_k]

    def full(bidder):
        return items

    def det(b, c):
        return proxy_best_bid(b, c, mbs)

    print(f"Welfare decomposition & value-per-token")
    print(f"auction {args.auction_id}, N={len(items)} items, RAG top_k={args.top_k}, "
          f"model={default_model()}, seeds={args.seeds}, engine={active_engine()}")
    print(f"Perfect-elicitation optimum (oracle): {money(oracle)}")
    print()
    print(f"{'condition':>30} | {'welfare':>10} | {'% of opt':>8} | "
          f"{'tokens':>9} | {'welfare/1k tok':>14}")
    print("-" * 84)

    def row(label, welfare, tokens):
        share = welfare / oracle if oracle else 0.0
        per_k = (welfare / 100) / (tokens / 1000) if tokens else None
        tok_s = f"{tokens:,}" if tokens else "-"
        per_s = f"£{per_k:,.2f}" if per_k is not None else "-"
        print(f"{label:>30} | {money(welfare):>10} | {share:>7.1%} | "
              f"{tok_s:>9} | {per_s:>14}")

    row("perfect elicitation (oracle)", oracle, 0)

    det_full, _, _ = run_condition(items, SYNTHETIC_BIDDERS, det, full, mbs)
    row("deterministic, full catalogue", det_full, 0)

    det_rag, _, _ = run_condition(items, SYNTHETIC_BIDDERS, det, rag, mbs)
    row(f"deterministic, RAG top-{args.top_k}", det_rag, 0)

    for label, retrieve in (("LLM, full catalogue", full), (f"LLM, RAG top-{args.top_k}", rag)):
        welfares, tokens_list = [], []
        for seed in range(args.seeds):
            def llm(b, c, _s=seed):
                return llm_proxy_bid(b, c, max_bundle_size=mbs, seed=_s)
            w, pt, ct = run_condition(items, SYNTHETIC_BIDDERS, llm, retrieve, mbs)
            welfares.append(w)
            tokens_list.append(pt + ct)
        row(label, int(statistics.mean(welfares)), int(statistics.mean(tokens_list)))


if __name__ == "__main__":
    main()

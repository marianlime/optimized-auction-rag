"""
XOR bidding: does a richer bidding language let an agent express what it knows?

One bundle per bidder caps welfare at roughly 46% of the optimum on the 28-item
catalogue, no matter how good the agent is. That cap is a property of the
format, not the agent: independently chosen best bundles collide, so the solver
cannot seat them together. Real combinatorial auctions avoid this by letting a
bidder submit several alternative bundles and awarding at most one.

Four rows are reported:

  perfect elicitation -> unlimited bids. 100% by construction
  deterministic top-M -> each bidder submits its M highest-valued bundles
  LLM, 1 bundle       -> the restricted format
  LLM, M bundles      -> the same agent, same retrieval, richer language

Note on the deterministic row: it is a reference strategy, not an upper bound.
Picking the M highest-valued bundles produces near-duplicates that collide with
each other, so a more varied choice of M bundles can and does beat it.

Token cost is reported alongside welfare, because producing M bundles instead
of one costs more output. The question is whether the welfare gained is worth
the elicitation spent.

    PYTHONPATH=python python python/scripts/run_xor_experiment.py \
        --auction-id 1 --n-bundles 5 --seeds 3
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.db import get_conn
from auction.embeddings import make_inmemory_semantic_ranker
from auction.llm_proxy import default_model, llm_proxy_bid, llm_proxy_bundles
from auction.oracle import enumerate_valued_bundles, solve_assignment
from auction.retrieval import list_items
from auction.validation import validate_bid
from auction.wdp import solve


def money(cents):
    return f"£{cents / 100:.2f}"


def collect(items, bidders, get_bundles, retrieve_fn, mbs):
    """get_bundles(bidder, candidates) -> (list of bundle dicts, prompt_tok, comp_tok)."""
    by_id = {it["item_id"]: it for it in items}
    accepted, ptok, ctok = [], 0, 0

    for bidder in bidders:
        candidates = retrieve_fn(bidder)
        shown_ids = [it["item_id"] for it in candidates]
        bundles, p, c = get_bundles(bidder, candidates)
        ptok += p
        ctok += c

        for bundle in bundles:
            result = validate_bid(
                item_ids=bundle["item_ids"], price_cents=bundle["valuation_cents"],
                bidder=bidder, catalogue_items=items, shown_item_ids=shown_ids,
                committed_cents=0, max_bundle_size=mbs, enforce_reserve=False,
            )
            if not result["valid"]:
                continue
            accepted.append({
                "bid_id": len(accepted) + 1,
                "bidder_id": bidder["bidder_id"],
                "price_cents": bundle["valuation_cents"],
                "item_mask": build_mask([by_id[i]["bit_index"] for i in bundle["item_ids"]]),
            })

    allocation = solve(accepted, enforce_one_bundle_per_bidder=True)
    return allocation["total_value_cents"], ptok + ctok, len(accepted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--n-items", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--n-bundles", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-bundle-size", type=int, default=3)
    parser.add_argument("--csv", default=None,
                        help="append the four LLM rows to this CSV (feeds plot_frontier.py)")
    args = parser.parse_args()
    mbs, M = args.max_bundle_size, args.n_bundles

    csv_writer = csv_file = None
    if args.csv:
        path = Path(args.csv)
        new = not path.exists()
        csv_file = path.open("a", newline="")
        csv_writer = csv.writer(csv_file)
        if new:
            csv_writer.writerow(["model", "N", "retrieval", "bundles",
                                 "welfare_pct", "tokens", "welfare_per_1k"])

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)
    if args.n_items:
        items = items[:args.n_items]

    menus = [enumerate_valued_bundles(items, b, mbs) for b in SYNTHETIC_BIDDERS]
    oracle = solve_assignment(menus, SYNTHETIC_BIDDERS)["total_value_cents"]
    ceiling_m = solve_assignment([m[:M] for m in menus], SYNTHETIC_BIDDERS)["total_value_cents"]

    ranker = make_inmemory_semantic_ranker(items)

    def rag(bidder):
        return ranker(items, bidder)[:args.top_k]

    def full(bidder):
        return items

    print("XOR (multi-bundle) bidding experiment")
    print(f"auction {args.auction_id}, N={len(items)} items, RAG top_k={args.top_k}, "
          f"M={M} bundles/bidder, model={default_model()}, seeds={args.seeds}")
    print(f"Perfect-elicitation optimum: {money(oracle)}")
    print()
    print(f"{'condition':>28} | {'welfare':>10} | {'% opt':>6} | {'bids':>5} | "
          f"{'tokens':>8} | {'welfare/1k tok':>14}")
    print("-" * 90)

    def row(label, welfare, tokens, bids):
        per_k = (welfare / 100) / (tokens / 1000) if tokens else None
        print(f"{label:>28} | {money(welfare):>10} | "
              f"{welfare / oracle if oracle else 0:>5.1%} | {bids:>5} | "
              f"{(f'{tokens:,}' if tokens else '-'):>8} | "
              f"{(f'£{per_k:,.0f}' if per_k is not None else '-'):>14}")

    row("perfect elicitation (oracle)", oracle, 0, sum(len(m) for m in menus))
    row(f"deterministic top-{M} by value", ceiling_m, 0, M * len(SYNTHETIC_BIDDERS))

    def emit(retrieval_key, n_bundles, welfare, tokens):
        if csv_writer:
            per_k = (welfare / 100) / (tokens / 1000) if tokens else 0
            csv_writer.writerow([
                default_model(), len(items), retrieval_key, n_bundles,
                f"{100 * welfare / oracle if oracle else 0:.1f}", tokens, f"{per_k:.0f}",
            ])
            csv_file.flush()

    conditions = (("full catalogue", "full", full),
                  (f"RAG top-{args.top_k}", "rag", rag))

    for label, key, retrieve in conditions:
        # single-bundle baseline
        ws, ts, bs = [], [], []
        for seed in range(args.seeds):
            def one(bidder, candidates, _s=seed):
                a = llm_proxy_bid(bidder, candidates, max_bundle_size=mbs, seed=_s)
                bundles = [] if a["action"] != "TARGET_BUNDLE" else [{
                    "item_ids": a["item_ids"], "valuation_cents": a["valuation_cents"]}]
                return bundles, a.get("prompt_tokens", 0), a.get("completion_tokens", 0)
            w, t, b = collect(items, SYNTHETIC_BIDDERS, one, retrieve, mbs)
            ws.append(w); ts.append(t); bs.append(b)
        w1, t1 = int(statistics.mean(ws)), int(statistics.mean(ts))
        row(f"LLM {label}, 1 bundle", w1, t1, int(statistics.mean(bs)))
        emit(key, 1, w1, t1)

        # M-bundle XOR
        ws, ts, bs = [], [], []
        for seed in range(args.seeds):
            def many(bidder, candidates, _s=seed):
                a = llm_proxy_bundles(bidder, candidates, max_bundle_size=mbs,
                                      n_bundles=M, seed=_s)
                return a["bundles"], a.get("prompt_tokens", 0), a.get("completion_tokens", 0)
            w, t, b = collect(items, SYNTHETIC_BIDDERS, many, retrieve, mbs)
            ws.append(w); ts.append(t); bs.append(b)
        wm, tm = int(statistics.mean(ws)), int(statistics.mean(ts))
        row(f"LLM {label}, {M} bundles", wm, tm, int(statistics.mean(bs)))
        emit(key, M, wm, tm)

    if csv_file:
        csv_file.close()


if __name__ == "__main__":
    main()

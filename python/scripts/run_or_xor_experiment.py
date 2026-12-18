"""
What the one-bundle-per-bidder restriction was costing.

Until xor_group existed, a bidder could win at most one bundle, because
exclusivity was keyed on bidder_id. That was an implementation artifact rather
than a modelling choice: a bidder wanting two bundles that share no items had
no way to say so. This measures what that cost in welfare on the real
catalogue, rather than on a worked example.

Three conditions, because comparing one bundle per bidder against k bundles
per bidder would confound two separate things: having more bundles to choose
from, and being allowed to win several of them. Expressiveness is already
measured elsewhere (run_expressiveness.py), so the number of bids is held
fixed and only the grouping changes:

  XOR-1      -> one bundle per bidder. The old behaviour exactly
  XOR-k      -> k disjoint bundles per bidder, all in ONE group. The solver
                sees the same k bundles but may award at most one of them,
                which is what the old bidder_id key enforced
  OR-of-XOR  -> the same k bundles, each in its own group, so several can be
                awarded together

XOR-k against XOR-1 is the expressiveness effect. OR-of-XOR against XOR-k is
the language effect, with the bid count identical on both sides. Only the
second is new, and only the second is what xor_group bought.

Important: this reports allocation against allocation, never against the
oracle. The oracle gives each bidder one bundle, so it is not an upper bound
for a multi-group allocation and dividing by it would be meaningless (see
oracle.check_denominator_applies). A ratio of two allocations produced by the
same solver on the same items is well defined without a denominator, which is
what makes this measurable before the oracle is generalised.

The proxy here is deterministic on purpose. It picks disjoint bundles greedily
by true value, so it is an upper bound on what an LLM proxy could express with
the same budget of groups, and it isolates the effect of the bidding language
from the effect of the agent.

Usage (from repo root):
    PYTHONPATH=python python3 python/scripts/run_or_xor_experiment.py
    PYTHONPATH=python python3 python/scripts/run_or_xor_experiment.py --groups 1 2 3 4
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction import config
from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.db import get_conn
from auction.oracle import bundles_per_bidder
from auction.proxy import rag_proxy_disjoint_bundles
from auction.retrieval import list_items
from auction.wdp import active_engine, solve


def collect_bids(items, bidders, top_k, max_bundle_size, max_groups,
                 one_group=False):
    """
    Every bidder's actions turned into solver bids.

    one_group:
      False -> each action gets its own xor_group, so a bidder can win several
      True  -> all of a bidder's actions share one group, so at most one wins.
               Same bids, old semantics. This is the control

    Group ids only have to be distinct, so bidder_id and the action index are
    enough to keep one bidder's groups clear of everyone else's.
    """
    by_bit = {item["item_id"]: item["bit_index"] for item in items}
    bids = []
    next_bid_id = 1

    for bidder in bidders:
        actions = rag_proxy_disjoint_bundles(
            bidder, items, top_k=top_k,
            max_bundle_size=max_bundle_size, max_groups=max_groups,
        )

        for action in actions:
            if action["action"] != "TARGET_BUNDLE":
                continue

            bids.append({
                "bid_id": next_bid_id,
                "bidder_id": bidder["bidder_id"],
                # Distinct per (bidder, group), so a bidder's groups are
                # independent of each other and of everyone else's.
                "xor_group": (
                    bidder["bidder_id"] if one_group
                    else bidder["bidder_id"] * 1000 + action["group_index"]
                ),
                "price_cents": action["valuation_cents"],
                "item_mask": build_mask(
                    [by_bit[i] for i in action["item_ids"] if i in by_bit]
                ),
                "item_names": action["item_names"],
            })
            next_bid_id += 1

    return bids


def run(items, bidders, top_k, max_bundle_size, max_groups, one_group=False):
    bids = collect_bids(items, bidders, top_k, max_bundle_size, max_groups,
                        one_group=one_group)
    allocation = solve(bids, enforce_one_bundle_per_bidder=True, prefer_cpp=True)

    counts = bundles_per_bidder(allocation["winning_bids"])

    return {
        "max_groups": max_groups,
        "one_group": one_group,
        "bids_submitted": len(bids),
        "welfare_cents": allocation["total_value_cents"],
        "bundles_won": len(allocation["winning_bids"]),
        "multi_bundle_winners": sum(1 for n in counts.values() if n > 1),
        "max_bundles_one_bidder": max(counts.values()) if counts else 0,
        "winning_bids": allocation["winning_bids"],
        "engine": allocation.get("engine", "unknown"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=config.DEMO_AUCTION_ID)
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--max-bundle-size", type=int, default=config.MAX_BUNDLE_SIZE)
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--csv", default=None, help="write results here")
    args = parser.parse_args()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)

    bidders = SYNTHETIC_BIDDERS

    print(f"OR-of-XOR welfare gain")
    print(f"auction {args.auction_id}, {len(items)} items, {len(bidders)} bidders, "
          f"top_k={args.top_k}, max_bundle_size={args.max_bundle_size}, "
          f"engine={active_engine()}")
    print()

    # XOR-1 is the old world: one bundle each, one group each.
    baseline = run(items, bidders, args.top_k, args.max_bundle_size, 1)["welfare_cents"]

    rows = []
    for g in args.groups:
        xor = run(items, bidders, args.top_k, args.max_bundle_size, g, one_group=True)
        orx = run(items, bidders, args.top_k, args.max_bundle_size, g, one_group=False)
        rows.append((g, xor, orx))

    print(f"{'k':>3} | {'bids':>5} | {'XOR-k welfare':>14} | "
          f"{'OR-of-XOR welfare':>18} | {'language gain':>14} | "
          f"{'multi-bundle winners':>20}")
    print("-" * 98)
    for g, xor, orx in rows:
        assert xor["bids_submitted"] == orx["bids_submitted"], (xor, orx)
        gain = (orx["welfare_cents"] / xor["welfare_cents"]
                if xor["welfare_cents"] else 0.0)
        print(f"{g:>3} | {orx['bids_submitted']:>5} | "
              f"£{xor['welfare_cents'] / 100:>13,.2f} | "
              f"£{orx['welfare_cents'] / 100:>17,.2f} | "
              f"{gain - 1:>13.1%} | {orx['multi_bundle_winners']:>20}")

    print()
    print(f"XOR-1 baseline (one bundle per bidder): £{baseline / 100:,.2f}")
    print("XOR-k and OR-of-XOR submit identical bids at each k, so the gain")
    print("column is the bidding language alone, not the extra bundles.")

    g, xor, best = rows[-1]
    print()
    print(f"At k={g}: {best['multi_bundle_winners']} of {len(bidders)} bidders win "
          f"more than one bundle, up to {best['max_bundles_one_bidder']} each.")
    delta = best["welfare_cents"] - xor["welfare_cents"]
    if xor["welfare_cents"]:
        print(f"Language effect:       £{delta / 100:>9,.2f}  "
              f"({delta / xor['welfare_cents']:.1%} over XOR-{g})")
    if baseline:
        expr = xor["welfare_cents"] - baseline
        print(f"Expressiveness effect: £{expr / 100:>9,.2f}  "
              f"({expr / baseline:.1%} over XOR-1, already a known result)")

    print()
    print(f"OR-of-XOR allocation at k={best['max_groups']}:")
    for bid in sorted(best["winning_bids"], key=lambda b: b["bidder_id"]):
        name = next(b["name"] for b in bidders if b["bidder_id"] == bid["bidder_id"])
        print(f"  {name}: £{bid['price_cents'] / 100:,.2f} for "
              f"{bid.get('item_names', [])}")

    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["k", "bids_submitted", "xor_k_welfare_cents",
                             "or_of_xor_welfare_cents", "language_gain",
                             "bundles_won", "multi_bundle_winners",
                             "max_bundles_one_bidder", "xor_1_welfare_cents"])
            for g, xor, orx in rows:
                gain = (orx["welfare_cents"] / xor["welfare_cents"]
                        if xor["welfare_cents"] else 0)
                writer.writerow([
                    g, orx["bids_submitted"], xor["welfare_cents"],
                    orx["welfare_cents"], f"{gain:.6f}",
                    orx["bundles_won"], orx["multi_bundle_winners"],
                    orx["max_bundles_one_bidder"], baseline,
                ])
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

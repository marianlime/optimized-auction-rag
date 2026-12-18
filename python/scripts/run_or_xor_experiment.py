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
the language effect. Only the second is new, and only the second is what
xor_group bought.

Important: the two sides submit identical bids only while budgets are ignored.
Once the exposure gate applies they do not, and the reason is the finding. An
alternative costs a bidder nothing extra, because only the largest bid in a
group counts towards exposure and at most one of them can win. An independent
group adds its own price. So a bidder can offer many alternatives but few
independent groups, and the richer language is not free - it is paid for in
budget headroom. Both conditions are reported because the difference between
them is larger than the effect being measured.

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

Budgets are enforced the way ingest.submit_bid enforces them, by per-group
exposure. Skipping that inflates the result with bundles no winner could pay
for; --no-budget reproduces the unenforced version so the gap is visible.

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
                 one_group=False, enforce_budget=True):
    """
    Every bidder's actions turned into solver bids.

    one_group:
      False -> each action gets its own xor_group, so a bidder can win several
      True  -> all of a bidder's actions share one group, so at most one wins.
               Same bids, old semantics. This is the control

    enforce_budget:
      ingest.submit_bid refuses a bid once the bidder's exposure would pass its
      budget, exposure being the highest-priced accepted bid in each group
      summed across groups. This builds solver bids directly, so that gate has
      to be reproduced here or it does not apply at all.

      Important: without it the experiment overstates itself badly. A bidder
      with a £1,650 budget was being awarded four bundles worth £3,373.85 - no
      settlement could ever collect that, so the welfare credited to the
      bidding language included money that does not exist.

      Independent groups each add their own price to exposure, so the budget
      binds quickly. Under one_group they are alternatives, only the largest
      counts, and it almost never binds - which is why the old language never
      had to account for this.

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

        # Exposure as ingest.committed_exposure_breakdown computes it: one
        # entry per group, holding that group's largest price.
        group_max = {}

        for action in actions:
            if action["action"] != "TARGET_BUNDLE":
                continue

            if enforce_budget:
                key = bidder["bidder_id"] if one_group else action["group_index"]
                candidate = dict(group_max)
                candidate[key] = max(
                    candidate.get(key, 0), action["valuation_cents"]
                )
                if sum(candidate.values()) > bidder["budget_cents"]:
                    continue
                group_max = candidate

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


def run(items, bidders, top_k, max_bundle_size, max_groups, one_group=False,
        enforce_budget=True):
    bids = collect_bids(items, bidders, top_k, max_bundle_size, max_groups,
                        one_group=one_group, enforce_budget=enforce_budget)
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
    parser.add_argument("--top-k", type=int, nargs="+",
                        default=[config.DEFAULT_TOP_K],
                        help="one or more retrieval widths. Several sweeps the "
                             "grid, which is how the saturation shows up")
    parser.add_argument("--max-bundle-size", type=int, default=config.MAX_BUNDLE_SIZE)
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--no-budget", action="store_true",
                        help="skip the per-group exposure gate. Overstates the "
                             "result; kept so the difference can be shown")
    parser.add_argument("--csv", nargs="?", default=None,
                        const=str(config.OR_XOR_CSV),
                        help="write results here. Bare flag uses "
                             "config.OR_XOR_CSV")
    args = parser.parse_args()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)

    bidders = SYNTHETIC_BIDDERS

    print(f"OR-of-XOR welfare gain")
    print(f"auction {args.auction_id}, {len(items)} items, {len(bidders)} bidders, "
          f"top_k={args.top_k}, max_bundle_size={args.max_bundle_size}, "
          f"engine={active_engine()}, "
          f"budget={'enforced' if not args.no_budget else 'IGNORED'}")

    grid = []
    for top_k in args.top_k:
        budget = not args.no_budget
        baseline = run(items, bidders, top_k, args.max_bundle_size, 1,
                       enforce_budget=budget)["welfare_cents"]

        rows = []
        for g in args.groups:
            xor = run(items, bidders, top_k, args.max_bundle_size, g,
                      one_group=True, enforce_budget=budget)
            orx = run(items, bidders, top_k, args.max_bundle_size, g,
                      one_group=False, enforce_budget=budget)
            rows.append((g, xor, orx))

        grid.append((top_k, baseline, rows))

        print()
        print(f"top_k = {top_k}   (XOR-1 baseline £{baseline / 100:,.2f})")
        print(f"{'k':>3} | {'XOR-k bids':>10} {'welfare':>13} | "
              f"{'OR bids':>7} {'welfare':>13} | {'language gain':>13} | "
              f"{'multi':>5}")
        print("-" * 82)
        for g, xor, orx in rows:
            gain = (orx["welfare_cents"] / xor["welfare_cents"]
                    if xor["welfare_cents"] else 0.0)
            print(f"{g:>3} | {xor['bids_submitted']:>10} "
                  f"£{xor['welfare_cents'] / 100:>12,.2f} | "
                  f"{orx['bids_submitted']:>7} "
                  f"£{orx['welfare_cents'] / 100:>12,.2f} | "
                  f"{gain - 1:>12.1%} | {orx['multi_bundle_winners']:>5}")

    print()
    if args.no_budget:
        print("Budgets IGNORED: both sides submit identical bids, so the gain")
        print("column is the bidding language alone. But the allocations may")
        print("award a bidder more than it could ever pay - see --help.")
    else:
        print("Budgets enforced: the bid counts differ because an independent")
        print("group costs a bidder budget headroom while an alternative does")
        print("not. That difference is the point, not a confound to remove.")

    top_k, baseline, rows = grid[-1]
    g, xor, best = rows[-1]
    print()
    print(f"At top_k={top_k}, k={g}: {best['multi_bundle_winners']} of "
          f"{len(bidders)} bidders win more than one bundle, "
          f"up to {best['max_bundles_one_bidder']} each.")
    delta = best["welfare_cents"] - xor["welfare_cents"]
    if xor["welfare_cents"]:
        print(f"Language effect:       £{delta / 100:>9,.2f}  "
              f"({delta / xor['welfare_cents']:.1%} over XOR-{g})")
    if baseline:
        expr = xor["welfare_cents"] - baseline
        print(f"Expressiveness effect: £{expr / 100:>9,.2f}  "
              f"({expr / baseline:.1%} over XOR-1, already a known result)")

    print()
    print(f"OR-of-XOR allocation at top_k={top_k}, k={best['max_groups']}:")
    for bid in sorted(best["winning_bids"], key=lambda b: b["bidder_id"]):
        name = next(b["name"] for b in bidders if b["bidder_id"] == bid["bidder_id"])
        print(f"  {name}: £{bid['price_cents'] / 100:,.2f} for "
              f"{bid.get('item_names', [])}")

    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["auction_id", "n_items", "n_bidders", "top_k", "k",
                             "xor_k_bids", "or_of_xor_bids",
                             "xor_1_welfare_cents",
                             "xor_k_welfare_cents", "or_of_xor_welfare_cents",
                             "language_gain", "expressiveness_gain",
                             "bundles_won", "multi_bundle_winners",
                             "max_bundles_one_bidder", "budget_enforced"])
            for top_k_value, base, row_set in grid:
                for g, xor, orx in row_set:
                    lang = (orx["welfare_cents"] / xor["welfare_cents"]
                            if xor["welfare_cents"] else 0)
                    expr = xor["welfare_cents"] / base if base else 0
                    writer.writerow([
                        args.auction_id, len(items), len(bidders), top_k_value, g,
                        xor["bids_submitted"], orx["bids_submitted"], base,
                        xor["welfare_cents"], orx["welfare_cents"],
                        f"{lang:.6f}", f"{expr:.6f}",
                        orx["bundles_won"], orx["multi_bundle_winners"],
                        orx["max_bundles_one_bidder"],
                        not args.no_budget,
                    ])
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

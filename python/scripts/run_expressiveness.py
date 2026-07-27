"""
Bid expressiveness vs welfare.

How much welfare does the bidding language itself cost? This sweeps M, the
number of bundles each bidder may submit, from 1 up to the full menu. At the
full menu the answer is the oracle, so 100% by construction.

Agent reasoning is held perfect throughout: bidders submit their true top-M
bundles. That is what isolates the language. Any welfare missing at a given M
is caused by the format, not by anyone reasoning badly.

The interesting quantity is how fast the curve rises. M x bidders is the number
of bids the auctioneer has to collect, which is the communication cost of
running the auction, so this doubles as a welfare-per-communication frontier
and connects directly to the preference-elicitation literature.

    PYTHONPATH=python python python/scripts/run_expressiveness.py --auction-id 1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.db import get_conn
from auction.oracle import enumerate_valued_bundles, solve_assignment
from auction.retrieval import list_items


def money(cents):
    return f"£{cents / 100:.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--n-items", type=int, default=0, help="0 = whole catalogue")
    parser.add_argument("--max-bundle-size", type=int, default=3)
    parser.add_argument("--m-values", default="1,2,3,5,10,20,50,100")
    args = parser.parse_args()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)
    if args.n_items:
        items = items[:args.n_items]

    menus = [
        enumerate_valued_bundles(items, b, args.max_bundle_size)
        for b in SYNTHETIC_BIDDERS
    ]
    full_menu_sizes = [len(m) for m in menus]

    oracle = solve_assignment(menus, SYNTHETIC_BIDDERS)["total_value_cents"]

    print("Bid expressiveness vs welfare "
          f"(auction {args.auction_id}, N={len(items)} items, "
          f"max bundle size {args.max_bundle_size})")
    print(f"Full menu per bidder: {min(full_menu_sizes)}-{max(full_menu_sizes)} bundles")
    print(f"Unlimited-bid optimum (oracle): {money(oracle)}")
    print()
    print(f"{'bundles/bidder (M)':>18} | {'total bids':>10} | {'welfare':>10} | "
          f"{'% of optimum':>12}")
    print("-" * 60)

    m_values = [int(x) for x in args.m_values.split(",")]
    for m in m_values:
        truncated = [menu[:m] for menu in menus]
        total_bids = sum(len(t) for t in truncated)
        welfare = solve_assignment(truncated, SYNTHETIC_BIDDERS)["total_value_cents"]
        print(f"{m:>18} | {total_bids:>10} | {money(welfare):>10} | "
              f"{welfare / oracle if oracle else 0:>11.1%}")

    total_full = sum(full_menu_sizes)
    print(f"{'all (oracle)':>18} | {total_full:>10} | {money(oracle):>10} | {1.0:>11.1%}")


if __name__ == "__main__":
    main()

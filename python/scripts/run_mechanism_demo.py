"""
Run the retrieval-augmented iterative proxy auction mechanism.

Usage from repo root:

    set -a; source .env; set +a
    PYTHONPATH=python python python/scripts/run_mechanism_demo.py
"""

import argparse

from auction.db import get_conn
from auction.mechanism import money, run_retrieval_augmented_mechanism


def parse_top_k(raw: str) -> list[int]:
    values = []

    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))

    if not values:
        raise argparse.ArgumentTypeError("top-k schedule cannot be empty")

    return values


def print_baseline(result):
    print("Reference values")
    print("================")
    print(f"Auction ID:                    {result.auction_id}")
    print(f"Catalogue items:               {result.item_count}")
    print(f"Oracle allocation (optimum):   {money(result.oracle_allocation_value_cents)}")
    print(f"Full proxy value (sum):        {money(result.full_proxy_value_cents)}")
    print(f"Single-bid reference alloc.:   {money(result.full_allocation_value_cents)}")
    print(f"Winning reference bids:        {len(result.full_winning_bids)}")
    print()

    print("Oracle allocation (efficiency denominator)")
    print("-------------------------------------------")
    for entry in result.oracle_allocation:
        items_text = ", ".join(entry["item_names"])
        print(f"- {entry['bidder_name']}: {money(entry['value_cents'])} for [{items_text}]")
    print()


def print_round_table(result):
    print("Retrieval-augmented mechanism run")
    print("=================================")
    print()

    print(
        f"{'Round':>5} | "
        f"{'top-k':>5} | "
        f"{'context %':>9} | "
        f"{'accepted':>8} | "
        f"{'rejected':>8} | "
        f"{'reject %':>8} | "
        f"{'proxy eff.':>10} | "
        f"{'alloc eff.':>10} | "
        f"{'vs ref':>7} | "
        f"{'allocation':>12} | "
        f"{'engine':>7} | "
        f"{'active bids':>11}"
    )
    print("-" * 124)

    for row in result.rounds:
        print(
            f"{row['round_id']:>5} | "
            f"{row['top_k']:>5} | "
            f"{row['context_fraction']:>8.1%} | "
            f"{row['accepted_count']:>8} | "
            f"{row['rejected_count']:>8} | "
            f"{row['rejection_rate']:>7.1%} | "
            f"{row['round_proxy_value_efficiency']:>9.1%} | "
            f"{row['allocation_efficiency']:>9.1%} | "
            f"{row['allocation_vs_single_bid_reference']:>6.1%} | "
            f"{money(row['allocation_value_cents']):>12} | "
            f"{row['solver_engine']:>7} | "
            f"{row['cumulative_accepted_bids']:>11}"
        )

    print()


def print_winning_bids(result):
    final_round = result.rounds[-1]
    winners = final_round["winning_bids"]

    print("Final provisional allocation")
    print("============================")

    if not winners:
        print("No winning bids.")
        print()
        return

    for bid in winners:
        bidder_name = bid.get("bidder_name", f"bidder {bid['bidder_id']}")
        item_names = bid.get("item_names", [])
        item_text = ", ".join(item_names) if item_names else str(bid.get("item_ids", []))

        print(
            f"- {bidder_name}: {money(bid['price_cents'])} "
            f"for [{item_text}]"
        )

    print()


def print_rejections(result):
    rejected = result.rejected_bids

    print("Rejected bid diagnostics")
    print("========================")

    if not rejected:
        print("No rejected bids in this run.")
        print()
        return

    for rejection in rejected:
        print(
            f"- round {rejection.round_id}, {rejection.bidder_name}: "
            f"{', '.join(rejection.reason_codes)}"
        )
        print(f"  shown: {rejection.retrieved_item_names}")
        print(f"  action: {rejection.action}")

    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--top-k", type=parse_top_k, default=[3, 5, 8])
    parser.add_argument(
        "--mode",
        choices=["rag", "semantic", "full"],
        default="rag",
        help="rag = lexical top-k; semantic = embedding top-k; full = all items shown",
    )
    parser.add_argument(
        "--proxy",
        choices=["deterministic", "llm"],
        default="deterministic",
        help="deterministic = value-maximising scaffold; llm = Qwen via Ollama",
    )
    parser.add_argument(
        "--latest-only",
        action="store_true",
        help="replace each bidder's previous accepted bid instead of keeping bid history",
    )
    parser.add_argument(
        "--max-bundle-size",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--disable-reserve-check",
        action="store_true",
    )

    args = parser.parse_args()

    proxy_fn = None
    if args.proxy == "llm":
        from auction.llm_proxy import default_model, llm_proxy_bid
        proxy_fn = llm_proxy_bid
        print(f"Proxy: Qwen via Ollama (model={default_model()})")
        print()

    with get_conn() as conn:
        result = run_retrieval_augmented_mechanism(
            conn=conn,
            auction_id=args.auction_id,
            top_k_by_round=args.top_k,
            max_bundle_size=args.max_bundle_size,
            retrieval_mode=args.mode,
            keep_bid_history=not args.latest_only,
            enforce_reserve=not args.disable_reserve_check,
            proxy_fn=proxy_fn,
        )

    print_baseline(result)
    print_round_table(result)
    print_winning_bids(result)
    print_rejections(result)


if __name__ == "__main__":
    main()
"""
Differential test: Python reference solver vs the C++ solver.

Two independent implementations of the same NP-hard problem should return the
same optimum on every instance. This generates random winner-determination
instances and checks exactly that.

This test is what makes it safe to switch solver engines. Without it, a result
computed in C++ and a result computed in Python would be two different claims.
With it, they are the same claim computed two ways, so results from before and
after the switch remain comparable.

It also checks feasibility of the C++ answer directly, not just the total: the
winning bids must be item-disjoint, at most one per xor_group, and must sum to
the value reported. A solver returning the right number for the wrong reason
would be caught here.

Instances are generated both with and without xor_group keys, because the two
shapes exercise different things. Without a group, exclusivity has to fall back
to bidder_id, which is what keeps every pre-existing result valid. With groups,
one bidder can hold several and one group can span several bidders, which is
the OR-of-XOR case. Both have to agree across engines or the bidding language
is only as expressive as whichever engine happens to be running.

Stdlib only, and it talks to the C++ side over the wdp_cli line protocol, so it
works before the pybind11 module has been built.

Usage (from repo root):
    python3 python/scripts/diff_test_solver.py --cli build/wdp_cli
"""

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bitmask import build_mask, mask_to_hex
from auction.solver import exclusivity_key, solve_winner_determination


def random_instance(rng, n_bids, n_items, n_bidders=6, n_groups=0):
    """
    n_groups:
      0 -> no xor_group key at all. The legacy shape, where exclusivity has to
           fall back to bidder_id
      k -> give each bid one of k groups, drawn independently of its bidder. A
           small k makes groups collide across bidders; a k above n_bidders
           lets one bidder hold several groups. Both need covering
    """
    bids = []

    for i in range(n_bids):
        bundle_size = rng.randint(1, 4)
        bit_indexes = rng.sample(range(n_items), min(bundle_size, n_items))

        bid = {
            "bid_id": i + 1,
            "bidder_id": rng.randint(1, n_bidders),
            "price_cents": rng.randint(1_000, 250_000),
            "item_mask": build_mask(bit_indexes),
        }

        if n_groups:
            bid["xor_group"] = rng.randint(1, n_groups)

        bids.append(bid)

    return bids


def solve_cpp(cli_path, bids, enforce=True):
    lines = [f"{len(bids)} {1 if enforce else 0}"]
    for b in bids:
        lines.append(
            f"{b['bid_id']} {exclusivity_key(b)} {b['price_cents']} {mask_to_hex(b['item_mask'])}"
        )

    proc = subprocess.run(
        [str(cli_path)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )

    out = proc.stdout.splitlines()
    total = int(out[0])
    winning_ids = [int(x) for x in out[1].split()] if len(out) > 1 and out[1].strip() else []
    return total, winning_ids


def check_winning_set(bids, winning_ids, claimed_total, enforce):
    """Verify the C++ winner set is feasible and sums to the claimed total."""
    by_id = {b["bid_id"]: b for b in bids}
    used_mask = 0
    used_groups = set()
    total = 0

    for bid_id in winning_ids:
        b = by_id[bid_id]
        assert not (used_mask & b["item_mask"]), f"item overlap in winner set (bid {bid_id})"
        group = exclusivity_key(b)
        if enforce:
            assert group not in used_groups, f"xor_group {group} repeated (bid {bid_id})"
        used_mask |= b["item_mask"]
        used_groups.add(group)
        total += b["price_cents"]

    assert total == claimed_total, f"winner sum {total} != claimed total {claimed_total}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", default="build/wdp_cli", help="path to wdp_cli binary")
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cli_path = Path(args.cli)
    if not cli_path.exists():
        sys.exit(f"wdp_cli not found at {cli_path} - build it first (make cpp)")

    rng = random.Random(args.seed)
    failures = 0

    print(f"Running {args.cases} random differential cases...")

    for case in range(args.cases):
        n_bids = rng.randint(1, 16)
        n_items = rng.choice([6, 12, 24, 64, 200])
        enforce = rng.random() < 0.5
        # 0 twice over, so a third of cases keep the legacy no-group shape.
        n_groups = rng.choice([0, 0, 2, 3, 6, 12])

        bids = random_instance(rng, n_bids, n_items, n_groups=n_groups)

        py_result = solve_winner_determination(bids, enforce)
        cpp_total, cpp_winning = solve_cpp(cli_path, bids, enforce)

        check_winning_set(bids, cpp_winning, cpp_total, enforce)

        if py_result["total_value_cents"] != cpp_total:
            failures += 1
            print(
                f"MISMATCH case={case} n_bids={n_bids} n_items={n_items} "
                f"enforce={enforce} n_groups={n_groups}: "
                f"python={py_result['total_value_cents']} cpp={cpp_total}"
            )

    if failures:
        sys.exit(f"FAILED: {failures}/{args.cases} mismatches")

    print(f"OK: {args.cases}/{args.cases} cases agree on optimal value")
    print()
    print("Timing comparison (single instance per size, enforce=True)")
    print(f"{'n_bids':>7} | {'python (ms)':>12} | {'cpp (ms)':>10} | {'speedup':>8}")
    print("-" * 48)

    for n_bids in [12, 16, 20, 22]:
        bids = random_instance(rng, n_bids, n_items=40)

        t0 = time.perf_counter()
        py_result = solve_winner_determination(bids, True)
        py_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        cpp_total, _ = solve_cpp(cli_path, bids, True)
        cpp_ms = (time.perf_counter() - t0) * 1000  # includes process spawn

        assert py_result["total_value_cents"] == cpp_total
        speedup = py_ms / cpp_ms if cpp_ms > 0 else float("inf")
        print(f"{n_bids:>7} | {py_ms:>12.2f} | {cpp_ms:>10.2f} | {speedup:>7.1f}x")

    print()
    print("Note: cpp times include process startup; the pybind11 path avoids that.")


if __name__ == "__main__":
    main()

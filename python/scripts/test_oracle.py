"""
Tests for the oracle allocation solver.

The oracle is the denominator for every efficiency number in this project, so
if it is wrong then every result is wrong by the same factor and nothing would
look obviously broken. That makes it worth testing hard.

The main test is differential. Branch-and-bound is compared against exhaustive
enumeration of every feasible assignment on small instances, where brute force
is still possible. They must agree exactly.

The rest check properties that must hold whatever the instance:
  1. the reported allocation is feasible (disjoint items, one bundle per bidder)
  2. the parts sum to the reported total
  3. the optimum is at least as good as any single bidder's best bundle
  4. repeated runs give the same answer
  5. the denominator guard fires on allocations the oracle cannot bound
  6. the MILP denominator reproduces branch-and-bound when limited to one
     bundle per bidder, and dominates it when not

Stdlib only, no database.

Usage (from repo root):
    python3 python/scripts/test_oracle.py
"""

import random
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.oracle import (
    DenominatorMismatch,
    check_denominator_applies,
    enumerate_valued_bundles,
    solve_oracle_allocation,
)

# Mirrors seed_demo_data.py rows; item_id == bit_index for simplicity.
ITEM_POOL = [
    (0,  "SVR-001", "Dell PowerEdge R730",          "2U rack server, no drives",               45000),
    (1,  "SVR-002", "HP ProLiant DL380 Gen9",       "2U rack server, salvage condition",       42000),
    (4,  "NET-001", "Cisco 48-Port Gigabit Switch", "Datacenter pull, untested",               18000),
    (6,  "STR-001", "NetApp Disk Shelf",            "Expansion shelf, no disks included",      22000),
    (8,  "DRV-001", "10TB SAS Drive Lot",           "Lot of 4 enterprise SAS drives",          28000),
    (10, "MEM-001", "128GB DDR4 ECC RAM Kit",       "8x16GB ECC DIMMs",                        12000),
    (14, "PSU-001", "750W Redundant PSU Pair",      "Hot-swap PSUs",                            7000),
    (16, "NIC-001", "10GbE Dual-Port NIC",          "PCIe server NIC",                          6000),
    (18, "RCK-001", "42U Server Rack",              "Full-height rack, cosmetic wear",         35000),
    (22, "MBD-001", "Server Motherboard",           "Pulled from decommissioned node",         14000),
    (24, "FAN-001", "Hot-Swap Fan Module Set",      "Set of 6 server fan modules",              3500),
    (26, "UPS-001", "Rackmount UPS",                "Datacenter UPS, battery health unknown",  20000),
    (27, "PDU-001", "APC Rack PDU",                 "Metered rack PDU",                         8000),
]


def make_items(rows):
    return [
        {
            "item_id": bit_index,
            "bit_index": bit_index,
            "sku": sku,
            "name": name,
            "description": description,
            "reserve_cents": reserve,
        }
        for bit_index, sku, name, description, reserve in rows
    ]


def exhaustive_optimum(items, bidders, max_bundle_size):
    """Try every assignment of (bundle or nothing) per bidder."""
    menus = [
        enumerate_valued_bundles(items, bidder, max_bundle_size) + [None]
        for bidder in bidders
    ]

    best = 0
    for assignment in product(*menus):
        used = 0
        value = 0
        feasible = True

        for bundle in assignment:
            if bundle is None:
                continue
            if used & bundle["item_mask"]:
                feasible = False
                break
            used |= bundle["item_mask"]
            value += bundle["value_cents"]

        if feasible and value > best:
            best = value

    return best


def main():
    print("oracle allocation tests")
    rng = random.Random(7)

    # Differential vs exhaustive: small random instances
    for trial in range(12):
        rows = rng.sample(ITEM_POOL, rng.randint(5, 7))
        bidders = rng.sample(SYNTHETIC_BIDDERS, 3)
        items = make_items(rows)

        expected = exhaustive_optimum(items, bidders, max_bundle_size=2)
        result = solve_oracle_allocation(items, bidders, max_bundle_size=2)

        assert result["total_value_cents"] == expected, (
            f"trial {trial}: b&b {result['total_value_cents']} != exhaustive {expected}"
        )
    print("  ok: 12/12 trials match exhaustive optimum")

    # Feasibility of the reported allocation
    items = make_items(ITEM_POOL)
    result = solve_oracle_allocation(items, SYNTHETIC_BIDDERS, max_bundle_size=3)

    used_items = []
    seen_bidders = set()
    for entry in result["allocation"]:
        assert entry["bidder_id"] not in seen_bidders, "bidder allocated twice"
        seen_bidders.add(entry["bidder_id"])
        used_items.extend(entry["item_ids"])
    assert len(used_items) == len(set(used_items)), "item allocated twice"
    assert sum(e["value_cents"] for e in result["allocation"]) == result["total_value_cents"]
    print(f"  ok: full-pool allocation feasible (total {result['total_value_cents']})")

    # Oracle dominates any single bidder's best bundle (a feasible allocation)
    for bidder in SYNTHETIC_BIDDERS:
        menu = enumerate_valued_bundles(items, bidder, max_bundle_size=3)
        if menu:
            assert result["total_value_cents"] >= menu[0]["value_cents"], bidder["name"]
    print("  ok: oracle >= every single-bidder argmax")

    # Determinism
    again = solve_oracle_allocation(items, SYNTHETIC_BIDDERS, max_bundle_size=3)
    assert again["total_value_cents"] == result["total_value_cents"]
    print("  ok: deterministic")

    # The denominator guard. The oracle gives each bidder one bundle, so it is
    # only an upper bound for allocations that do the same. Since winner
    # determination is keyed on xor_group, that is no longer automatic.
    check_denominator_applies([])
    check_denominator_applies([{"bid_id": 1, "bidder_id": 1},
                               {"bid_id": 2, "bidder_id": 2}])
    try:
        check_denominator_applies([{"bid_id": 1, "bidder_id": 1},
                                   {"bid_id": 2, "bidder_id": 1}])
    except DenominatorMismatch:
        pass
    else:
        raise AssertionError("guard failed to fire on a multi-bundle allocation")
    print("  ok: denominator guard fires only when a bidder wins several bundles")

    # It must also accept the oracle's own allocation, which is the thing it
    # certifies. A guard that rejected that would be useless.
    check_denominator_applies([
        {"bid_id": i, "bidder_id": entry["bidder_id"]}
        for i, entry in enumerate(result["allocation"])
    ])
    print("  ok: the oracle's own allocation satisfies the guard")

    # The MILP denominator. Restricted to one bundle per bidder it is solving
    # exactly the problem branch-and-bound solves, so it must return the same
    # optimum. That equivalence is the whole licence for using it: every
    # published efficiency figure divides by the branch-and-bound answer, and a
    # MILP that disagreed would silently reprice the project.
    try:
        from auction.oracle import solve_oracle_allocation_milp
        import scipy  # noqa: F401
    except ImportError:
        print("  skip: scipy not installed, MILP denominator not checked")
    else:
        agreed = 0
        for trial in range(4):
            rng = random.Random(900 + trial)
            pool = rng.sample(ITEM_POOL, 7)
            small_items = make_items(pool)

            bb = solve_oracle_allocation(small_items, SYNTHETIC_BIDDERS,
                                         max_bundle_size=2)
            ml = solve_oracle_allocation_milp(small_items, SYNTHETIC_BIDDERS,
                                              max_bundle_size=2,
                                              max_bundles_per_bidder=1)
            assert bb["total_value_cents"] == ml["total_value_cents"], (
                trial, bb["total_value_cents"], ml["total_value_cents"])
            agreed += 1
        print(f"  ok: MILP with one bundle per bidder matches branch-and-bound "
              f"({agreed}/{agreed} instances)")

        # Unrestricted, it can only do better, since every single-bundle
        # allocation is still feasible for it.
        small_items = make_items(ITEM_POOL[:8])
        bb = solve_oracle_allocation(small_items, SYNTHETIC_BIDDERS, max_bundle_size=2)
        gen = solve_oracle_allocation_milp(small_items, SYNTHETIC_BIDDERS,
                                           max_bundle_size=2,
                                           max_bundles_per_bidder=None)
        assert gen["total_value_cents"] >= bb["total_value_cents"], (bb, gen)
        print(f"  ok: generalised denominator dominates the single-bundle one "
              f"({gen['total_value_cents']} >= {bb['total_value_cents']})")

        # The budget row must bind, or the generalisation is meaningless: a
        # bidder would be credited with several bundles each capped at its own
        # budget. Dropping the row can only raise the optimum.
        loose = solve_oracle_allocation_milp(small_items, SYNTHETIC_BIDDERS,
                                             max_bundle_size=2,
                                             max_bundles_per_bidder=None,
                                             enforce_budget=False)
        assert loose["total_value_cents"] >= gen["total_value_cents"], (gen, loose)
        for bidder in SYNTHETIC_BIDDERS:
            spent = sum(e["value_cents"] for e in gen["allocation"]
                        if e["bidder_id"] == bidder["bidder_id"])
            assert spent <= bidder["budget_cents"], (bidder["name"], spent)
        print("  ok: no bidder is credited beyond its budget")

    print("all oracle tests passed")


if __name__ == "__main__":
    main()

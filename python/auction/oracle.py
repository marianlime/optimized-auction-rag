"""
Oracle allocation.

This answers one question: what is the best that could possibly happen? It
enumerates every bundle up to max_bundle_size for every bidder, values each one
with the hidden valuation, and picks the best feasible assignment. Items must
be disjoint and each bidder may win at most one bundle.

This is not a mechanism. No real auctioneer could run it, because it needs
every bidder's true valuation. It exists to be the denominator. Allocation
efficiency is measured against it, which is what guarantees efficiency can
never come out above 100%.

The search is branch-and-bound over bidders rather than over bids, so the depth
is the number of bidders. That keeps menus of several thousand bundles per
bidder tractable. It does not scale indefinitely: past roughly ten bidders on a
28-item catalogue the search becomes the bottleneck.
"""

from itertools import combinations

from auction.bitmask import build_mask
from auction.valuation import value_bundle


def enumerate_valued_bundles(items, bidder, max_bundle_size=3, synergy_scale=1.0):
    """
    Every bundle up to max_bundle_size with positive value for this bidder,
    sorted by value descending. Zero-value bundles can never appear in an
    optimal allocation, so they are dropped.

    synergy_scale is passed through to value_bundle so the sensitivity sweep can
    vary complementarity strength (1.0 = the stipulated defaults, 0.0 = purely
    additive valuations).
    """
    bundles = []

    for size in range(1, max_bundle_size + 1):
        for combo in combinations(items, size):
            value = value_bundle(bidder, list(combo), synergy_scale=synergy_scale)

            if value > 0:
                bundles.append({
                    "value_cents": value,
                    "item_ids": [item["item_id"] for item in combo],
                    "item_names": [item["name"] for item in combo],
                    "item_mask": build_mask([item["bit_index"] for item in combo]),
                })

    bundles.sort(key=lambda b: b["value_cents"], reverse=True)
    return bundles


def solve_oracle_allocation(items, bidders, max_bundle_size=3, synergy_scale=1.0):
    """
    Optimal feasible assignment over the full bundle menus.

    Returns {
        "total_value_cents": int,
        "allocation": [{bidder_id, bidder_name, value_cents, item_ids, item_names}],
        "menu_sizes": {bidder_id: bundle_count},
    }
    """
    menus = [
        enumerate_valued_bundles(items, bidder, max_bundle_size, synergy_scale)
        for bidder in bidders
    ]
    return solve_assignment(menus, bidders)


def solve_assignment(menus, bidders):
    """
    Best feasible assignment given each bidder's menu of valued bundles
    (items disjoint, at most one bundle per bidder).

    Menus are the bidding language: pass full menus for the oracle, or
    truncated top-M menus to model bidders who may only submit M bundles.
    """
    n = len(bidders)

    # Bound: best achievable by each remaining bidder, ignoring conflicts.
    best_per_bidder = [
        menu[0]["value_cents"] if menu else 0
        for menu in menus
    ]
    suffix_best = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_best[i] = suffix_best[i + 1] + best_per_bidder[i]

    best = {"value": 0, "chosen": {}}

    def dfs(bidder_idx, used_mask, current_value, chosen):
        if current_value + suffix_best[bidder_idx] <= best["value"]:
            return

        if bidder_idx == n:
            best["value"] = current_value
            best["chosen"] = dict(chosen)
            return

        for bundle in menus[bidder_idx]:
            # Menus are sorted descending, so once this bundle's value can't
            # help even with perfect remaining bidders, none after it can.
            if (
                current_value + bundle["value_cents"] + suffix_best[bidder_idx + 1]
                <= best["value"]
            ):
                break

            if used_mask & bundle["item_mask"]:
                continue

            chosen[bidder_idx] = bundle
            dfs(
                bidder_idx + 1,
                used_mask | bundle["item_mask"],
                current_value + bundle["value_cents"],
                chosen,
            )
            del chosen[bidder_idx]

        # This bidder takes nothing.
        dfs(bidder_idx + 1, used_mask, current_value, chosen)

    dfs(0, 0, 0, {})

    allocation = []
    for bidder_idx, bundle in sorted(best["chosen"].items()):
        bidder = bidders[bidder_idx]
        allocation.append({
            "bidder_id": bidder["bidder_id"],
            "bidder_name": bidder["name"],
            "value_cents": bundle["value_cents"],
            "item_ids": bundle["item_ids"],
            "item_names": bundle["item_names"],
        })

    return {
        "total_value_cents": best["value"],
        "allocation": allocation,
        "menu_sizes": {
            bidders[i]["bidder_id"]: len(menus[i])
            for i in range(n)
        },
    }

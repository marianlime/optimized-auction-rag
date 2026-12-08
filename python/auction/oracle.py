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

Important: that guarantee holds only for allocations that also give each
bidder one bundle. Winner determination is keyed on xor_group, so a bidder
holding several groups can win several bundles and beat this denominator.
check_denominator_applies() enforces the match, and is called wherever an
efficiency figure is produced.

The search is branch-and-bound over bidders rather than over bids, so the depth
is the number of bidders. That keeps menus of several thousand bundles per
bidder tractable. It does not scale indefinitely: past roughly ten bidders on a
28-item catalogue the search becomes the bottleneck.
"""

from itertools import combinations

from auction.bitmask import build_mask
from auction.valuation import value_bundle


class DenominatorMismatch(RuntimeError):
    """
    Raised when an allocation is about to be measured against a denominator
    that is not an upper bound for it.
    """


def bundles_per_bidder(winning_bids) -> dict:
    """How many bundles each bidder won in a realised allocation."""
    counts = {}
    for bid in winning_bids:
        counts[bid["bidder_id"]] = counts.get(bid["bidder_id"], 0) + 1
    return counts


def check_denominator_applies(winning_bids):
    """
    Guard the one thing the efficiency figure rests on.

    The oracle gives each bidder at most one bundle, so it is only an upper
    bound for allocations that do the same. Since winner determination is now
    keyed on xor_group, a bidder holding several groups can win several
    bundles, and such an allocation can be worth more than this denominator.
    Dividing by it would report an efficiency above 100%.

    This is not a sanity check on the solver. It is a check that the bidding
    language in use and the bidding language the denominator assumes are the
    same language. Raising is deliberate: a number above 100% has appeared in
    this project before and is far more expensive to find in a written-up
    figure than in a stack trace.

    It cannot fire while every bid defaults to xor_group = bidder_id. It fires
    the moment a proxy starts emitting real groups, which is the point at which
    the denominator has to be generalised.
    """
    offenders = {
        bidder_id: n
        for bidder_id, n in bundles_per_bidder(winning_bids).items()
        if n > 1
    }

    if offenders:
        detail = ", ".join(
            f"bidder {bidder_id} won {n} bundles" for bidder_id, n in sorted(offenders.items())
        )
        raise DenominatorMismatch(
            f"allocation awards several bundles to one bidder ({detail}), but the "
            "oracle denominator allows one bundle per bidder, so it is no longer "
            "an upper bound. Generalise the oracle before measuring efficiency "
            "for multi-group bidding."
        )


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

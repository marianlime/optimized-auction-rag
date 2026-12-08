"""
Payment rules and settlement.

Allocative efficiency says who should get what. It says nothing about what they
pay, so it says nothing about revenue, bidder surplus or incentives. This
module adds that side:

  vcg_payments        -> each winner pays the harm it does to the others
  pay_as_bid_payments -> winners pay what they bid (first price benchmark)
  core_analysis       -> how far outside the core the VCG outcome sits

Why VCG matters here. Under VCG, bidding your true valuation is a dominant
strategy. That is what justifies the proxies bidding their full valuation
throughout this project. Under pay-as-bid it would not be justified, and worse,
a proxy bidding its true value would earn exactly zero surplus by construction,
which makes any surplus measurement meaningless.

Why the core analysis is here. VCG revenue in a combinatorial auction can fall
below what a coalition of bidders would have been willing to pay, which is the
standard objection to it and the reason spectrum auctions use core-selecting
rules instead (Day & Milgrom; Day & Raghavan). With a handful of bidders every
coalition can be enumerated, so this project measures the violation rather than
assuming it away.

All functions take bids in the solver's format and a solve function with the
signature solve(bids, enforce_one_bundle_per_bidder) -> {"total_value_cents",
"winning_bids"}. auction.wdp.solve is the default.
"""

from itertools import combinations


def _default_solver():
    from auction.wdp import solve
    return solve


def _welfare(bids, solve_fn, enforce):
    if not bids:
        return 0
    return solve_fn(bids, enforce_one_bundle_per_bidder=enforce)["total_value_cents"]


def vcg_payments(bids, solve_fn=None, enforce_one_bundle_per_bidder=True):
    """
    VCG payment for each winning bidder:

        p_i = W(N \\ {i}) - [ W(N) - v_i ]

    i.e. the welfare the others could have achieved had i not participated,
    minus the welfare they actually achieve alongside i. Costs one extra
    winner-determination solve per winning bidder.

    i is a bidder, not a bundle. v_i sums every bundle that bidder won, and
    W(N \\ {i}) removes all of their bids regardless of xor_group, because the
    strategic agent is the bidder. core_analysis takes the same view when it
    enumerates coalitions.

    Returns {
        "total_welfare_cents": int,
        "winners": [{bidder_id, bid_id, bid_ids, value_cents, payment_cents,
                     surplus_cents}],   # one entry per winning bidder
        "revenue_cents": int,
        "individually_rational": bool,   # every surplus >= 0
    }
    """
    solve_fn = solve_fn or _default_solver()
    enforce = enforce_one_bundle_per_bidder

    allocation = solve_fn(bids, enforce_one_bundle_per_bidder=enforce)
    welfare = allocation["total_value_cents"]

    # Group the realised allocation by bidder before pricing it.
    #
    # Important: a bidder holding several xor_groups can win several bundles,
    # and VCG charges the agent once for the harm it does in total. Pricing
    # each bundle separately would leave that bidder's *other* winning bundles
    # inside "welfare of others", understating the externality and charging
    # them once per bundle against an inflated base.
    #
    # With one bundle per bidder this is exactly the old calculation, so every
    # existing settlement is unchanged.
    won_by_bidder = {}
    for win in allocation["winning_bids"]:
        entry = won_by_bidder.setdefault(
            win["bidder_id"], {"value_cents": 0, "bid_ids": []}
        )
        entry["value_cents"] += win["price_cents"]
        entry["bid_ids"].append(win["bid_id"])

    winners = []
    for bidder_id, won in sorted(won_by_bidder.items()):
        value = won["value_cents"]

        without_i = [b for b in bids if b["bidder_id"] != bidder_id]
        welfare_without_i = _welfare(without_i, solve_fn, enforce)

        # What the other bidders actually receive in the realised allocation,
        # with every one of this bidder's bundles taken out.
        welfare_others = welfare - value
        payment = welfare_without_i - welfare_others

        # Numerical guard: the externality is non-negative for an exact solver,
        # and never exceeds the winner's own value.
        payment = max(0, min(payment, value))

        winners.append({
            "bidder_id": bidder_id,
            # bid_id stays scalar in the ordinary single-bundle case, because
            # that is what callers read. bid_ids is always the full list.
            "bid_id": won["bid_ids"][0] if len(won["bid_ids"]) == 1 else None,
            "bid_ids": list(won["bid_ids"]),
            "value_cents": value,
            "payment_cents": payment,
            "surplus_cents": value - payment,
        })

    revenue = sum(w["payment_cents"] for w in winners)

    return {
        "total_welfare_cents": welfare,
        "winners": winners,
        "revenue_cents": revenue,
        "individually_rational": all(w["surplus_cents"] >= 0 for w in winners),
    }


def pay_as_bid_payments(bids, solve_fn=None, enforce_one_bundle_per_bidder=True):
    """First-price benchmark: winners pay exactly what they bid."""
    solve_fn = solve_fn or _default_solver()
    allocation = solve_fn(bids, enforce_one_bundle_per_bidder=enforce_one_bundle_per_bidder)

    # Aggregated per bidder, to match vcg_payments. Revenue is a sum either
    # way, but a bidder must not appear twice when the two rules are compared
    # or when core_analysis reads surpluses off the winner list.
    won_by_bidder = {}
    for w in allocation["winning_bids"]:
        entry = won_by_bidder.setdefault(
            w["bidder_id"], {"value_cents": 0, "bid_ids": []}
        )
        entry["value_cents"] += w["price_cents"]
        entry["bid_ids"].append(w["bid_id"])

    winners = [{
        "bidder_id": bidder_id,
        "bid_id": won["bid_ids"][0] if len(won["bid_ids"]) == 1 else None,
        "bid_ids": list(won["bid_ids"]),
        "value_cents": won["value_cents"],
        "payment_cents": won["value_cents"],
        "surplus_cents": 0,
    } for bidder_id, won in sorted(won_by_bidder.items())]

    return {
        "total_welfare_cents": allocation["total_value_cents"],
        "winners": winners,
        "revenue_cents": sum(w["payment_cents"] for w in winners),
        "individually_rational": True,
    }


def core_analysis(bids, settlement, solve_fn=None, enforce_one_bundle_per_bidder=True):
    """
    Measure how far the outcome sits outside the core.

    Writing R for seller revenue and u_i for bidder i's surplus, the outcome is
    in the core iff no coalition C of bidders could profitably break away with
    the seller:

        for every C subset of N:   R + sum_{i in C} u_i  >=  W(C)

    where W(C) is the optimal welfare achievable using only the bids of C. A
    positive maximum violation means the seller could have extracted more from
    some coalition than the rule actually collected - the standard revenue
    objection to VCG.

    Enumerates all 2^n coalitions, so intended for small bidder counts.

    Returns {"core_deficit_cents", "in_core", "blocking_coalition", "n_coalitions"}.
    """
    solve_fn = solve_fn or _default_solver()
    enforce = enforce_one_bundle_per_bidder

    revenue = settlement["revenue_cents"]
    # Safe as a dict because both payment rules emit one entry per bidder. If
    # they emitted one per winning bundle, a multi-bundle winner's surplus
    # would be silently overwritten here rather than summed, and the coalition
    # test would understate what that bidder brings.
    surplus = {w["bidder_id"]: w["surplus_cents"] for w in settlement["winners"]}
    bidder_ids = sorted({b["bidder_id"] for b in bids})

    worst_violation = 0
    blocking = None
    n_coalitions = 0

    for size in range(1, len(bidder_ids) + 1):
        for coalition in combinations(bidder_ids, size):
            n_coalitions += 1
            coalition_bids = [b for b in bids if b["bidder_id"] in coalition]
            coalition_welfare = _welfare(coalition_bids, solve_fn, enforce)

            available = revenue + sum(surplus.get(i, 0) for i in coalition)
            violation = coalition_welfare - available

            if violation > worst_violation:
                worst_violation = violation
                blocking = list(coalition)

    return {
        "core_deficit_cents": worst_violation,
        "in_core": worst_violation <= 0,
        "blocking_coalition": blocking,
        "n_coalitions": n_coalitions,
    }


def settlement_summary(bids, solve_fn=None, enforce_one_bundle_per_bidder=True,
                       include_core=True):
    """VCG and pay-as-bid side by side, with core analysis of the VCG outcome."""
    solve_fn = solve_fn or _default_solver()
    vcg = vcg_payments(bids, solve_fn, enforce_one_bundle_per_bidder)
    first_price = pay_as_bid_payments(bids, solve_fn, enforce_one_bundle_per_bidder)

    welfare = vcg["total_welfare_cents"]
    summary = {
        "welfare_cents": welfare,
        "vcg_revenue_cents": vcg["revenue_cents"],
        "pay_as_bid_revenue_cents": first_price["revenue_cents"],
        "vcg_bidder_surplus_cents": sum(w["surplus_cents"] for w in vcg["winners"]),
        "vcg_revenue_share": vcg["revenue_cents"] / welfare if welfare else 0.0,
        "individually_rational": vcg["individually_rational"],
        "vcg": vcg,
        "pay_as_bid": first_price,
    }

    if include_core:
        summary["core"] = core_analysis(
            bids, vcg, solve_fn, enforce_one_bundle_per_bidder
        )

    return summary

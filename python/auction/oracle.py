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


def solve_oracle_allocation_milp(
    items, bidders, max_bundle_size=3, synergy_scale=1.0,
    max_bundles_per_bidder=None, enforce_budget=True, time_limit=None,
):
    """
    The generalised denominator: a bidder may win several disjoint bundles.

    solve_oracle_allocation recurses over bidders and gives each one bundle,
    which makes it an upper bound only for allocations that do the same. Since
    winner determination is keyed on xor_group, allocations no longer do: on
    auction 1 a multi-group allocation reaches 100.3% of it, which is what
    check_denominator_applies exists to catch.

    This drops the one-bundle assumption and states the problem directly, with
    one binary x_j per (bidder, bundle) pair:

        maximise    sum_j  value_j * x_j
        subject to
            every item    sum of x_j over bundles containing it  <= 1
            every bidder  sum of value_j * x_j over its bundles   <= budget
            every bidder  sum of x_j over its bundles             <= max_bundles

    Important: the budget row is what stops the generalisation being vacuous.
    value_bundle caps each bundle at the bidder's budget individually, so
    without that row a bidder could be credited with several bundles each at
    its cap and be charged far past what it could ever pay. That is the same
    double-counting the per-group exposure rule fixed on the bidding side.

    max_bundles_per_bidder:
      1    -> must reproduce solve_oracle_allocation exactly. test_oracle
              checks it, because a denominator that disagreed with the one
              behind every published figure would silently reprice the project
      None -> unlimited, bounded only by items and budget. The real
              generalised denominator

    Solved with scipy.optimize.milp, which carries HiGHS, so this needs no
    dependency the project did not already have. Imported inside the function
    to keep the rest of this module stdlib-only.

    Returns the same shape as solve_oracle_allocation, plus "status" and
    "bundles_per_bidder". Several entries may share a bidder_id.
    """
    menus = [
        enumerate_valued_bundles(items, bidder, max_bundle_size, synergy_scale)
        for bidder in bidders
    ]
    return solve_assignment_milp(
        menus, bidders,
        max_bundles_per_bidder=max_bundles_per_bidder,
        enforce_budget=enforce_budget,
        time_limit=time_limit,
    )


def solve_assignment_milp(menus, bidders, max_bundles_per_bidder=1,
                          enforce_budget=False, time_limit=None):
    """
    solve_assignment's problem, stated as a MILP rather than searched.

    Same input: a menu of valued bundles per bidder. The defaults reproduce
    solve_assignment exactly, one bundle per bidder and no budget row, so this
    is a drop-in second opinion on any assignment, and the one that still
    finishes where branch-and-bound does not. Past roughly eight bidders on a
    28-item catalogue the search stops returning; this does not.

    Pass max_bundles_per_bidder=None for the generalised denominator, and
    enforce_budget=True alongside it, or a bidder is credited with several
    bundles each separately capped at its own budget.

    time_limit caps the solve in seconds. When it bites, the result is a best
    solution rather than a proven optimum, and the difference matters:

      feasible         -> an incumbent exists at all
      optimal          -> that incumbent was proven best
      total_value_cents-> the incumbent's welfare
      dual_bound_cents -> the upper bound on welfare still outstanding
      gap              -> HiGHS's relative gap between the two

    Important: report the gap rather than quoting total_value_cents as the
    optimum when optimal is False. An efficiency figure divided by a
    non-optimal incumbent is not an efficiency figure, and a denominator that
    silently shrinks under a time limit makes every result look better.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    # Flatten to one column per (bidder, bundle).
    columns = []
    for bidder_idx, menu in enumerate(menus):
        for bundle in menu:
            columns.append((bidder_idx, bundle))

    if not columns:
        return {
            "total_value_cents": 0,
            "allocation": [],
            "menu_sizes": {b["bidder_id"]: 0 for b in bidders},
            "status": "empty",
            "bundles_per_bidder": {},
        }

    values = np.array([bundle["value_cents"] for _, bundle in columns], dtype=float)

    constraints = []

    # One row per item: it can be used at most once across the whole allocation.
    item_rows, item_cols = [], []
    row_of_item = {}
    for col_idx, (_, bundle) in enumerate(columns):
        for item_id in bundle["item_ids"]:
            row = row_of_item.setdefault(item_id, len(row_of_item))
            item_rows.append(row)
            item_cols.append(col_idx)

    item_matrix = coo_matrix(
        ([1.0] * len(item_rows), (item_rows, item_cols)),
        shape=(len(row_of_item), len(columns)),
    ).tocsr()
    constraints.append(LinearConstraint(item_matrix, -np.inf, 1))

    # Per-bidder rows. Built together so the matrices stay sparse.
    cols_by_bidder = {}
    for col_idx, (bidder_idx, _) in enumerate(columns):
        cols_by_bidder.setdefault(bidder_idx, []).append(col_idx)

    if enforce_budget:
        rows, cols, data, upper = [], [], [], []
        for row, (bidder_idx, col_idxs) in enumerate(sorted(cols_by_bidder.items())):
            for col_idx in col_idxs:
                rows.append(row)
                cols.append(col_idx)
                data.append(values[col_idx])
            upper.append(float(bidders[bidder_idx]["budget_cents"]))
        budget_matrix = coo_matrix(
            (data, (rows, cols)), shape=(len(upper), len(columns))
        ).tocsr()
        constraints.append(LinearConstraint(budget_matrix, -np.inf, upper))

    if max_bundles_per_bidder is not None:
        rows, cols = [], []
        for row, (_, col_idxs) in enumerate(sorted(cols_by_bidder.items())):
            for col_idx in col_idxs:
                rows.append(row)
                cols.append(col_idx)
        count_matrix = coo_matrix(
            ([1.0] * len(rows), (rows, cols)),
            shape=(len(cols_by_bidder), len(columns)),
        ).tocsr()
        constraints.append(
            LinearConstraint(count_matrix, -np.inf, float(max_bundles_per_bidder))
        )

    options = {}
    if time_limit is not None:
        options["time_limit"] = time_limit

    result = milp(
        c=-values,                       # milp minimises, so negate to maximise
        constraints=constraints,
        integrality=np.ones(len(columns)),
        bounds=Bounds(0, 1),
        options=options or None,
    )

    # The objective was negated to turn a maximisation into a minimisation, so
    # HiGHS's dual bound is a lower bound on -welfare, which is an UPPER bound
    # on welfare. Negate it back before anyone reads it as money.
    dual_bound_cents = None
    if getattr(result, "mip_dual_bound", None) is not None:
        dual_bound_cents = int(round(-result.mip_dual_bound))

    # status 0 is a proven optimum; 1 is the iteration or time limit.
    optimal = result.status == 0
    time_limit_hit = result.status == 1

    if result.x is None:
        # No incumbent at all. Report it rather than raising, so a sweep can
        # record the instance instead of dropping it, which is what the
        # experiment plan requires. Callers must check "feasible".
        return {
            "feasible": False,
            "optimal": False,
            "time_limit_hit": time_limit_hit,
            "total_value_cents": None,
            "dual_bound_cents": dual_bound_cents,
            "gap": None,
            "node_count": getattr(result, "mip_node_count", None),
            "allocation": [],
            "menu_sizes": {
                bidders[i]["bidder_id"]: len(menus[i]) for i in range(len(bidders))
            },
            "n_columns": len(columns),
            "status": result.message.strip(),
            "bundles_per_bidder": {},
        }

    chosen = [i for i, v in enumerate(result.x) if v > 0.5]
    total = int(round(sum(values[i] for i in chosen)))

    allocation = []
    counts = {}
    for col_idx in chosen:
        bidder_idx, bundle = columns[col_idx]
        bidder = bidders[bidder_idx]
        counts[bidder["bidder_id"]] = counts.get(bidder["bidder_id"], 0) + 1
        allocation.append({
            "bidder_id": bidder["bidder_id"],
            "bidder_name": bidder["name"],
            "value_cents": bundle["value_cents"],
            "item_ids": bundle["item_ids"],
            "item_names": bundle["item_names"],
        })

    allocation.sort(key=lambda entry: (entry["bidder_id"], -entry["value_cents"]))

    return {
        # True whenever an incumbent exists. optimal says whether it was proven
        # best; with a time limit the two come apart, and that is exactly the
        # case the experiment plan says to report rather than hide.
        "feasible": True,
        "optimal": optimal,
        "time_limit_hit": time_limit_hit,
        "total_value_cents": total,
        "dual_bound_cents": dual_bound_cents,
        "gap": getattr(result, "mip_gap", None),
        "node_count": getattr(result, "mip_node_count", None),
        "allocation": allocation,
        "menu_sizes": {
            bidders[i]["bidder_id"]: len(menus[i]) for i in range(len(bidders))
        },
        "n_columns": len(columns),
        "status": result.message.strip(),
        "bundles_per_bidder": counts,
    }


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

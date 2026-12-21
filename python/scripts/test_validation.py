"""
Tests for the bid validation gate.

The gate has to be right in both directions. Letting a bad bid through
contaminates an allocation, and rejecting a good one silently loses welfare
that the agent had actually earned. So these check both: that a clean bid
passes untouched, and that each failure mode is caught with the correct reason
code.

The last case is the one that matters most in practice. A bid can fail several
checks at once, and all of them must be reported, because the reason mix is
what gets analysed later rather than a single first-failure.

Pure logic, no database needed.

Usage (from repo root):
    python3 python/scripts/test_validation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction import validation as v
from auction.validation import validate_bid, violation_codes


CATALOGUE = [
    {"item_id": 1, "reserve_cents": 45000},
    {"item_id": 2, "reserve_cents": 18000},
    {"item_id": 3, "reserve_cents": 12000},
    {"item_id": 4, "reserve_cents": None},  # no reserve set
]

BIDDER = {"bidder_id": 7, "budget_cents": 100_000}

# Same buyer, now with hard constraints: item 2 is required, item 4 is refused.
CONSTRAINED = dict(BIDDER, must_have_item_ids=[2], excluded_item_ids=[4])


def check(name, result, expected_codes):
    codes = sorted(violation_codes(result))
    expected = sorted(expected_codes)
    assert codes == expected, f"{name}: expected {expected}, got {codes}"
    assert result["valid"] == (not expected), f"{name}: valid flag wrong"
    print(f"  ok: {name}")


def main():
    print("validation gate tests")

    check(
        "valid bid passes",
        validate_bid([2, 3], 35_000, BIDDER, CATALOGUE, shown_item_ids=[1, 2, 3]),
        [],
    )

    check(
        "empty bundle",
        validate_bid([], 10_000, BIDDER, CATALOGUE),
        [v.EMPTY_BUNDLE],
    )

    check(
        "duplicate item",
        validate_bid([2, 2, 3], 35_000, BIDDER, CATALOGUE),
        [v.DUPLICATE_ITEM],
    )

    check(
        "unknown item",
        validate_bid([2, 99], 35_000, BIDDER, CATALOGUE),
        [v.UNKNOWN_ITEM],
    )

    check(
        "hallucinated item (in catalogue, not shown)",
        validate_bid([2, 3], 35_000, BIDDER, CATALOGUE, shown_item_ids=[2]),
        [v.HALLUCINATED_ITEM],
    )

    check(
        "oracle mode: shown=None disables provenance check",
        validate_bid([2, 3], 35_000, BIDDER, CATALOGUE, shown_item_ids=None),
        [],
    )

    check(
        "bundle too large",
        validate_bid([1, 2, 3], 90_000, BIDDER, CATALOGUE, max_bundle_size=2),
        [v.BUNDLE_TOO_LARGE],
    )

    check(
        "non-positive price (reserve check also fires)",
        validate_bid([2], 0, BIDDER, CATALOGUE),
        [v.NON_POSITIVE_PRICE, v.BELOW_RESERVE],
    )

    check(
        "budget exceeded outright",
        validate_bid([1, 2], 120_000, BIDDER, CATALOGUE),
        [v.BUDGET_EXCEEDED],
    )

    check(
        "budget exceeded via committed exposure",
        validate_bid([2], 30_000, BIDDER, CATALOGUE, committed_cents=80_000),
        [v.BUDGET_EXCEEDED],
    )

    check(
        "below reserve",
        validate_bid([1, 2], 50_000, BIDDER, CATALOGUE),
        [v.BELOW_RESERVE],
    )

    check(
        "null reserve counts as zero",
        validate_bid([4], 1_000, BIDDER, CATALOGUE),
        [],
    )

    check(
        "reserve check can be disabled",
        validate_bid([1, 2], 50_000, BIDDER, CATALOGUE, enforce_reserve=False),
        [],
    )

    check(
        "multiple violations collected together",
        validate_bid(
            [1, 1, 99], 200_000, BIDDER, CATALOGUE,
            shown_item_ids=[2], max_bundle_size=1,
        ),
        [
            v.DUPLICATE_ITEM,
            v.UNKNOWN_ITEM,
            v.HALLUCINATED_ITEM,
            v.BUNDLE_TOO_LARGE,
            v.BUDGET_EXCEEDED,
        ],
    )

    check(
        "duplicates don't double-charge the reserve",
        validate_bid([3, 3], 12_000, BIDDER, CATALOGUE),
        [v.DUPLICATE_ITEM],
    )

    # --- the buyer's hard constraints ---------------------------------
    #
    # A bidder carrying neither key must behave exactly as before. Every case
    # above uses BIDDER, so that is already covered; this pins it explicitly
    # so the regression is named rather than implied.
    check(
        "no constraint keys leaves the verdict unchanged",
        validate_bid([2, 3], 35_000, BIDDER, CATALOGUE, shown_item_ids=[1, 2, 3]),
        [],
    )

    check(
        "bundle satisfying both constraints passes",
        validate_bid([2, 3], 35_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 2, 3, 4]),
        [],
    )

    check(
        "required item omitted",
        validate_bid([1, 3], 60_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 2, 3, 4]),
        [v.MISSING_REQUIRED_ITEM],
    )

    check(
        "excluded item present",
        validate_bid([2, 4], 20_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 2, 3, 4]),
        [v.EXCLUDED_ITEM],
    )

    check(
        "both constraints broken at once",
        validate_bid([3, 4], 15_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 2, 3, 4]),
        [v.MISSING_REQUIRED_ITEM, v.EXCLUDED_ITEM],
    )

    # The case the evaluator exists to resolve. Item 2 is required but was not
    # retrieved, so no bid satisfies both the constraint and provenance:
    # omitting it breaks the constraint, including it is a hallucination. Both
    # branches are checked, because the pair is the signal to widen retrieval
    # rather than an inconsistency to tidy away.
    check(
        "required item outside the window, omitted",
        validate_bid([1, 3], 60_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 3]),
        [v.MISSING_REQUIRED_ITEM],
    )
    check(
        "required item outside the window, included",
        validate_bid([1, 2], 65_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 3]),
        [v.HALLUCINATED_ITEM],
    )

    # Constraints must not mask the economic checks, or an evaluator could
    # satisfy every stated preference and still produce an unaffordable bid.
    check(
        "constraints and budget fail together",
        validate_bid([3, 4], 500_000, CONSTRAINED, CATALOGUE,
                     shown_item_ids=[1, 2, 3, 4]),
        [v.MISSING_REQUIRED_ITEM, v.EXCLUDED_ITEM, v.BUDGET_EXCEEDED],
    )

    print("all validation tests passed")


if __name__ == "__main__":
    main()

"""
Bid validation gate.

Every proxy action passes through validate_bid before it can enter the bid
book. Nothing an agent produces is trusted on the way in.

Rejections are recorded with reason codes, not thrown away. This matters for
the experiment: a rejection is a measurement, not an error. If an LLM proxy
bids on an item it was never shown, that is a focus failure, and it is caught
here before it can contaminate the welfare numbers.

This module is pure logic with no database access. The DB-integrated path is
ingest.submit_bid, which calls into here.
"""

# Reason codes, stored in auction_bids.reject_reasons.
#
# Four kinds of failure:
#   structural  - the bid is malformed (empty, duplicated, oversized)
#   provenance  - the bid references items the agent should not know about
#   economic    - the bid is well-formed but not affordable or not acceptable
#   preference  - the bid breaks a hard constraint the buyer stated
#
# The last group is the newest and is different in kind from the others. The
# first three are rules the auction imposes on everyone. A preference
# violation means the bid is a perfectly legal bid that this particular buyer
# did not ask for, which is precisely what an evaluator agent is there to
# notice and feed back.
EMPTY_BUNDLE = "EMPTY_BUNDLE"
DUPLICATE_ITEM = "DUPLICATE_ITEM"
UNKNOWN_ITEM = "UNKNOWN_ITEM"            # not in the auction's active catalogue
HALLUCINATED_ITEM = "HALLUCINATED_ITEM"  # real item, but not shown to this bidder this round
BUNDLE_TOO_LARGE = "BUNDLE_TOO_LARGE"
NON_POSITIVE_PRICE = "NON_POSITIVE_PRICE"
BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
BELOW_RESERVE = "BELOW_RESERVE"
MISSING_REQUIRED_ITEM = "MISSING_REQUIRED_ITEM"  # buyer requires it, bundle omits it
EXCLUDED_ITEM = "EXCLUDED_ITEM"                  # buyer forbids it, bundle contains it


def validate_bid(
    item_ids,
    price_cents,
    bidder,
    catalogue_items,
    shown_item_ids=None,
    committed_cents=0,
    max_bundle_size=None,
    enforce_reserve=True,
):
    """
    Validate one candidate bid.

    item_ids:         items the bid targets
    price_cents:      offered price for the whole bundle
    bidder:           dict with at least bidder_id and budget_cents. It may
                      also carry the buyer's hard constraints, both optional
                      and both lists of item_id:
                        must_have_item_ids  - every one must be in the bundle
                        excluded_item_ids   - none of them may be
    catalogue_items:  active items of the auction (need item_id, reserve_cents)
    shown_item_ids:   the retrieval window this bidder saw this round.
                      None  -> skip the provenance check, for the full-catalogue
                               reference case where the proxy sees everything
                      list  -> anything outside it is a hallucination
    committed_cents:  what the bidder has already committed on accepted bids
    max_bundle_size:  auction rule. None means unlimited
    enforce_reserve:  require price >= the bundle's combined reserve

    Returns {"valid": bool, "violations": [{"code", "detail"}]}.

    Every violation is collected, not just the first. A bid that is both
    hallucinated and over budget should report both, because the reason mix is
    what gets analysed later.

    Important: a required item that falls outside shown_item_ids puts the
    proxy in an impossible position. Including it is a hallucination, omitting
    it breaks the constraint, and there is no bid that satisfies both. That is
    not a defect in the gate. It is the signal an evaluator uses to ask
    retrieval for a wider window, so the two codes are reported as they are
    rather than one being suppressed in favour of the other.
    """
    violations = []

    def violation(code, detail):
        violations.append({"code": code, "detail": detail})

    if not item_ids:
        violation(EMPTY_BUNDLE, "bid targets no items")

    seen = set()
    duplicates = set()
    for item_id in item_ids:
        if item_id in seen:
            duplicates.add(item_id)
        seen.add(item_id)

    if duplicates:
        violation(DUPLICATE_ITEM, f"items repeated in bundle: {sorted(duplicates)}")

    catalogue = {item["item_id"]: item for item in catalogue_items}

    unknown = sorted(set(item_ids) - set(catalogue))
    if unknown:
        violation(UNKNOWN_ITEM, f"items not in active catalogue: {unknown}")

    if shown_item_ids is not None:
        hallucinated = sorted((set(item_ids) & set(catalogue)) - set(shown_item_ids))
        if hallucinated:
            violation(
                HALLUCINATED_ITEM,
                f"items not shown to bidder this round: {hallucinated}",
            )

    # The buyer's own hard constraints, as opposed to rules the auction
    # imposes on everyone. These live here rather than inside the evaluator
    # agent so that the agent and the plain gate cannot come to disagree about
    # what counts as a violation. The evaluator reads this verdict; it does
    # not form its own.
    #
    # Both keys are optional, so a bidder carrying neither behaves exactly as
    # it did before they existed.
    required = set(bidder.get("must_have_item_ids") or ())
    if required:
        missing = sorted(required - set(item_ids))
        if missing:
            violation(
                MISSING_REQUIRED_ITEM,
                f"bundle omits required items: {missing}",
            )

    excluded = set(bidder.get("excluded_item_ids") or ())
    if excluded:
        forbidden = sorted(excluded & set(item_ids))
        if forbidden:
            violation(
                EXCLUDED_ITEM,
                f"bundle contains excluded items: {forbidden}",
            )

    bundle_size = len(set(item_ids))
    if max_bundle_size is not None and bundle_size > max_bundle_size:
        violation(
            BUNDLE_TOO_LARGE,
            f"bundle has {bundle_size} items, limit is {max_bundle_size}",
        )

    if price_cents <= 0:
        violation(NON_POSITIVE_PRICE, f"price_cents={price_cents}")

    budget = bidder["budget_cents"]
    if committed_cents + price_cents > budget:
        violation(
            BUDGET_EXCEEDED,
            f"price {price_cents} + committed {committed_cents} "
            f"exceeds budget {budget}",
        )

    if enforce_reserve:
        known_items = [catalogue[i] for i in set(item_ids) if i in catalogue]
        reserve_total = sum(item["reserve_cents"] or 0 for item in known_items)

        if known_items and price_cents < reserve_total:
            violation(
                BELOW_RESERVE,
                f"price {price_cents} below bundle reserve {reserve_total}",
            )

    return {"valid": not violations, "violations": violations}


def violation_codes(result) -> list[str]:
    return [v["code"] for v in result["violations"]]

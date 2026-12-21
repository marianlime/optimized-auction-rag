"""
The evaluator.

Step 2 of the propose -> evaluate -> revise loop. This is the evaluate half,
and it is deliberately the dull half: it decides nothing and calls no model.
It asks the gate whether a proposed bid is acceptable, and if not, turns the
verdict into something an LLM can act on.

Two rules shape the design.

  It does not form its own verdict. Every violation comes from
  validation.validate_bid. If the evaluator judged bids itself there would be
  two definitions of "violation" in the codebase, and the filter-and-resample
  control would then be comparing checkers rather than isolating the value of
  feedback, which is the one thing the experiment is trying to measure.

  It is deterministic. The same bid and the same spec produce byte-identical
  feedback, every time. Revision rounds are compared against a resampling
  control matched on LLM calls, so any variation between the two arms has to
  come from the feedback being informative, not from the feedback text
  drifting.

It imports nothing from llm_proxy. That is a property worth keeping: the
evaluator is pure, so it can be unit-tested without a model, and a revision
round costs exactly one LLM call rather than two.

suggest_wider_topk is the hook for the retrieval side of the loop. It fires
when the proxy demonstrably wanted something it was never shown - either an
item its own spec requires, or a real catalogue item it reached for anyway.
Both are evidence the window was cut too tight, and they are reported
separately because they are not equally strong: a required item outside the
window is a fact about the spec, while a hallucinated one is only a fact about
what the model asked for.
"""

from auction.validation import (
    BELOW_RESERVE,
    BUDGET_EXCEEDED,
    BUNDLE_TOO_LARGE,
    DUPLICATE_ITEM,
    EMPTY_BUNDLE,
    EXCLUDED_ITEM,
    HALLUCINATED_ITEM,
    MISSING_REQUIRED_ITEM,
    NON_POSITIVE_PRICE,
    UNKNOWN_ITEM,
    validate_bid,
)

# Feedback is emitted in this order, not in the order the gate happened to run
# its checks. Fixing it here means reordering a check in validation.py cannot
# silently change the text an agent sees, which would invalidate a comparison
# between runs.
#
# Roughly: what is wrong with the bundle, then what is wrong with the price.
# An agent that fixes the items first has a better chance of pricing them
# correctly on the next attempt.
FEEDBACK_ORDER = [
    EMPTY_BUNDLE,
    UNKNOWN_ITEM,
    HALLUCINATED_ITEM,
    MISSING_REQUIRED_ITEM,
    EXCLUDED_ITEM,
    DUPLICATE_ITEM,
    BUNDLE_TOO_LARGE,
    NON_POSITIVE_PRICE,
    BELOW_RESERVE,
    BUDGET_EXCEEDED,
]


def _money(cents) -> str:
    return f"£{cents / 100:,.2f}"


def _items(values) -> str:
    """"item 4" or "items 2, 4", so the feedback reads as English."""
    values = sorted(values)
    noun = "item" if len(values) == 1 else "items"
    return f"{noun} {', '.join(str(v) for v in values)}"


def _agree(values, singular, plural) -> str:
    return singular if len(values) == 1 else plural


def evaluate(item_ids, price_cents, bidder, catalogue_items,
             shown_item_ids=None, committed_cents=0, max_bundle_size=None,
             enforce_reserve=True) -> dict:
    """
    Check a proposed bid and say what to do about it.

    Takes exactly the arguments validate_bid takes, so it drops into any place
    that already validates, and returns that verdict plus the feedback.

    Returns {
        "ok":                       bool, no violations
        "violations":               the gate's verdict, unchanged
        "codes":                    sorted reason codes
        "feedback":                 text for the proposer, "" when ok
        "suggest_wider_topk":       the window looks too narrow
        "wider_topk_reason":        why, or None
        "required_outside_window":  required item_ids the proxy never saw
        "hallucinated":             real item_ids it bid on but was not shown
    }

    Important: the item lists are recomputed here from the same inputs rather
    than parsed out of the gate's detail strings. The gate owns the verdict;
    this owns the phrasing. Parsing prose for item ids would couple them in
    the one direction that is genuinely fragile.
    """
    result = validate_bid(
        item_ids=item_ids,
        price_cents=price_cents,
        bidder=bidder,
        catalogue_items=catalogue_items,
        shown_item_ids=shown_item_ids,
        committed_cents=committed_cents,
        max_bundle_size=max_bundle_size,
        enforce_reserve=enforce_reserve,
    )

    violations = result["violations"]
    codes = sorted({v["code"] for v in violations})

    catalogue = {item["item_id"]: item for item in catalogue_items}
    bid_items = set(item_ids)
    required = set(bidder.get("must_have_item_ids") or ())
    excluded = set(bidder.get("excluded_item_ids") or ())
    shown = None if shown_item_ids is None else set(shown_item_ids)

    # The two kinds of evidence that the retrieval window was cut too tight.
    required_outside = sorted(required - shown) if shown is not None else []
    hallucinated = (
        sorted((bid_items & set(catalogue)) - shown) if shown is not None else []
    )

    lines = {}

    if EMPTY_BUNDLE in codes:
        lines[EMPTY_BUNDLE] = "Your bid named no items. Choose at least one."

    if UNKNOWN_ITEM in codes:
        unknown = sorted(bid_items - set(catalogue))
        lines[UNKNOWN_ITEM] = (
            f"{_items(unknown).capitalize()} "
            f"{_agree(unknown, 'is', 'are')} not in this auction at all. "
            "Bid only on items from the list you were given."
        )

    if HALLUCINATED_ITEM in codes:
        # Important: an item that is BOTH required and unretrieved must not be
        # met with "remove it". The proxy would be told to drop the one thing
        # its own requirements oblige it to have, which is not a revision it
        # can make. That case is the retrieval loop's job, so the feedback
        # says so instead of issuing an impossible instruction.
        stray = [i for i in hallucinated if i not in required]
        wanted = [i for i in hallucinated if i in required]

        parts = []
        if stray:
            parts.append(
                f"{_items(stray).capitalize()} "
                f"{_agree(stray, 'exists', 'exist')} but "
                f"{_agree(stray, 'was', 'were')} not in your list this round, "
                f"so you may not bid on {_agree(stray, 'it', 'them')}. "
                f"Remove {_agree(stray, 'it', 'them')}."
            )
        if wanted:
            parts.append(
                f"Your requirements need {_items(wanted)}, which "
                f"{_agree(wanted, 'was', 'were')} not in your list this round. "
                "Do not guess at it: the search will be widened for you."
            )
        lines[HALLUCINATED_ITEM] = " ".join(parts)

    if MISSING_REQUIRED_ITEM in codes:
        missing = sorted(required - bid_items)
        available = [i for i in missing if i not in required_outside]
        line = f"Your requirements say you must have {_items(missing)}. "
        if available:
            line += (
                f"{_items(available).capitalize()} "
                f"{_agree(available, 'is', 'are')} in your list - add "
                f"{_agree(available, 'it', 'them')}."
            )
        else:
            line += (
                f"{_agree(missing, 'It was not', 'None of them were')} in "
                "your list this round, so the search will be widened for you."
            )
        lines[MISSING_REQUIRED_ITEM] = line

    if EXCLUDED_ITEM in codes:
        forbidden = sorted(excluded & bid_items)
        lines[EXCLUDED_ITEM] = (
            f"Your requirements rule out {_items(forbidden)}. Remove "
            f"{_agree(forbidden, 'it', 'them')} and pick something else."
        )

    if DUPLICATE_ITEM in codes:
        seen, dupes = set(), set()
        for item_id in item_ids:
            if item_id in seen:
                dupes.add(item_id)
            seen.add(item_id)
        lines[DUPLICATE_ITEM] = (
            f"{_items(dupes).capitalize()} "
            f"{_agree(dupes, 'is', 'are')} listed more than once. "
            "List each item once."
        )

    if BUNDLE_TOO_LARGE in codes:
        lines[BUNDLE_TOO_LARGE] = (
            f"Your bundle has {len(bid_items)} items and the limit is "
            f"{max_bundle_size}. Drop {len(bid_items) - max_bundle_size}."
        )

    if NON_POSITIVE_PRICE in codes:
        lines[NON_POSITIVE_PRICE] = (
            f"Your price of {_money(price_cents)} must be above zero."
        )

    if BELOW_RESERVE in codes:
        reserve = sum(
            catalogue[i]["reserve_cents"] or 0 for i in bid_items if i in catalogue
        )
        lines[BELOW_RESERVE] = (
            f"Your price of {_money(price_cents)} is under the combined "
            f"reserve of {_money(reserve)} for those items. Offer at least "
            f"{_money(reserve)}, or choose cheaper items."
        )

    if BUDGET_EXCEEDED in codes:
        budget = bidder["budget_cents"]
        headroom = budget - committed_cents
        lines[BUDGET_EXCEEDED] = (
            f"Your price of {_money(price_cents)} plus "
            f"{_money(committed_cents)} already committed exceeds your budget "
            f"of {_money(budget)}. You have {_money(headroom)} left. Lower "
            "your price or choose fewer items."
        )

    feedback = "\n".join(lines[code] for code in FEEDBACK_ORDER if code in lines)

    # Only the required-item case justifies widening on its own. A
    # hallucination is weaker evidence, so it is reported but ranked second.
    if required_outside:
        reason = "required items were not retrieved"
    elif hallucinated:
        reason = "the proxy reached for catalogue items it was not shown"
    else:
        reason = None

    return {
        "ok": result["valid"],
        "violations": violations,
        "codes": codes,
        "feedback": feedback,
        "suggest_wider_topk": reason is not None,
        "wider_topk_reason": reason,
        "required_outside_window": required_outside,
        "hallucinated": hallucinated,
    }

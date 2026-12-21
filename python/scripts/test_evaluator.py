"""
Tests for the evaluator.

The evaluator is the half of the loop that must not surprise anyone, so these
check properties rather than prose. Three matter most:

  1. It never disagrees with the gate. Its verdict IS the gate's verdict, so
     any divergence means there are two definitions of a violation in the
     codebase and the filter-and-resample control is measuring the wrong
     thing.
  2. It is deterministic. Repeated calls on one bid give byte-identical
     feedback, so a difference between revision rounds and resampling cannot
     be an artefact of wording drift.
  3. It is pure. Importing it must not pull in the LLM client, both so it can
     be tested without a model and so a revision round costs one call.

Pure logic, no database, no model.

Usage (from repo root):
    python3 python/scripts/test_evaluator.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction import validation as v
from auction.evaluator import evaluate
from auction.validation import validate_bid


CATALOGUE = [
    {"item_id": 1, "reserve_cents": 45000},
    {"item_id": 2, "reserve_cents": 18000},
    {"item_id": 3, "reserve_cents": 12000},
    {"item_id": 4, "reserve_cents": None},
]

BIDDER = {"bidder_id": 7, "budget_cents": 100_000}
CONSTRAINED = dict(BIDDER, must_have_item_ids=[2], excluded_item_ids=[4])
SHOWN = [1, 2, 3, 4]


def main():
    print("evaluator tests")

    # 1. A clean bid produces no feedback at all.
    r = evaluate([2, 3], 35_000, CONSTRAINED, CATALOGUE, shown_item_ids=SHOWN)
    assert r["ok"] is True, r
    assert r["codes"] == [], r
    assert r["feedback"] == "", repr(r["feedback"])
    assert r["suggest_wider_topk"] is False, r
    print("  ok: a valid bid yields no feedback and no suggestion")

    # 2. The verdict is the gate's verdict, on a spread of broken bids.
    cases = [
        ([], 10_000, BIDDER, None),
        ([2, 2, 3], 35_000, BIDDER, SHOWN),
        ([99], 10_000, BIDDER, SHOWN),
        ([1, 2], 65_000, CONSTRAINED, [1, 3]),
        ([3, 4], 15_000, CONSTRAINED, SHOWN),
        ([1, 2, 3], 500_000, CONSTRAINED, SHOWN),
        ([1], 100, BIDDER, SHOWN),
        ([1, 2, 3], -5, BIDDER, SHOWN),
    ]
    for item_ids, price, bidder, shown in cases:
        gate = validate_bid(item_ids, price, bidder, CATALOGUE,
                            shown_item_ids=shown)
        ev = evaluate(item_ids, price, bidder, CATALOGUE, shown_item_ids=shown)
        assert ev["violations"] == gate["violations"], (item_ids, price)
        assert ev["ok"] == gate["valid"], (item_ids, price)
    print(f"  ok: verdict matches the gate exactly on {len(cases)} instances")

    # 3. Determinism, including across a reordered bundle. The same bid
    #    described differently must not produce different text.
    a = evaluate([3, 4], 15_000, CONSTRAINED, CATALOGUE, shown_item_ids=SHOWN)
    b = evaluate([3, 4], 15_000, CONSTRAINED, CATALOGUE, shown_item_ids=SHOWN)
    c = evaluate([4, 3], 15_000, CONSTRAINED, CATALOGUE,
                 shown_item_ids=[4, 3, 2, 1])
    assert a["feedback"] == b["feedback"], "repeat call differed"
    assert a["feedback"] == c["feedback"], "item order changed the feedback"
    print("  ok: feedback is byte-identical across repeats and item order")

    # 4. Several violations at once produce several lines, in a fixed order
    #    that does not depend on the gate's internal check order.
    r = evaluate([3, 4], 500_000, CONSTRAINED, CATALOGUE, shown_item_ids=SHOWN)
    assert set(r["codes"]) == {
        v.MISSING_REQUIRED_ITEM, v.EXCLUDED_ITEM, v.BUDGET_EXCEEDED}, r["codes"]
    lines = r["feedback"].split("\n")
    assert len(lines) == 3, lines
    assert "must have item 2" in lines[0], lines[0]
    assert "rule out item 4" in lines[1], lines[1]
    assert "budget" in lines[2], lines[2]
    print("  ok: three violations give three lines, bundle before price")

    # 5. The retrieval hook. A required item outside the window is the strong
    #    signal; a hallucination is the weaker one.
    r = evaluate([1, 3], 60_000, CONSTRAINED, CATALOGUE, shown_item_ids=[1, 3])
    assert r["suggest_wider_topk"] is True, r
    assert r["wider_topk_reason"] == "required items were not retrieved", r
    assert r["required_outside_window"] == [2], r
    assert "was not in your list" in r["feedback"], r["feedback"]
    assert "will be widened" in r["feedback"], r["feedback"]
    print("  ok: required item outside the window asks for a wider top-k")

    # The feedback must never instruct the proxy to drop an item its own
    # requirements oblige it to hold. Telling it to "remove" a required item
    # is an instruction it cannot act on, and the whole revision round is
    # wasted on an impossible correction.
    r = evaluate([1, 2], 65_000, CONSTRAINED, CATALOGUE, shown_item_ids=[1, 3])
    assert v.HALLUCINATED_ITEM in r["codes"], r
    assert "Remove" not in r["feedback"], r["feedback"]
    assert "will be widened" in r["feedback"], r["feedback"]
    print("  ok: never tells the proxy to remove an item it must have")

    # Item 2 here is required AND unretrieved AND bid on, so the stronger
    # reason must win over the weaker one.
    r = evaluate([1, 2], 65_000, CONSTRAINED, CATALOGUE, shown_item_ids=[1, 3])
    assert r["required_outside_window"] == [2], r
    assert r["hallucinated"] == [2], r
    assert r["wider_topk_reason"] == "required items were not retrieved", r
    print("  ok: a required unretrieved item outranks the hallucination reason")

    # Hallucination on its own, with no constraints in play at all.
    r = evaluate([1, 4], 60_000, BIDDER, CATALOGUE, shown_item_ids=[1, 3])
    assert r["suggest_wider_topk"] is True, r
    assert r["required_outside_window"] == [], r
    assert r["hallucinated"] == [4], r
    assert "not shown" in r["wider_topk_reason"], r
    print("  ok: reaching for an unshown catalogue item also asks, more weakly")

    # A merely unaffordable bid is not a retrieval problem.
    r = evaluate([1, 2], 500_000, CONSTRAINED, CATALOGUE, shown_item_ids=SHOWN)
    assert r["suggest_wider_topk"] is False, r
    assert r["wider_topk_reason"] is None, r
    print("  ok: a budget failure does not ask for a wider top-k")

    # 6. The full-catalogue reference case has no window, so nothing to widen.
    r = evaluate([1, 3], 60_000, CONSTRAINED, CATALOGUE, shown_item_ids=None)
    assert r["suggest_wider_topk"] is False, r
    assert r["required_outside_window"] == [], r
    assert v.MISSING_REQUIRED_ITEM in r["codes"], r
    print("  ok: shown=None still checks constraints but never widens")

    # 7. Feedback states the numbers an agent needs to act, not just that it
    #    failed. A revision round is wasted if the agent cannot tell by how
    #    much it missed.
    r = evaluate([1], 1_000, BIDDER, CATALOGUE, shown_item_ids=SHOWN)
    assert v.BELOW_RESERVE in r["codes"], r
    assert "£450.00" in r["feedback"], r["feedback"]
    assert "£10.00" in r["feedback"], r["feedback"]

    r = evaluate([1, 2], 95_000, BIDDER, CATALOGUE, shown_item_ids=SHOWN,
                 committed_cents=30_000)
    assert v.BUDGET_EXCEEDED in r["codes"], r
    assert "£700.00" in r["feedback"], r["feedback"]   # headroom left
    print("  ok: feedback carries the figures needed to fix the bid")

    # 8. Purity, checked two ways. The behavioural check is that importing
    #    the evaluator did not drag the client in. The structural check reads
    #    the import statements rather than the file text, because the module
    #    docstring legitimately mentions llm_proxy to say it does not use it,
    #    and a grep cannot tell prose from code.
    assert "auction.llm_proxy" not in sys.modules, (
        "importing the evaluator pulled in llm_proxy")

    import ast
    import auction.evaluator as module

    tree = ast.parse(Path(module.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")

    banned = [m for m in imported
              if "llm" in m.lower() or "ollama" in m.lower()
              or "openai" in m.lower()]
    assert not banned, f"evaluator imports a model client: {banned}"
    print(f"  ok: evaluator imports no model client (imports: {sorted(imported)})")

    print("all evaluator tests passed")


if __name__ == "__main__":
    main()

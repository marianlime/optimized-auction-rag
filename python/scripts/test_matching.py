"""
Tests for relevance matching, and for the boundary it enforces.

This is the most important test file in the project, because the thing it
checks is not a calculation but a separation:

  hidden   -> item_text, score_item_for_bidder. Read `spec` and `interests`.
              These define what is true.
  visible  -> item_display_text, relevance_lexical. Read `name`,
              `description` and `profile`. This is all a retriever gets.

If anything on the visible side reads from the hidden side, the retrieval
comparison stops meaning anything, because the retriever is reading the answer
key rather than working the answer out. That is not hypothetical: the lexical
retriever was scoring items against the hidden `interests` list at one point,
so it was never actually being tested.

The boundary is checked structurally rather than by inspection. Mutate the
hidden fields and a retriever's output must not move; mutate the visible fields
and it must.

    PYTHONPATH=python python python/scripts/test_matching.py
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.config import LEXICAL_MIN_TERM_LENGTH
from auction.matching import (
    aliases_for_interest,
    item_display_text,
    item_text,
    profile_terms,
    relevance_lexical,
    score_item_for_bidder,
)

ITEM_WITH_SPEC = {
    "sku": "SVR-0100",
    "name": "Dell R740 Compute Node",
    "description": "Dual-socket datacenter compute unit, datacenter pull",
    "spec": "rack server poweredge xeon compute node",
    "reserve_cents": 45000,
}

ITEM_NO_SPEC = {
    "sku": "SVR-001",
    "name": "Dell PowerEdge R730",
    "description": "2U rack server, no drives",
    "spec": None,
    "reserve_cents": 45000,
}


def main():
    print("matching tests")

    # --- which text each side reads --------------------------------------
    assert "poweredge" in item_text(ITEM_WITH_SPEC)
    assert "poweredge" not in item_display_text(ITEM_WITH_SPEC)
    print("  ok: item_text reads spec, item_display_text does not")

    # No spec -> fall back to the listing, which is how the 28-item auction
    # (written before the spec column existed) still works.
    assert "rack server" in item_text(ITEM_NO_SPEC)
    print("  ok: item_text falls back to the listing when there is no spec")

    display = item_display_text(ITEM_WITH_SPEC)
    assert "svr-0100" not in display and "svr" not in display
    print("  ok: the display text never leaks the stock code")

    # --- the boundary ----------------------------------------------------
    # 1. hidden fields move the ground truth
    bidder = SYNTHETIC_BIDDERS[0]
    other = copy.deepcopy(bidder)
    other["interests"] = ["ups", "pdu"]
    assert score_item_for_bidder(ITEM_WITH_SPEC, bidder) != \
        score_item_for_bidder(ITEM_WITH_SPEC, other), \
        "ground truth ignores interests - valuation is wired wrong"
    print("  ok: ground-truth relevance responds to `interests`")

    # 2. hidden fields must NOT move a retriever
    assert relevance_lexical(ITEM_WITH_SPEC, bidder) == \
        relevance_lexical(ITEM_WITH_SPEC, other), \
        "lexical retriever reads `interests` - the answer key has leaked"
    print("  ok: lexical retrieval is blind to `interests`")

    # 3. visible fields MUST move a retriever.
    #    This needs an item whose listing actually shares wording with the
    #    profile, otherwise both scores are zero and the check proves nothing.
    shared = relevance_lexical(ITEM_NO_SPEC, bidder)
    assert shared > 0, (
        "test setup is wrong: this item shares no vocabulary with the profile, "
        "so there is no signal to detect"
    )
    reworded = copy.deepcopy(bidder)
    reworded["profile"] = "I buy nothing but office furniture and desk chairs."
    assert relevance_lexical(ITEM_NO_SPEC, reworded) < shared, \
        "lexical retrieval ignores the profile it is supposed to be using"
    print(f"  ok: lexical retrieval responds to `profile` ({shared} -> 0)")

    # 4. and the hidden side must ignore the profile entirely
    assert score_item_for_bidder(ITEM_NO_SPEC, reworded) == \
        score_item_for_bidder(ITEM_NO_SPEC, bidder), \
        "ground truth reads the profile - truth is contaminated by visible text"
    print("  ok: ground truth is blind to `profile`")

    # --- alias matching --------------------------------------------------
    # A listing says "PowerEdge" where a buyer says "server". Without aliases
    # the two never meet.
    assert "poweredge" in aliases_for_interest("server")
    assert aliases_for_interest("servers") == aliases_for_interest("server")
    assert aliases_for_interest("nonsense-category") == ["nonsense-category"]
    print("  ok: aliases cover plurals and fall back to the bare term")

    # Relevance is graded, not yes/no, because value_bundle scales with it.
    refurbisher = SYNTHETIC_BIDDERS[0]
    many = score_item_for_bidder(ITEM_WITH_SPEC, refurbisher)
    none = score_item_for_bidder(
        {"name": "Cable Management Arm", "description": "rack cable arm",
         "spec": None, "sku": "ACC-002", "reserve_cents": 2500},
        refurbisher,
    )
    assert many > none >= 0, (many, none)
    print(f"  ok: relevance is graded ({many} vs {none}), not binary")

    # --- profile term extraction -----------------------------------------
    terms = profile_terms(SYNTHETIC_BIDDERS[0])
    assert all(len(t) >= LEXICAL_MIN_TERM_LENGTH for t in terms)
    assert "that" not in terms and "with" not in terms      # stopwords dropped
    assert terms == sorted(set(terms))                      # sorted, deduped
    assert len(terms) > 5, terms
    print(f"  ok: {len(terms)} query terms, stopwords dropped, deduped and sorted")

    # Every bidder must yield a usable query, or its retrieval is untestable.
    for b in SYNTHETIC_BIDDERS:
        assert len(profile_terms(b)) >= 5, b["name"]
    print(f"  ok: all {len(SYNTHETIC_BIDDERS)} bidders yield a usable query")

    print("all matching tests passed")


if __name__ == "__main__":
    main()

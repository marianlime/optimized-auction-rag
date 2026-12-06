"""
Tests for the retrieval metrics.

These are the numbers the retrieval comparison is reported in, so if one of
them is wrong the comparison is wrong in a way that still looks plausible.
Each is checked against a value worked out by hand on a ranking small enough
to verify by eye.

The ordering convention matters and is easy to get backwards: position 1 is
the most relevant, so a metric that rewards putting relevant items early must
decrease when the ranking is reversed. That is checked explicitly.

    PYTHONPATH=python python python/scripts/test_retrieval_eval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.retrieval_eval import _dcg, ndcg_at_k, rank_items_keyword, score_ranking

# A five-item catalogue. Items 1 and 2 are the ones that matter.
ITEMS = [
    {"item_id": i, "bit_index": i, "name": f"item {i}", "description": "",
     "spec": None, "sku": f"X-{i}", "reserve_cents": 1000}
    for i in range(1, 6)
]
BY_ID = {it["item_id"]: it for it in ITEMS}


def ranking(order):
    return [BY_ID[i] for i in order]


class FakeBidder(dict):
    """A bidder whose relevance is fixed by a lookup, so nDCG is hand-checkable."""

    def __init__(self, grades):
        super().__init__(name="Fake", profile="fake profile text here",
                         interests=[], budget_cents=100000)
        self.grades = grades


def main():
    print("retrieval metric tests")

    relevant = {1, 2}        # topically relevant
    needed = {1, 2}          # and both required for the optimal bundle
    bidder = FakeBidder({})

    # --- recall and precision --------------------------------------------
    # Perfect ranking: both relevant items first.
    s = score_ranking(ranking([1, 2, 3, 4, 5]), relevant, needed, bidder, k=2)
    assert s["recall"] == 1.0, s          # found 2 of 2 relevant
    assert s["precision"] == 1.0, s       # 2 of 2 retrieved are relevant
    assert s["bundle_recoverable"] == 1.0, s
    print("  ok: a perfect top-2 scores recall 1.0 and precision 1.0")

    # Widening k keeps recall but dilutes precision: still 2 relevant, now of 4.
    s = score_ranking(ranking([1, 2, 3, 4, 5]), relevant, needed, bidder, k=4)
    assert s["recall"] == 1.0 and s["precision"] == 0.5, s
    print("  ok: widening k holds recall and halves precision, as it must")

    # Worst ranking: relevant items last.
    s = score_ranking(ranking([3, 4, 5, 1, 2]), relevant, needed, bidder, k=2)
    assert s["recall"] == 0.0 and s["precision"] == 0.0, s
    assert s["bundle_recoverable"] == 0.0, s
    print("  ok: relevant items pushed past k score zero")

    # --- bundle-recoverable is all-or-nothing ----------------------------
    # One of the two needed items inside the window is not enough: the bundle
    # still cannot be formed.
    s = score_ranking(ranking([1, 3, 4, 5, 2]), relevant, needed, bidder, k=2)
    assert s["recall"] == 0.5, s
    assert s["bundle_recoverable"] == 0.0, s
    print("  ok: bundle-recoverable needs the whole bundle, not half of it")

    # --- MRR ---------------------------------------------------------------
    # Reciprocal rank of the FIRST relevant item, over the whole ranking.
    for order, expected in (([1, 2, 3, 4, 5], 1.0),
                            ([3, 1, 2, 4, 5], 0.5),
                            ([3, 4, 1, 2, 5], 1 / 3)):
        s = score_ranking(ranking(order), relevant, needed, bidder, k=2)
        assert abs(s["mrr"] - expected) < 1e-9, (order, s["mrr"], expected)
    print("  ok: MRR is 1/rank of the first relevant item")

    # --- DCG and nDCG ------------------------------------------------------
    # DCG discounts by log2(position + 1): 3/1 + 2/1.585 = 4.262
    got = _dcg([3, 2])
    assert abs(got - (3 / 1.0 + 2 / 1.5849625007)) < 1e-6, got
    print("  ok: DCG applies the log2(i+1) discount")

    # A ranking already in descending relevance is ideal, so nDCG is 1.0.
    graded = FakeBidder({})
    import auction.retrieval_eval as re_mod
    original = re_mod.score_item_for_bidder
    re_mod.score_item_for_bidder = lambda item, b: {1: 3, 2: 2}.get(item["item_id"], 0)
    try:
        assert abs(ndcg_at_k(ranking([1, 2, 3, 4, 5]), graded, 5) - 1.0) < 1e-9
        reversed_score = ndcg_at_k(ranking([5, 4, 3, 2, 1]), graded, 5)
        assert reversed_score < 1.0, reversed_score
        print(f"  ok: nDCG is 1.0 for the ideal order, {reversed_score:.3f} reversed")
    finally:
        re_mod.score_item_for_bidder = original

    # --- the lexical ranker ------------------------------------------------
    ranked = rank_items_keyword(ITEMS, FakeBidder({}))
    assert len(ranked) == len(ITEMS), "a ranker must rank everything"
    assert {i["item_id"] for i in ranked} == {i["item_id"] for i in ITEMS}
    # Deterministic: no lexical signal must still give a stable order, not a
    # different one on each call, or results would not reproduce.
    assert [i["item_id"] for i in ranked] == \
        [i["item_id"] for i in rank_items_keyword(ITEMS, FakeBidder({}))]
    print("  ok: the ranker returns every item, in a stable order")

    print("all retrieval metric tests passed")


if __name__ == "__main__":
    main()

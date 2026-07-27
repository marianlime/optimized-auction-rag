"""
Retrieval-quality benchmark.

Retrieval is measured on its own here, separately from whether an agent then
bids well. If retrieval never surfaces the right items, no amount of reasoning
downstream can recover, so the two need to be told apart.

Two different notions of "right" are used, because they answer different
questions:

  relevant_items -> every item the bidder genuinely values (topical).
                    Drives recall, precision and MRR: did retrieval surface the
                    right kind of thing?
  needed_items   -> only the items in the bidder's best full-catalogue bundle.
                    Drives bundle-recoverable@k: was the optimal bundle even
                    reachable inside the window? This is deliberately strict.

A retriever is just a ranking function:

    rank_fn(items, bidder) -> all items, most relevant first

It must rank everything, not just return a top-k, so that nDCG's ideal ordering
and the top-k slices are both well defined.

Important:
the ground truth used to score retrieval comes from the hidden valuation. It
lives on the analysis side only and is never shown to a retriever or an agent.
"""

import math

from auction.matching import relevance_lexical, score_item_for_bidder
from auction.proxy import full_catalogue_proxy_bid


def needed_items(items, bidder, max_bundle_size=3):
    """
    Strict target: item ids in the bidder's best full-catalogue bundle.
    Drives bundle-recoverable@k (sufficiency for optimal bidding). This is a
    reserve-weighted VALUE target, so it is deliberately hard to hit.
    """
    action = full_catalogue_proxy_bid(bidder, items, max_bundle_size)
    if action["action"] != "TARGET_BUNDLE":
        return set()
    return set(action["item_ids"])


def relevant_items(items, bidder):
    """
    Topical target: item ids the bidder genuinely values (hidden truth
    relevance > 0). Drives recall/precision/MRR - "does retrieval surface the
    right KIND of items", which is what semantic retrieval is meant to do.
    """
    return {item["item_id"] for item in items if score_item_for_bidder(item, bidder) > 0}


def _stable_jitter(item_id: int) -> int:
    """Deterministic pseudo-random order, uncorrelated with catalogue position."""
    return (item_id * 2654435761) % (2 ** 32)


def rank_items_keyword(items, bidder):
    """
    Lexical baseline: profile terms vs the item listing, both visible text.
    Ties (notably the all-zero case, when no profile term occurs in a listing)
    break pseudo-randomly rather than by catalogue position: with no lexical
    signal the honest fallback is random order, and reserve/value must never
    leak into a retriever.
    """
    return sorted(
        items,
        key=lambda item: (-relevance_lexical(item, bidder), _stable_jitter(item["item_id"])),
    )


def _dcg(gains):
    return sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))


def ndcg_at_k(ranking, bidder, k):
    gains = [score_item_for_bidder(item, bidder) for item in ranking]
    dcg = _dcg(gains[:k])
    idcg = _dcg(sorted(gains, reverse=True)[:k])
    return dcg / idcg if idcg > 0 else 0.0


def score_ranking(ranking, relevant, needed, bidder, k):
    top_ids = set(item["item_id"] for item in ranking[:k])
    hit = relevant & top_ids

    # recall/precision/MRR measure TOPICAL relevance recovery.
    recall = len(hit) / len(relevant) if relevant else 0.0
    precision = len(hit) / k if k else 0.0

    reciprocal_rank = 0.0
    for i, item in enumerate(ranking):
        if item["item_id"] in relevant:
            reciprocal_rank = 1.0 / (i + 1)
            break

    # bundle-recoverable is the strict downstream sufficiency check.
    bundle_recoverable = 1.0 if needed and needed <= top_ids else 0.0

    return {
        "recall": recall,
        "precision": precision,
        "bundle_recoverable": bundle_recoverable,
        "mrr": reciprocal_rank,
        "ndcg": ndcg_at_k(ranking, bidder, k),
    }


def evaluate_retriever(rank_fn, items, bidders, k_values, max_bundle_size=3):
    """
    Returns {
      "by_k": {k: {metric: mean_over_bidders}},
      "n_evaluated": int,        # bidders with a non-empty needed set
      "per_bidder": [...],
    }
    Bidders whose best bundle is empty are skipped (no relevance judgment).
    """
    metric_names = ["recall", "precision", "bundle_recoverable", "mrr", "ndcg"]
    totals = {k: {m: 0.0 for m in metric_names} for k in k_values}
    per_bidder = []
    n_evaluated = 0

    for bidder in bidders:
        relevant = relevant_items(items, bidder)
        if not relevant:
            continue

        needed = needed_items(items, bidder, max_bundle_size)
        n_evaluated += 1
        ranking = rank_fn(items, bidder)

        bidder_row = {"bidder": bidder["name"], "relevant": len(relevant),
                      "needed": sorted(needed), "by_k": {}}
        for k in k_values:
            scores = score_ranking(ranking, relevant, needed, bidder, k)
            bidder_row["by_k"][k] = scores
            for m in metric_names:
                totals[k][m] += scores[m]

        per_bidder.append(bidder_row)

    by_k = {
        k: {m: (totals[k][m] / n_evaluated if n_evaluated else 0.0) for m in metric_names}
        for k in k_values
    }

    return {"by_k": by_k, "n_evaluated": n_evaluated, "per_bidder": per_bidder}

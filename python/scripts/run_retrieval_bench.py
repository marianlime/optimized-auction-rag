"""
Retrieval-quality benchmark runner.

Compares the retrievers head to head on the same catalogue, with the same
ground truth, so any difference is down to the retrieval method itself:

  lexical  -> term overlap between the buyer's profile and the item listing
  semantic -> cosine similarity between BGE embeddings of the same two texts

Both read only visible text. Neither is allowed near the hidden interests list.
That rule is what makes the comparison mean anything.

Read bundle-recoverable@k first. Recall says whether the right kind of item was
surfaced; bundle-recoverable says whether the optimal bundle was reachable at
all inside a window of that size. An agent cannot bid on what it never saw, so
that column is the ceiling on everything downstream.

Usage from repo root:
    set -a; source .env; set +a
    PYTHONPATH=python python python/scripts/run_retrieval_bench.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.db import get_conn
from auction.retrieval import list_items
from auction.retrieval_eval import evaluate_retriever, rank_items_keyword

K_VALUES = [2, 3, 5, 8, 12, 20]


def build_retrievers(items, include_semantic=True):
    retrievers = [("keyword", rank_items_keyword)]
    if include_semantic:
        # Imported lazily so the keyword-only path never loads torch.
        from auction.embeddings import make_inmemory_semantic_ranker
        retrievers.append(("semantic (BGE)", make_inmemory_semantic_ranker(items)))
    return retrievers


def print_retriever_table(name, result):
    print(f"Retriever: {name}   (bidders evaluated: {result['n_evaluated']})")
    print(
        f"{'k':>3} | {'recall':>7} | {'precision':>9} | "
        f"{'MRR':>6} | {'nDCG':>6} | {'bundle-recov.':>13}"
    )
    print("-" * 62)
    for k, m in result["by_k"].items():
        print(
            f"{k:>3} | {m['recall']:>6.1%} | {m['precision']:>8.1%} | "
            f"{m['mrr']:>6.3f} | {m['ndcg']:>6.3f} | {m['bundle_recoverable']:>12.1%}"
        )
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--no-semantic", action="store_true",
                        help="keyword only; skips loading the embedding model")
    args = parser.parse_args()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)

    print(f"Loaded {len(items)} items from auction_id={args.auction_id}")
    print()
    print("Retrieval-quality benchmark")
    print("===========================")
    print("Ground truth = items in each bidder's best full-catalogue bundle.")
    print("bundle-recoverable@k = optimal bundle fully present in the top-k window.")
    print()

    retrievers = build_retrievers(items, include_semantic=not args.no_semantic)
    for name, rank_fn in retrievers:
        result = evaluate_retriever(rank_fn, items, SYNTHETIC_BIDDERS, K_VALUES)
        print_retriever_table(name, result)


if __name__ == "__main__":
    main()

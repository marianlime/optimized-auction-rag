"""
Smoke test for the Qwen bidding proxy.

Two halves, because they fail for different reasons.

1. Offline. Parsing is checked against clean JSON, JSON wrapped in chatter,
   an empty selection and outright garbage. No model call, so this half always
   runs and always gives the same answer. Models return messy output, and a
   parser that only handles the clean case will quietly turn a real bid into an
   abstention.

2. Live. One retrieval-sized call and one full-catalogue call, timed, printing
   what was actually selected and whether anything came from outside the window
   it was shown. Timing is worth watching here: the full-catalogue prompt is
   roughly ten times the size, and that cost is the subject of the frontier
   result.

Usage from repo root (Ollama must be serving):
    set -a; source .env; set +a
    PYTHONPATH=python python python/scripts/test_llm_proxy.py --auction-id 2
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.db import get_conn
from auction.llm_proxy import default_model, llm_proxy_bid, parse_action
from auction.retrieval import list_items
from auction.retrieval_eval import rank_items_keyword


def offline_parse_tests():
    print("offline parse tests")
    bidder = SYNTHETIC_BIDDERS[0]
    candidates = [
        {"item_id": 5, "name": "Compute Node", "description": "server", "reserve_cents": 40000},
        {"item_id": 9, "name": "Module Bank", "description": "ram", "reserve_cents": 12000},
    ]

    good = {"message": {"content": '{"action":"TARGET_BUNDLE","item_ids":[5,9],"reasoning":"fit"}'}}
    a = parse_action(good, bidder, candidates)
    assert a["action"] == "TARGET_BUNDLE" and a["item_ids"] == [5, 9], a

    messy = {"message": {"content": 'Sure!\n{"action":"TARGET_BUNDLE","item_ids":[5,5,9]}\nDone'}}
    a = parse_action(messy, bidder, candidates)
    assert a["item_ids"] == [5, 9], a  # deduped, JSON extracted from prose

    empty = {"message": {"content": '{"action":"CHECK","item_ids":[]}'}}
    assert parse_action(empty, bidder, candidates)["action"] == "CHECK"

    broken = {"message": {"content": "no json here"}}
    assert parse_action(broken, bidder, candidates)["action"] == "CHECK"
    print("  ok: parse handles clean / prose-wrapped / empty / broken output")


def live_call(label, bidder, candidates):
    shown = {item["item_id"] for item in candidates}
    t0 = time.perf_counter()
    action = llm_proxy_bid(bidder, candidates, max_bundle_size=3)
    dt = time.perf_counter() - t0

    picks = action.get("llm_item_ids", [])
    hallucinated = [i for i in picks if i not in shown]
    print(f"\n{label}  ({len(candidates)} items shown, {dt:.1f}s)")
    print(f"  bidder: {bidder['name']}")
    print(f"  action: {action['action']}  picks: {picks}")
    print(f"  names:  {action.get('item_names', [])}")
    print(f"  hallucinated (outside shown): {hallucinated or 'none'}")
    reason = action.get("llm_reasoning", "")
    if reason:
        print(f"  reasoning: {reason[:160]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=2)
    args = parser.parse_args()

    offline_parse_tests()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)

    print(f"\nlive smoke test against model '{default_model()}' "
          f"(auction {args.auction_id}, {len(items)} items)")

    bidder = SYNTHETIC_BIDDERS[0]  # Server Refurbisher
    rag_candidates = rank_items_keyword(items, bidder)[:15]

    live_call("RAG-size call", bidder, rag_candidates)
    live_call("Full-catalogue call", bidder, items)


if __name__ == "__main__":
    main()

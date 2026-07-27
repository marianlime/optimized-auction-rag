"""
End-to-end smoke test: does the whole pipeline still work?

Run this after any change. Each component is checked on its own, so one failure
does not hide the others, and every check prints PASS or FAIL with a short
reason attached.

The checks are deliberately specific rather than "did it crash". A pipeline can
run to completion and still be wrong: at one point every structural check here
passed while semantic retrieval was returning a UPS and a GPU to a buyer who
wanted servers. That is why the retrieval checks print what was actually
returned, and why the ground-truth checks assert exact oracle values.

    PYTHONPATH=python python python/scripts/smoke_test.py
    PYTHONPATH=python python python/scripts/smoke_test.py --no-llm   # skip Ollama

Exit code is 0 only if every check passes.
"""

import argparse
import random
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS = []


def check(name):
    """Decorator: run a check, capture failures, record the outcome."""
    def wrap(fn):
        try:
            detail = fn()
            RESULTS.append((True, name, detail or ""))
            print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
        except Exception as exc:  # noqa: BLE001 - smoke test reports everything
            RESULTS.append((False, name, str(exc)))
            print(f"  FAIL  {name}\n        {type(exc).__name__}: {exc}")
            if "--trace" in sys.argv:
                traceback.print_exc()
        return fn
    return wrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="skip checks needing Ollama")
    parser.add_argument("--trace", action="store_true", help="print tracebacks")
    args = parser.parse_args()

    print("=" * 62)
    print("SMOKE TEST")
    print("=" * 62)

    print("\n[1] imports")

    @check("all auction modules import")
    def _():
        import auction.bidders, auction.bitmask, auction.db, auction.embeddings
        import auction.ingest, auction.llm_proxy, auction.matching, auction.mechanism
        import auction.oracle, auction.payments, auction.proxy, auction.retrieval
        import auction.retrieval_eval, auction.solver, auction.validation, auction.valuation
        import auction.wdp
        return "17 modules"

    print("\n[2] solver engine")

    @check("winner-determination engine available")
    def _():
        from auction import wdp
        engine = wdp.active_engine()
        if engine == "python":
            raise AssertionError("C++ engine not active - run `make cpp`")
        return engine

    @check("C++ and Python solvers agree (30 random instances)")
    def _():
        from auction.bitmask import build_mask
        from auction.solver import solve_winner_determination
        from auction import wdp

        rng = random.Random(1234)
        for _ in range(30):
            bids = [{
                "bid_id": i + 1,
                "bidder_id": rng.randint(1, 5),
                "price_cents": rng.randint(1000, 200000),
                "item_mask": build_mask(rng.sample(range(24), rng.randint(1, 4))),
            } for i in range(rng.randint(1, 12))]

            cpp = wdp.solve(bids, prefer_cpp=True)["total_value_cents"]
            py = solve_winner_determination(bids)["total_value_cents"]
            if cpp != py:
                raise AssertionError(f"cpp={cpp} python={py}")
        return "30/30 identical optima"

    print("\n[3] database")

    @check("database reachable and schema current")
    def _():
        from auction.db import get_conn
        required = {"item_vec", "category", "spec"}
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT column_name FROM information_schema.columns
                WHERE table_name = 'auction_items'
            """)
            cols = {r[0] for r in cur.fetchall()}
            cur.execute("""
                SELECT column_name FROM information_schema.columns
                WHERE table_name = 'auction_bids'
            """)
            bid_cols = {r[0] for r in cur.fetchall()}
        missing = (required - cols) | ({"status", "reject_reasons"} - bid_cols)
        if missing:
            raise AssertionError(f"missing columns {sorted(missing)} - run bootstrap_db.py")
        return "migrations 005/006/007 applied"

    @check("catalogues seeded")
    def _():
        from auction.db import get_conn
        from auction.retrieval import list_items
        with get_conn() as conn:
            n1, n2 = len(list_items(conn, 1)), len(list_items(conn, 2))
        if n1 < 28 or n2 < 200:
            raise AssertionError(f"auction1={n1} (want 28), auction2={n2} (want 200)")
        return f"auction1={n1} items, auction2={n2} items"

    print("\n[4] ground truth integrity")

    @check("retrievers read the profile, never the hidden interests")
    def _():
        # Structural test of the leak fix: mutating the hidden `interests` must
        # not move a retriever's ranking, but must move the ground truth.
        import copy
        from auction.bidders import SYNTHETIC_BIDDERS
        from auction.db import get_conn
        from auction.matching import relevance_lexical, score_item_for_bidder
        from auction.retrieval import list_items

        with get_conn() as conn:
            items = list_items(conn, 1)

        real = SYNTHETIC_BIDDERS[0]
        tampered = copy.deepcopy(real)
        tampered["interests"] = ["ups", "pdu"]  # deliberately wrong

        lex_same = all(
            relevance_lexical(i, real) == relevance_lexical(i, tampered) for i in items
        )
        if not lex_same:
            raise AssertionError("lexical retriever reads `interests` - leak present")

        truth_moved = any(
            score_item_for_bidder(i, real) != score_item_for_bidder(i, tampered)
            for i in items
        )
        if not truth_moved:
            raise AssertionError("ground truth ignores `interests` - valuation wired wrong")
        return "retriever invariant to interests; ground truth sensitive to it"

    @check("profiles state their complementarities")
    def _():
        from auction.bidders import SYNTHETIC_BIDDERS
        # The fairness fix: an agent must be able to learn, from the visible
        # profile alone, that bundles are worth more than the sum of parts.
        cues = ("together", "premium", "on its own", "barely sells",
                "ready to fill", "same lot", "rarely want just one")
        missing = [b["name"] for b in SYNTHETIC_BIDDERS
                   if not any(c in b["profile"].lower() for c in cues)]
        if missing:
            raise AssertionError(f"no complementarity cue in profile for {missing}")
        return f"{len(SYNTHETIC_BIDDERS)}/{len(SYNTHETIC_BIDDERS)} profiles"

    @check("oracle optimum unchanged (valuation ground truth stable)")
    def _():
        from auction.bidders import SYNTHETIC_BIDDERS
        from auction.db import get_conn
        from auction.oracle import solve_oracle_allocation
        from auction.retrieval import list_items
        expected = {1: 555213, 2: 580000}
        with get_conn() as conn:
            for auction_id, want in expected.items():
                items = list_items(conn, auction_id)
                got = solve_oracle_allocation(items, SYNTHETIC_BIDDERS, 3)["total_value_cents"]
                if got != want:
                    raise AssertionError(f"auction {auction_id}: {got} != {want}")
        return "auction1=£5552.13, auction2=£5800.00"

    print("\n[5] core logic")

    @check("validation gate rejects the right things")
    def _():
        from auction.bidders import SYNTHETIC_BIDDERS
        from auction.validation import validate_bid, violation_codes
        cat = [{"item_id": 1, "reserve_cents": 1000}, {"item_id": 2, "reserve_cents": 2000}]
        b = SYNTHETIC_BIDDERS[0]
        good = validate_bid([1, 2], 50000, b, cat, shown_item_ids=[1, 2])
        if not good["valid"]:
            raise AssertionError(f"valid bid rejected: {good}")
        halluc = validate_bid([1, 2], 50000, b, cat, shown_item_ids=[1])
        if "HALLUCINATED_ITEM" not in violation_codes(halluc):
            raise AssertionError("hallucination not caught")
        return "accepts valid, flags hallucination"

    @check("VCG payments reduce to second price")
    def _():
        from auction.payments import vcg_payments
        bids = [
            {"bid_id": 1, "bidder_id": 1, "price_cents": 1000, "item_mask": 0b01},
            {"bid_id": 2, "bidder_id": 2, "price_cents": 600, "item_mask": 0b01},
        ]
        r = vcg_payments(bids)
        pay = {w["bidder_id"]: w["payment_cents"] for w in r["winners"]}
        if pay != {1: 600}:
            raise AssertionError(f"expected winner to pay 600, got {pay}")
        return "winner pays the runner-up bid"

    print("\n[6] retrieval")

    @check("lexical retriever ranks from profile text")
    def _():
        from auction.bidders import SYNTHETIC_BIDDERS
        from auction.db import get_conn
        from auction.matching import profile_terms
        from auction.retrieval_eval import rank_items_keyword
        with get_conn() as conn:
            from auction.retrieval import list_items
            items = list_items(conn, 1)
        b = SYNTHETIC_BIDDERS[0]
        terms = profile_terms(b)
        if len(terms) < 5:
            raise AssertionError(f"only {len(terms)} query terms from profile")
        ranked = rank_items_keyword(items, b)
        if len(ranked) != len(items):
            raise AssertionError("ranking dropped items")
        return f"{len(terms)} query terms, ranks all {len(items)} items"

    @check("semantic retriever produces a sane ranking")
    def _():
        from auction.bidders import SYNTHETIC_BIDDERS
        from auction.db import get_conn
        from auction.embeddings import make_inmemory_semantic_ranker
        from auction.retrieval import list_items
        with get_conn() as conn:
            items = list_items(conn, 1)
        ranker = make_inmemory_semantic_ranker(items)
        top = ranker(items, SYNTHETIC_BIDDERS[0])[:5]
        if len(top) != 5 or len({i["item_id"] for i in top}) != 5:
            raise AssertionError("semantic ranking malformed")
        return f"top-5 for '{SYNTHETIC_BIDDERS[0]['name']}': {[i['sku'] for i in top]}"

    print("\n[7] agents")

    @check("deterministic proxy bids")
    def _():
        from auction.bidders import SYNTHETIC_BIDDERS
        from auction.db import get_conn
        from auction.proxy import proxy_best_bid
        from auction.retrieval import list_items
        with get_conn() as conn:
            items = list_items(conn, 1)
        a = proxy_best_bid(SYNTHETIC_BIDDERS[0], items, 3)
        if a["action"] != "TARGET_BUNDLE" or not a["item_ids"]:
            raise AssertionError(f"no bundle chosen: {a}")
        return f"{len(a['item_ids'])} items, £{a['valuation_cents'] / 100:.2f}"

    if not args.no_llm:
        @check("Ollama reachable")
        def _():
            import json, urllib.request
            from auction.llm_proxy import _endpoint, default_model
            with urllib.request.urlopen(_endpoint() + "/api/tags", timeout=15) as r:
                names = [m["name"] for m in json.loads(r.read())["models"]]
            if not names:
                raise AssertionError("no models installed")
            return f"model={default_model()}, installed={names}"

        @check("LLM proxy returns a parseable single bundle")
        def _():
            from auction.bidders import SYNTHETIC_BIDDERS
            from auction.db import get_conn
            from auction.llm_proxy import llm_proxy_bid
            from auction.retrieval import list_items
            with get_conn() as conn:
                items = list_items(conn, 1)[:12]
            a = llm_proxy_bid(SYNTHETIC_BIDDERS[0], items, max_bundle_size=3)
            shown = {i["item_id"] for i in items}
            if a["action"] == "TARGET_BUNDLE":
                stray = [i for i in a["item_ids"] if i not in shown]
                return f"picked {a['item_ids']}" + (f" STRAY={stray}" if stray else "")
            return f"returned CHECK ({a.get('question', '')[:60]})"

        @check("LLM proxy returns parseable XOR bundles")
        def _():
            from auction.bidders import SYNTHETIC_BIDDERS
            from auction.db import get_conn
            from auction.llm_proxy import llm_proxy_bundles
            from auction.retrieval import list_items
            with get_conn() as conn:
                items = list_items(conn, 1)[:12]
            a = llm_proxy_bundles(SYNTHETIC_BIDDERS[0], items, max_bundle_size=3, n_bundles=5)
            if a["action"] != "TARGET_BUNDLES" or not a["bundles"]:
                raise AssertionError(f"no bundles returned: {a.get('llm_reasoning', '')[:80]}")
            return f"{len(a['bundles'])} alternatives"

    print("\n[8] mechanism")

    @check("iterative mechanism runs one round")
    def _():
        from auction.db import get_conn
        from auction.mechanism import run_retrieval_augmented_mechanism
        with get_conn() as conn:
            r = run_retrieval_augmented_mechanism(conn, auction_id=1, top_k_by_round=(5,))
        row = r.rounds[0]
        if row["accepted_count"] == 0:
            raise AssertionError("no bids accepted")
        return (f"{row['accepted_count']} accepted, alloc eff "
                f"{row['allocation_efficiency']:.1%}, engine {row['solver_engine']}")

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    total = len(RESULTS)
    print("\n" + "=" * 62)
    print(f"RESULT: {passed}/{total} checks passed")
    if passed < total:
        print("\nFailed:")
        for ok, name, detail in RESULTS:
            if not ok:
                print(f"  - {name}: {detail}")
    print("=" * 62)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

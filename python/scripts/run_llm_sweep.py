"""
Focus sweep over catalogue size.

The question: as the catalogue grows, does an agent's selection get worse, and
does a fixed retrieval window hold it steady?

For each catalogue size N and each seed, two conditions run:
  1. full catalogue -> every bidder sees all N items
  2. semantic RAG   -> every bidder sees a fixed top-k window

The window size does not grow with N. That is the point. The full-catalogue
condition gets a bigger prompt every time N increases, while the RAG condition
gets the same eight items regardless, so the comparison isolates what happens
when there is more to attend to.

Three things are measured, and they are deliberately kept apart:
  on-profile -> of the items an agent picked, how many were actually relevant.
                Conditional on a bid being made.
  abstention -> how often an agent produced no bid at all
  efficiency -> welfare of the resulting allocation against the per-N oracle

Important:
abstention is not folded into on-profile. An agent that declines to bid and an
agent that bids on the wrong things are failing in opposite ways, and an
earlier version of this script scored both as zero, which made the metric
bimodal and hid what was happening.

Usage from repo root (Ollama serving):
    set -a; source .env; set +a
    PYTHONPATH=python python python/scripts/run_llm_sweep.py \
        --auction-id 2 --sizes 30,60,120,200 --top-k 15 --seeds 3
"""

import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.db import get_conn
from auction.embeddings import make_inmemory_semantic_ranker
from auction.llm_proxy import default_model, llm_proxy_bid
from auction.matching import score_item_for_bidder
from auction.oracle import solve_oracle_allocation
from auction.proxy import proxy_best_bid
from auction.retrieval import list_items
from auction.validation import validate_bid, violation_codes
from auction.wdp import solve


def money(cents):
    return f"£{cents / 100:.2f}"


def collect_allocation(items, bidders, proxy_fn, retrieve_fn, max_bundle_size):
    by_id = {it["item_id"]: it for it in items}
    accepted = []
    reject_counter = Counter()
    n_hallucinated = 0
    total_picks = 0
    relevant_picks = 0  # on-profile retention signal
    relevance_sum = 0   # graded version (score, not just score > 0)
    n_abstained = 0
    picks = []

    for bidder in bidders:
        candidates = retrieve_fn(bidder)
        shown_ids = [it["item_id"] for it in candidates]

        action = proxy_fn(bidder, candidates)
        if action["action"] != "TARGET_BUNDLE":
            # Abstention is a DIFFERENT failure from picking wrong items and is
            # counted separately; folding it into on-profile as a zero made the
            # metric bimodal and hid which failure was actually occurring.
            n_abstained += 1
            continue

        # Retention: of the items the agent picked, how many are truly on-profile?
        for i in action["item_ids"]:
            if i in by_id:
                relevance = score_item_for_bidder(by_id[i], bidder)
                total_picks += 1
                relevance_sum += relevance
                if relevance > 0:
                    relevant_picks += 1
                picks.append((bidder["bidder_id"], i, relevance, i in set(shown_ids)))

        result = validate_bid(
            item_ids=action["item_ids"], price_cents=action["valuation_cents"],
            bidder=bidder, catalogue_items=items, shown_item_ids=shown_ids,
            committed_cents=0, max_bundle_size=max_bundle_size, enforce_reserve=False,
        )
        if not result["valid"]:
            codes = violation_codes(result)
            reject_counter.update(codes)
            if "HALLUCINATED_ITEM" in codes or "UNKNOWN_ITEM" in codes:
                n_hallucinated += 1
            continue

        accepted.append({
            "bid_id": len(accepted) + 1,
            "bidder_id": bidder["bidder_id"],
            "price_cents": action["valuation_cents"],
            "item_mask": build_mask([by_id[i]["bit_index"] for i in action["item_ids"]]),
        })

    allocation = solve(accepted, enforce_one_bundle_per_bidder=True)
    return {
        "welfare": allocation["total_value_cents"],
        "n_hallucinated": n_hallucinated,
        "relevant_picks": relevant_picks,
        "total_picks": total_picks,
        "relevance_sum": relevance_sum,
        "n_abstained": n_abstained,
        "n_bidders": len(bidders),
        "picks": picks,
    }


def pct(x):
    return f"{x:.1%}"


def mean_std(values):
    m = statistics.mean(values) if values else 0.0
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return m, s


def micro_rate(successes, trials):
    """
    Pooled rate with a binomial standard error.

    Pooling every pick before dividing (a micro-average) weights each pick
    equally, instead of letting a seed with three picks count as much as one
    with fifteen. The standard error is sqrt(p(1-p)/n), which is the right
    uncertainty for a proportion and far tighter than the spread of per-seed
    ratios it replaces.
    """
    if not trials:
        return 0.0, 0.0
    p = successes / trials
    return p, (p * (1 - p) / trials) ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-id", type=int, default=2)
    parser.add_argument("--sizes", default="30,60,120,200")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-bundle-size", type=int, default=3)
    parser.add_argument("--csv", default=None,
                        help="append per-N results (with std devs) to this CSV")
    parser.add_argument("--dump-picks", default=None,
                        help="append every individual pick to this CSV, so retention "
                             "metrics can be recomputed later without re-running")
    args = parser.parse_args()

    picks_writer = None
    picks_file = None
    if args.dump_picks:
        path = Path(args.dump_picks)
        new = not path.exists()
        picks_file = path.open("a", newline="")
        picks_writer = csv.writer(picks_file)
        if new:
            picks_writer.writerow([
                "model", "N", "condition", "seed", "bidder_id",
                "item_id", "true_relevance", "in_window",
            ])

    csv_writer = None
    csv_file = None
    if args.csv:
        path = Path(args.csv)
        new = not path.exists()
        csv_file = path.open("a", newline="")
        csv_writer = csv.writer(csv_file)
        if new:
            csv_writer.writerow([
                "model", "auction_id", "top_k", "seeds", "N", "oracle_cents",
                "full_eff_mean", "full_eff_std", "rag_eff_mean", "rag_eff_std",
                "full_onprofile_mean", "full_onprofile_std",
                "rag_onprofile_mean", "rag_onprofile_std",
                "full_abstain_rate", "rag_abstain_rate",
                "full_total_picks", "rag_total_picks",
                "full_halluc_mean", "rag_halluc_mean",
            ])

    sizes = [int(s) for s in args.sizes.split(",")]
    mbs = args.max_bundle_size

    with get_conn() as conn:
        all_items = list_items(conn, args.auction_id)

    from auction.wdp import active_engine
    print(f"Focus-decay N-sweep  (auction {args.auction_id}, model={default_model()}, "
          f"fixed RAG top_k={args.top_k}, seeds={args.seeds})")
    print(f"Winner-determination engine: {active_engine()}")
    print("Fixed RAG window vs growing full catalogue; efficiency = alloc / per-N oracle.")
    print()
    print("efficiency = allocation / per-N oracle;  on-profile = fraction of the "
          "agent's picks that are truly relevant (retention signal)")
    print()
    print("on-profile is micro-averaged over every pick (+/- binomial SE); "
          "abstain = share of bidders that returned no bundle")
    print()
    print(f"{'N':>4} | {'oracle':>9} | "
          f"{'full eff':>16} | {'rag eff':>16} | "
          f"{'full on-prof':>15} | {'rag on-prof':>15} | "
          f"{'f-abst':>7} | {'r-abst':>7}")
    print("-" * 116)

    for n in sizes:
        items = all_items[:n]
        oracle_value = solve_oracle_allocation(items, SYNTHETIC_BIDDERS, mbs)["total_value_cents"]
        ranker = make_inmemory_semantic_ranker(items)

        def semantic_topk(bidder):
            return ranker(items, bidder)[:args.top_k]

        def full_catalogue(bidder):
            return items

        full_effs, rag_effs = [], []
        pooled = {"full": Counter(), "rag": Counter()}

        for seed in range(args.seeds):
            def llm(b, c, _seed=seed):
                return llm_proxy_bid(b, c, max_bundle_size=mbs, seed=_seed)

            f = collect_allocation(items, SYNTHETIC_BIDDERS, llm, full_catalogue, mbs)
            r = collect_allocation(items, SYNTHETIC_BIDDERS, llm, semantic_topk, mbs)
            full_effs.append(f["welfare"] / oracle_value if oracle_value else 0.0)
            rag_effs.append(r["welfare"] / oracle_value if oracle_value else 0.0)

            for key, res in (("full", f), ("rag", r)):
                for field in ("relevant_picks", "total_picks", "relevance_sum",
                              "n_abstained", "n_bidders", "n_hallucinated"):
                    pooled[key][field] += res[field]
                if picks_writer:
                    for bidder_id, item_id, relevance, in_window in res["picks"]:
                        picks_writer.writerow([
                            default_model(), n, key, seed, bidder_id, item_id,
                            relevance, int(in_window),
                        ])

        fm, fs = mean_std(full_effs)
        rm, rs = mean_std(rag_effs)
        # Micro-average: pool every pick across seeds, then divide. Averaging
        # per-seed ratios gave a 3-pick seed the same weight as a 15-pick one.
        f_on, f_se = micro_rate(pooled["full"]["relevant_picks"], pooled["full"]["total_picks"])
        r_on, r_se = micro_rate(pooled["rag"]["relevant_picks"], pooled["rag"]["total_picks"])
        f_abs = pooled["full"]["n_abstained"] / max(1, pooled["full"]["n_bidders"])
        r_abs = pooled["rag"]["n_abstained"] / max(1, pooled["rag"]["n_bidders"])

        print(f"{n:>4} | {money(oracle_value):>9} | "
              f"{pct(fm) + '±' + pct(fs):>16} | {pct(rm) + '±' + pct(rs):>16} | "
              f"{pct(f_on) + '±' + pct(f_se):>15} | {pct(r_on) + '±' + pct(r_se):>15} | "
              f"{pct(f_abs):>7} | {pct(r_abs):>7}")

        if csv_writer:
            csv_writer.writerow([
                default_model(), args.auction_id, args.top_k, args.seeds, n, oracle_value,
                f"{fm:.4f}", f"{fs:.4f}", f"{rm:.4f}", f"{rs:.4f}",
                f"{f_on:.4f}", f"{f_se:.4f}", f"{r_on:.4f}", f"{r_se:.4f}",
                f"{f_abs:.4f}", f"{r_abs:.4f}",
                pooled["full"]["total_picks"], pooled["rag"]["total_picks"],
                f"{pooled['full']['n_hallucinated'] / args.seeds:.3f}",
                f"{pooled['rag']['n_hallucinated'] / args.seeds:.3f}",
            ])
            csv_file.flush()

    if csv_file:
        csv_file.close()
    if picks_file:
        picks_file.close()


if __name__ == "__main__":
    main()

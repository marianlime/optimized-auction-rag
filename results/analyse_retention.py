"""
Recompute retention metrics from logged picks.

At small N the catalogue does not hold relevant items for every bidder. On the
28-item auction the first six items are four servers and two switches, so the
Storage Buyer has nothing it could sensibly bid on. Declining to bid there is
the right answer, not a focus failure, and counting it as one confounds the
metric.

Restricting to N >= 20 removes that. Every bidder has relevant items available
at that size, so abstention means something went wrong. It is also the regime
the 20+ item claim is actually about.

This runs entirely offline. Every individual pick was logged during the sweep,
so retention can be recomputed under a different definition without spending
another minute of model time. That matters if someone asks for a metric that
was not anticipated.

    python results/analyse_retention.py [--min-n 20]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

MODEL_ALIASES = {"qwen3:latest": "qwen3:8b", "qwen3": "qwen3:8b"}
LABEL = {"qwen3:0.6b": "Qwen3 0.6B", "qwen3:1.7b": "Qwen3 1.7B", "qwen3:8b": "Qwen3 8B"}
ORDER = ["qwen3:0.6b", "qwen3:1.7b", "qwen3:8b"]


def norm(model):
    return MODEL_ALIASES.get(model, model)


def binomial_se(successes, trials):
    if not trials:
        return 0.0, 0.0
    p = successes / trials
    return p, (p * (1 - p) / trials) ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-n", type=int, default=20)
    parser.add_argument("--picks", default=None)
    parser.add_argument("--summary", default=None)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    picks_path = Path(args.picks) if args.picks else here / "sweep_picks.csv"
    summary_path = Path(args.summary) if args.summary else here / "sweep_10seed.csv"

    for path in (picks_path, summary_path):
        if not path.exists():
            raise SystemExit(f"missing {path}")

    # --- pooled picks -> on-profile, restricted to N >= min_n -----------------
    pooled = defaultdict(lambda: {"rel": 0, "tot": 0, "grade": 0})
    per_n = defaultdict(lambda: {"rel": 0, "tot": 0})

    with open(picks_path, newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["N"])
            if n < args.min_n:
                continue
            key = (norm(r["model"]), r["condition"])
            relevance = int(r["true_relevance"])
            pooled[key]["tot"] += 1
            pooled[key]["grade"] += relevance
            if relevance > 0:
                pooled[key]["rel"] += 1
            per_n[(key[0], key[1], n)]["tot"] += 1
            if relevance > 0:
                per_n[(key[0], key[1], n)]["rel"] += 1

    # --- abstention from the summary rows ------------------------------------
    abstain = defaultdict(list)
    with open(summary_path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["N"]) < args.min_n:
                continue
            m = norm(r["model"])
            abstain[(m, "full")].append(float(r["full_abstain_rate"]))
            abstain[(m, "rag")].append(float(r["rag_abstain_rate"]))

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    print(f"Retention, restricted to N >= {args.min_n}")
    print("=" * 78)
    print("On-profile pooled over every pick (binomial SE); abstention averaged "
          "over the included N.")
    print()
    print(f"{'model':>12} | {'condition':>9} | {'picks':>6} | {'on-profile':>15} | "
          f"{'mean grade':>10} | {'abstain':>8}")
    print("-" * 78)

    for model in ORDER:
        for condition in ("full", "rag"):
            key = (model, condition)
            if key not in pooled:
                continue
            d = pooled[key]
            p, se = binomial_se(d["rel"], d["tot"])
            grade = d["grade"] / d["tot"] if d["tot"] else 0.0
            print(f"{LABEL[model]:>12} | {condition:>9} | {d['tot']:>6} | "
                  f"{p:>7.1%} +/- {se:>4.1%} | {grade:>10.2f} | "
                  f"{mean(abstain[key]):>7.1%}")
        print("-" * 78)

    print()
    print(f"Per-N breakdown (on-profile)")
    print(f"{'model':>12} | {'N':>4} | {'full':>16} | {'rag':>16}")
    print("-" * 58)
    sizes = sorted({k[2] for k in per_n})
    for model in ORDER:
        for n in sizes:
            f_d = per_n.get((model, "full", n))
            r_d = per_n.get((model, "rag", n))
            if not f_d and not r_d:
                continue
            fp, fse = binomial_se(f_d["rel"], f_d["tot"]) if f_d else (0, 0)
            rp, rse = binomial_se(r_d["rel"], r_d["tot"]) if r_d else (0, 0)
            print(f"{LABEL[model]:>12} | {n:>4} | {fp:>7.1%} +/- {fse:>4.1%} | "
                  f"{rp:>7.1%} +/- {rse:>4.1%}")


if __name__ == "__main__":
    main()

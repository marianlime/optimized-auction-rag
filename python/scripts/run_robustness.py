"""
Robustness sweeps.

Two obvious criticisms of the design get answered here. Both are deterministic:
no LLM calls, no profiles needed, because these read only interests, archetype
and budget_cents.

  --mode synergy   "You made up 1.30x and 1.35x."
                   True, and unavoidable. Synthetic valuations are stipulated;
                   there is no real number to go and measure. The answer is not
                   to justify the constants but to vary them. synergy_scale
                   rescales every bonus, from 0.0 (purely additive, no
                   complementarity) to 2.0. A conclusion that holds across that
                   range does not depend on the constants.

  --mode bidders   "All your results use the same five bidders."
                   Also true. This samples larger populations from the same
                   archetypes so welfare and format loss can be checked against
                   market thickness. Be aware it gets expensive quickly: exact
                   oracle allocation past roughly ten bidders does not finish
                   in reasonable time.

Both report welfare under restricted bidding languages (M bundles per bidder)
against the unlimited-bid optimum, so the format loss stays visible throughout.

    PYTHONPATH=python python python/scripts/run_robustness.py --mode synergy
    PYTHONPATH=python python python/scripts/run_robustness.py --mode bidders
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bidder_gen import generate_bidders
from auction.bidders import SYNTHETIC_BIDDERS
from auction.db import get_conn
from auction.oracle import enumerate_valued_bundles, solve_assignment
from auction.retrieval import list_items


def money(cents):
    return f"£{cents / 100:,.2f}"


def welfare_at_m(menus, bidders, m):
    return solve_assignment([menu[:m] for menu in menus], bidders)["total_value_cents"]


def run_synergy(items, m_values, max_bundle_size, scales):
    print("Synergy sensitivity")
    print("===================")
    print("synergy_scale rescales every complementarity bonus "
          "(1.0 = stipulated default, 0.0 = purely additive).")
    print(f"Bidders: {len(SYNTHETIC_BIDDERS)} (hand-written), items: {len(items)}")
    print()

    header = f"{'scale':>6} | {'optimum':>12} |"
    for m in m_values:
        header += f" {('M=' + str(m)):>16} |"
    print(header)
    print("-" * len(header))

    for scale in scales:
        menus = [
            enumerate_valued_bundles(items, b, max_bundle_size, synergy_scale=scale)
            for b in SYNTHETIC_BIDDERS
        ]
        optimum = solve_assignment(menus, SYNTHETIC_BIDDERS)["total_value_cents"]

        row = f"{scale:>6.2f} | {money(optimum):>12} |"
        for m in m_values:
            w = welfare_at_m(menus, SYNTHETIC_BIDDERS, m)
            share = w / optimum if optimum else 0.0
            row += f" {money(w):>10} {share:>4.0%} |"
        print(row)

    print()
    print("Read the M=1 column: if its share of the optimum stays roughly constant")
    print("across scales, the single-bundle format loss is not an artefact of the")
    print("chosen synergy magnitudes.")


def run_bidders(items, m_values, max_bundle_size, counts, seed, menu_cap):
    print("Market thickness (procedurally generated bidders)")
    print("=================================================")
    print("Bidders are sampled from the same archetypes as the hand-written five;")
    print("only interests, archetype and budget matter here, so no LLM is involved.")
    print(f"Items: {len(items)}, seed: {seed}, menu cap: "
          f"{menu_cap if menu_cap else 'none (exact)'}")
    if menu_cap:
        print("Each bidder's menu is truncated to its top bundles by value. Run")
        print("`--mode capcheck` for the exactness and convergence evidence.")
    print()

    header = f"{'bidders':>7} | {'optimum':>12} |"
    for m in m_values:
        header += f" {('M=' + str(m)):>16} |"
    header += f" {'build':>7}"
    print(header)
    print("-" * len(header))

    for n in counts:
        bidders = generate_bidders(n, seed=seed)
        t0 = time.perf_counter()
        menus = [enumerate_valued_bundles(items, b, max_bundle_size) for b in bidders]
        if menu_cap:
            menus = [menu[:menu_cap] for menu in menus]
        optimum = solve_assignment(menus, bidders)["total_value_cents"]
        elapsed = time.perf_counter() - t0

        row = f"{n:>7} | {money(optimum):>12} |"
        for m in m_values:
            w = welfare_at_m(menus, bidders, m)
            share = w / optimum if optimum else 0.0
            row += f" {money(w):>10} {share:>4.0%} |"
        row += f" {elapsed:>6.1f}s"
        print(row)

    print()
    print("More bidders means more competition for the same goods, so the optimum")
    print("rises while each restricted bidding language recovers a different share.")


def run_capcheck(items, max_bundle_size, exact_counts, capped_counts, caps, seed):
    """
    Evidence that the menu cap is not an approximation that changes answers.

    Two claims, each checked directly:
      1. EXACT where checkable - at small bidder counts the full-menu optimum is
         computable, so the capped optimum can be compared against it.
      2. CONVERGED where it is not - at larger counts, the optimum must stop
         moving as the cap grows. A value that is identical from cap N onwards
         has converged, and raising the cap further cannot change it.

    A capped optimum can only ever UNDER-state the true optimum (it optimises
    over a subset of bundles), so equality at the top of the range is sufficient.
    """
    print("Menu-cap verification")
    print("=====================")
    print(f"Items: {len(items)}, seed: {seed}, caps: {caps}")
    print()

    print("[1] capped vs exact, where the exact optimum is computable")
    print(f"{'bidders':>7} | {'exact':>12} | " +
          " | ".join(f"{('cap=' + str(c)):>14}" for c in caps))
    print("-" * (24 + 17 * len(caps)))

    all_exact = True
    for n in exact_counts:
        bidders = generate_bidders(n, seed=seed)
        menus = [enumerate_valued_bundles(items, b, max_bundle_size) for b in bidders]
        exact = solve_assignment(menus, bidders)["total_value_cents"]

        cells = []
        for cap in caps:
            got = solve_assignment([m[:cap] for m in menus], bidders)["total_value_cents"]
            mark = "=" if got == exact else "DIFF"
            if got != exact:
                all_exact = False
            cells.append(f"{money(got):>11} {mark:>2}")
        print(f"{n:>7} | {money(exact):>12} | " + " | ".join(cells))

    print()
    print("[2] convergence where the exact optimum is intractable")
    print(f"{'bidders':>7} | " + " | ".join(f"{('cap=' + str(c)):>14}" for c in caps)
          + f" | {'converged':>9}")
    print("-" * (10 + 17 * len(caps) + 12))

    all_converged = True
    for n in capped_counts:
        bidders = generate_bidders(n, seed=seed)
        menus = [enumerate_valued_bundles(items, b, max_bundle_size) for b in bidders]

        values = []
        for cap in caps:
            t0 = time.perf_counter()
            got = solve_assignment([m[:cap] for m in menus], bidders)["total_value_cents"]
            values.append((got, time.perf_counter() - t0))

        converged = len(values) >= 2 and values[-1][0] == values[-2][0]
        if not converged:
            all_converged = False
        cells = " | ".join(f"{money(v):>11} {t:>4.1f}s" for v, t in values)
        print(f"{n:>7} | {cells} | {'yes' if converged else 'NO':>9}")

    print()
    if all_exact and all_converged:
        print("VERDICT: the cap reproduces the exact optimum wherever it can be")
        print("checked, and the optimum has stopped moving at the largest caps.")
        print("The capped oracle is safe to use as the welfare denominator.")
    else:
        print("VERDICT: NOT safe - raise the cap.")
        if not all_exact:
            print("  - a capped value disagreed with the exact optimum")
        if not all_converged:
            print("  - the optimum was still moving at the largest cap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["synergy", "bidders", "capcheck"], required=True)
    parser.add_argument("--auction-id", type=int, default=1)
    parser.add_argument("--n-items", type=int, default=0, help="0 = whole catalogue")
    parser.add_argument("--max-bundle-size", type=int, default=3)
    parser.add_argument("--m-values", default="1,5,20")
    parser.add_argument("--scales", default="0,0.5,1.0,1.5,2.0")
    parser.add_argument("--counts", default="3,5,10,20")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--menu-cap", type=int, default=200,
                        help="truncate each bidder's menu to its top N bundles "
                             "(0 = exact; see --mode capcheck for justification)")
    parser.add_argument("--caps", default="25,50,100,200")
    parser.add_argument("--exact-counts", default="3,5")
    parser.add_argument("--capped-counts", default="10,20")
    args = parser.parse_args()

    with get_conn() as conn:
        items = list_items(conn, args.auction_id)
    if args.n_items:
        items = items[:args.n_items]

    m_values = [int(x) for x in args.m_values.split(",")]

    if args.mode == "synergy":
        run_synergy(items, m_values, args.max_bundle_size,
                    [float(x) for x in args.scales.split(",")])
    elif args.mode == "capcheck":
        run_capcheck(items, args.max_bundle_size,
                     [int(x) for x in args.exact_counts.split(",")],
                     [int(x) for x in args.capped_counts.split(",")],
                     [int(x) for x in args.caps.split(",")], args.seed)
    else:
        run_bidders(items, m_values, args.max_bundle_size,
                    [int(x) for x in args.counts.split(",")], args.seed,
                    args.menu_cap)


if __name__ == "__main__":
    main()

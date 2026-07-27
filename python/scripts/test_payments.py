"""
Tests for the payment rules.

Every instance here is small enough to work out by hand, which is the point.
A payment rule that is subtly wrong still produces plausible-looking numbers,
so these are checked against answers derived on paper rather than against
whatever the code happened to return first.

The cases build up in order:
  1. one item, two bidders -> VCG must collapse to a second-price auction
  2. no competition        -> the winner imposes no cost on anyone, so pays 0
  3. complementarities     -> the textbook example, worked through below
  4. the core              -> that same outcome is NOT in the core
  5. pay-as-bid            -> more revenue, but zero surplus by construction
  6. binding alternatives  -> only the best forgone allocation moves payments

Case 4 is the one worth reading. VCG collects 1000 of 2000 welfare, but bidder
3 alone would have paid 1500 for the pair. The seller is leaving money on the
table, which is the standard objection to VCG in combinatorial auctions and the
reason core-selecting rules exist.

    PYTHONPATH=python python python/scripts/test_payments.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.payments import core_analysis, settlement_summary, vcg_payments

A, B = 0b01, 0b10
AB = 0b11


def bid(bid_id, bidder_id, price, mask):
    return {"bid_id": bid_id, "bidder_id": bidder_id,
            "price_cents": price, "item_mask": mask}


def payments_by_bidder(result):
    return {w["bidder_id"]: w["payment_cents"] for w in result["winners"]}


def main():
    print("payment rule tests")

    # 1. Single item, two bidders: VCG must reduce to a second-price auction.
    bids = [bid(1, 1, 1000, A), bid(2, 2, 600, A)]
    r = vcg_payments(bids)
    assert r["total_welfare_cents"] == 1000, r
    assert payments_by_bidder(r) == {1: 600}, r
    print("  ok: single item reduces to second price (winner pays 600)")

    # 2. No competition: the externality is zero, so the winner pays nothing.
    r = vcg_payments([bid(1, 1, 1000, A)])
    assert payments_by_bidder(r) == {1: 0}, r
    print("  ok: uncontested winner pays 0")

    # 3. Canonical complementarity example.
    #    b1: 10 for {A}, b2: 10 for {B}, b3: 15 for {A,B}
    #    Efficient: b1 + b2 win, welfare 20.
    #    p_1 = W(without 1) - (W - v_1) = 15 - 10 = 5, and symmetrically p_2 = 5.
    bids = [bid(1, 1, 1000, A), bid(2, 2, 1000, B), bid(3, 3, 1500, AB)]
    r = vcg_payments(bids)
    assert r["total_welfare_cents"] == 2000, r
    assert payments_by_bidder(r) == {1: 500, 2: 500}, r
    assert r["individually_rational"], r
    print("  ok: complementarity example pays 500 each (revenue 1000 of welfare 2000)")

    # 4. That same outcome is NOT in the core: bidder 3 alone would pay 1500,
    #    but the seller only collects 1000.
    core = core_analysis(bids, r)
    assert not core["in_core"], core
    assert core["core_deficit_cents"] == 500, core
    assert core["blocking_coalition"] == [3], core
    print(f"  ok: VCG revenue outside the core (deficit 500, blocked by bidder 3)")

    # 5. Pay-as-bid extracts full value but leaves winners zero surplus.
    s = settlement_summary(bids)
    assert s["pay_as_bid_revenue_cents"] == 2000, s
    assert s["vcg_revenue_cents"] == 1000, s
    assert s["vcg_bidder_surplus_cents"] == 1000, s
    assert abs(s["vcg_revenue_share"] - 0.5) < 1e-9, s
    print("  ok: pay-as-bid revenue 2000 vs VCG 1000 (VCG collects 50% of welfare)")

    # 6a. Only the BINDING alternative matters: a competitor weaker than the
    #     existing best forgone allocation (1500) leaves payments untouched.
    weaker = bids + [bid(4, 4, 1400, AB)]
    r_weak = vcg_payments(weaker)
    assert r_weak["revenue_cents"] == r["revenue_cents"], r_weak
    print("  ok: a non-binding competitor (1400 < 1500) leaves VCG revenue unchanged")

    # 6b. A competitor that raises the best forgone allocation raises payments:
    #     p_i = W(without i) - (W - v_i) = 1800 - 1000 = 800 each.
    stronger = bids + [bid(4, 4, 1800, AB)]
    r_strong = vcg_payments(stronger)
    assert r_strong["total_welfare_cents"] == 2000, r_strong
    assert payments_by_bidder(r_strong) == {1: 800, 2: 800}, r_strong
    print(f"  ok: a binding competitor raises VCG revenue "
          f"({r['revenue_cents']} -> {r_strong['revenue_cents']})")

    # 7. Individual rationality must hold on every instance above.
    for label, instance in (("base", bids), ("weaker", weaker), ("stronger", stronger)):
        res = vcg_payments(instance)
        for w in res["winners"]:
            assert 0 <= w["payment_cents"] <= w["value_cents"], (label, w)
    print("  ok: 0 <= payment <= value for every winner (individually rational)")

    print("all payment tests passed")


if __name__ == "__main__":
    main()

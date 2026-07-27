from auction.bitmask import mask_conflict, mask_union


def solve_winner_determination(bids, enforce_one_bundle_per_bidder=True):
    """
    Exact brute-force winner determination for small/medium candidate sets.

    Kept as the readable reference implementation; the C++ core
    (cpp/, exposed via auction.wdp) is the fast path.

    bids format:
    {
        "bid_id": int,
        "bidder_id": int,
        "price_cents": int,
        "item_mask": int   # 256-bit int, bit i == item bit_index i
    }
    """

    best_value = 0
    best_solution = []

    # Sort high-value bids first. This makes better incumbents appear earlier.
    bids = sorted(bids, key=lambda b: b["price_cents"], reverse=True)

    def dfs(index, used_mask, used_bidders, current_value, chosen):
        nonlocal best_value, best_solution

        if index == len(bids):
            if current_value > best_value:
                best_value = current_value
                best_solution = chosen[:]
            return

        bid = bids[index]

        # Option 1: skip the bid
        dfs(index + 1, used_mask, used_bidders, current_value, chosen)

        # Option 2: take the bid if feasible
        bidder_conflict = (
            enforce_one_bundle_per_bidder
            and bid["bidder_id"] in used_bidders
        )

        item_conflict = mask_conflict(used_mask, bid["item_mask"])

        if not bidder_conflict and not item_conflict:
            chosen.append(bid)
            new_used_mask = mask_union(used_mask, bid["item_mask"])
            new_used_bidders = used_bidders | {bid["bidder_id"]}

            dfs(
                index + 1,
                new_used_mask,
                new_used_bidders,
                current_value + bid["price_cents"],
                chosen,
            )

            chosen.pop()

    dfs(
        index=0,
        used_mask=0,
        used_bidders=set(),
        current_value=0,
        chosen=[],
    )

    return {
        "total_value_cents": best_value,
        "winning_bids": best_solution,
    }
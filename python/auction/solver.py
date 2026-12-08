from auction.bitmask import mask_conflict, mask_union


def exclusivity_key(bid):
    """
    Which alternative-set a bid belongs to, for the purpose of exclusivity.

      xor_group present -> that group
      absent or None    -> the bidder

    Important: that fallback is what makes keying on the group a re-key rather
    than a change in behaviour. Plenty of callers build bid dicts in memory and
    never go near the database (mechanism.py, the differential test), so a
    missing key has to mean precisely what the old bidder_id rule meant.

    This is the same rule ingest.resolve_xor_group applies on the write side.
    It is stated twice because the two guard different boundaries: one decides
    what gets stored, this one decides what an un-grouped dict means.
    """
    group = bid.get("xor_group")
    return bid["bidder_id"] if group is None else group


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
        "item_mask": int,  # 256-bit int, bit i == item bit_index i
        "xor_group": int   # optional. Defaults to bidder_id
    }

    Exclusivity is keyed on xor_group, not bidder_id. Bids sharing a group are
    mutually exclusive alternatives, so at most one of them can win; bids in
    different groups can win together. A bidder holding several groups can
    therefore win several bundles, which is what makes this OR-of-XOR rather
    than a single XOR per bidder.

    enforce_one_bundle_per_bidder keeps its name for compatibility with the
    C++ bindings, but it now gates one bundle per *group*.
    """

    best_value = 0
    best_solution = []

    # Sort high-value bids first. This makes better incumbents appear earlier.
    bids = sorted(bids, key=lambda b: b["price_cents"], reverse=True)

    def dfs(index, used_mask, used_groups, current_value, chosen):
        nonlocal best_value, best_solution

        if index == len(bids):
            if current_value > best_value:
                best_value = current_value
                best_solution = chosen[:]
            return

        bid = bids[index]

        # Option 1: skip the bid
        dfs(index + 1, used_mask, used_groups, current_value, chosen)

        # Option 2: take the bid if feasible
        group = exclusivity_key(bid)

        group_conflict = (
            enforce_one_bundle_per_bidder
            and group in used_groups
        )

        item_conflict = mask_conflict(used_mask, bid["item_mask"])

        if not group_conflict and not item_conflict:
            chosen.append(bid)
            new_used_mask = mask_union(used_mask, bid["item_mask"])
            new_used_groups = used_groups | {group}

            dfs(
                index + 1,
                new_used_mask,
                new_used_groups,
                current_value + bid["price_cents"],
                chosen,
            )

            chosen.pop()

    dfs(
        index=0,
        used_mask=0,
        used_groups=set(),
        current_value=0,
        chosen=[],
    )

    return {
        "total_value_cents": best_value,
        "winning_bids": best_solution,
    }
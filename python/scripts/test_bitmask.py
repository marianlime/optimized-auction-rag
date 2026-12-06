"""
Tests for the item-mask representation.

An item set is represented three different ways in this project, and all three
have to agree or allocations silently corrupt:

  1. a Python int, one bit per item          (auction.bitmask)
  2. a bit(256) string column in Postgres    (auction_bids.item_mask)
  3. uint64_t[4] in the C++ solver           (Mask256, parsed from hex)

Nothing warns you when these disagree. A mask written with one convention and
read with another produces a valid-looking bid for the wrong items, so the
conversions are tested directly rather than assumed.

    PYTHONPATH=python python python/scripts/test_bitmask.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.bitmask import (
    build_mask,
    mask_conflict,
    mask_from_bitstring,
    mask_to_bitstring,
    mask_to_hex,
    mask_union,
)
from auction.config import MASK_WIDTH


def main():
    print("bitmask tests")

    # --- construction ----------------------------------------------------
    m = build_mask([0, 5, 255])
    assert m == (1 << 0) | (1 << 5) | (1 << 255), m
    assert build_mask([]) == 0
    print("  ok: build_mask sets exactly the requested bits")

    for bad in (-1, MASK_WIDTH, MASK_WIDTH + 10):
        try:
            build_mask([bad])
        except ValueError:
            pass
        else:
            raise AssertionError(f"bit index {bad} should be rejected")
    print(f"  ok: indexes outside 0..{MASK_WIDTH - 1} are rejected")

    # Repeating an index must not toggle the bit back off.
    assert build_mask([3, 3, 3]) == build_mask([3])
    print("  ok: a repeated index is idempotent, not a toggle")

    # --- set operations --------------------------------------------------
    a, b, c = build_mask([1, 2]), build_mask([2, 3]), build_mask([4])
    assert mask_conflict(a, b) is True          # share item 2
    assert mask_conflict(a, c) is False         # disjoint
    assert mask_conflict(a, 0) is False         # empty conflicts with nothing
    assert mask_union(a, c) == build_mask([1, 2, 4])
    print("  ok: conflict and union behave as set intersection and union")

    # --- Postgres bit(256) round trip ------------------------------------
    # Convention: string position i holds bit_index i. This is the opposite of
    # how Python renders an int in binary, which is exactly why it is pinned
    # down here - the original DB rows were written this way.
    s = mask_to_bitstring(m)
    assert len(s) == MASK_WIDTH, len(s)
    assert s[0] == "1" and s[5] == "1" and s[255] == "1"
    assert s.count("1") == 3
    assert mask_from_bitstring(s) == m
    print(f"  ok: bitstring is {MASK_WIDTH} chars, position i == bit_index i, round trips")

    assert mask_to_bitstring(0) == "0" * MASK_WIDTH
    assert mask_from_bitstring("0" * MASK_WIDTH) == 0
    print("  ok: the empty mask round trips")

    # --- hex form handed to the C++ solver -------------------------------
    # Fixed width and big-endian, because Mask256::from_hex reads the first
    # 16 characters as the most significant word.
    h = mask_to_hex(m)
    assert len(h) == MASK_WIDTH // 4 == 64, len(h)
    assert int(h, 16) == m
    assert mask_to_hex(0) == "0" * 64
    assert mask_to_hex(build_mask([255]))[0] == "8"   # top bit -> leading nibble
    assert mask_to_hex(build_mask([0]))[-1] == "1"    # bit 0 -> last nibble
    print("  ok: hex is fixed 64 chars, big-endian, matches Mask256::from_hex")

    # --- the three representations agree ---------------------------------
    for indexes in ([], [0], [255], [0, 255], [7, 64, 128, 200]):
        original = build_mask(indexes)
        via_string = mask_from_bitstring(mask_to_bitstring(original))
        via_hex = int(mask_to_hex(original), 16)
        assert via_string == original == via_hex, indexes
    print("  ok: int, bitstring and hex agree on every sampled item set")

    print("all bitmask tests passed")


if __name__ == "__main__":
    main()

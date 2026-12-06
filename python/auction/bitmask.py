from auction.config import MASK_WIDTH


def build_mask(bit_indexes, width=MASK_WIDTH) -> int:
  mask = 0

  for idx in bit_indexes:
    if idx < 0 or idx >= width:
      raise ValueError(f"bit index {idx} out of range")
    mask |= 1 << idx

  return mask


def mask_conflict(mask_a: int, mask_b: int) -> bool:
  return (mask_a & mask_b) != 0


def mask_union(mask_a: int, mask_b: int) -> int:
  return mask_a | mask_b


def mask_to_bitstring(mask: int, width=MASK_WIDTH) -> str:
  """
  Render for Postgres bit(256). Convention: string position i == bit_index i,
  matching the original string-based masks already stored in the DB.
  """
  return "".join("1" if (mask >> i) & 1 else "0" for i in range(width))


def mask_from_bitstring(bits: str) -> int:
  mask = 0

  for i, ch in enumerate(bits):
    if ch == "1":
      mask |= 1 << i

  return mask


def mask_to_hex(mask: int, width=MASK_WIDTH) -> str:
  """Fixed-width hex form used to pass masks to the C++ core."""
  return f"{mask:0{width // 4}x}"

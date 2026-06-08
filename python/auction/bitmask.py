def build_mask(bit_indexes, width=256):
  bits = ["0"] * width
  
  for idx in bit_indexes:
    if idx < 0 or idx >= width:
      raise ValueError(f"bit index {idx} out of range")
    bits[idx] = "1"
  
  return "".join(bits)

def mask_conflict(mask_a: str, mask_b: str) -> bool:
  return any(a == "1" and b == "1" for a, b in zip(mask_a, mask_b))


def mask_union(mask_a: str, mask_b: str) -> str:
  return "".join(
    "1" if a == "1" or b == "1" else "0"
    for a, b in zip(mask_a, mask_b)
  )
"""
Environment and solver-engine check.

Answers one question quickly: is the C++ solver actually running, or has the
pipeline silently fallen back to the Python reference implementation?

Worth checking before quoting any timing, because the fallback is invisible
otherwise - results are identical either way, which is by design, so nothing
looks wrong when the compiled engine is not being used.

    PYTHONPATH=python python python/scripts/check_env.py
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from auction import wdp

    print("=== solver engine ===")
    print(f"  pybind11 module (auction_core) importable: {wdp._core is not None}")
    print(f"  wdp_cli binary available:                  {wdp._cli_path() is not None}")
    print(f"  ACTIVE engine:                             {wdp.active_engine()}")

    # Solve a tiny known instance (optimum is bids 1+3 = 150) and report engine.
    bids = [
        {"bid_id": 1, "bidder_id": 1, "price_cents": 100, "item_mask": 0b011},
        {"bid_id": 2, "bidder_id": 2, "price_cents": 80, "item_mask": 0b110},
        {"bid_id": 3, "bidder_id": 3, "price_cents": 50, "item_mask": 0b100},
    ]
    result = wdp.solve(bids)
    ok = result["total_value_cents"] == 150 and sorted(
        b["bid_id"] for b in result["winning_bids"]) == [1, 3]
    print(f"  live solve: engine={result['engine']}, "
          f"value={result['total_value_cents']} (expect 150), correct={ok}")

    print("\n=== python bits ===")
    print(f"  python: {sys.version.split()[0]}  ({sys.executable})")
    for mod in ("numpy", "sentence_transformers", "psycopg", "pybind11", "matplotlib"):
        present = importlib.util.find_spec(mod) is not None
        print(f"  {mod:>22}: {'yes' if present else 'MISSING'}")

    print("\n=== verdict ===")
    if wdp.has_cpp_engine():
        print(f"  C++ engine ACTIVE ({wdp.active_engine()}) — winner determination runs in compiled code.")
    else:
        print("  C++ engine NOT active — pipeline is on the Python reference solver.")
        print("  (Correct, but to run the compiled solver see the README 'C++ engine' section.)")


if __name__ == "__main__":
    main()

"""
Winner determination entry point.

Everything that needs an allocation calls solve() here rather than picking a
solver itself. Three engines are tried in order:

  1. cpp (pybind11) -> in-process, fastest. Needs the auction_core module built
  2. cpp (cli)      -> the build/wdp_cli binary, over stdin/stdout. Works as
                       soon as `make cpp` has run, no extra dependencies
  3. python         -> the reference solver in auction.solver

Exclusivity is keyed on each bid's xor_group, which defaults to bidder_id, so
all three engines implement OR-of-XOR. The C++ side needs no knowledge of
groups: it is handed the key in the slot that used to carry bidder_id, and it
only ever asks whether two bids share it.

Important:
the engine choice never changes an answer. All three are proven to agree by
scripts/diff_test_solver.py, which checks them against each other on random
instances. The only thing that changes is whether the work happens in compiled
code. That is what makes it safe to switch engines partway through a project
without invalidating earlier results.

Set WDP_ENGINE=python to force the reference solver, for example when checking
that a result did not come from a solver bug.
"""

import os
import subprocess
from pathlib import Path

from auction import config
from auction.bitmask import mask_to_hex
from auction.solver import exclusivity_key
from auction.solver import solve_winner_determination as _solve_py

try:
    import auction_core as _core
except ImportError:
    _core = None


def _cli_path():
    override = os.environ.get("WDP_CLI")
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(Path.cwd() / "build" / "wdp_cli")
    candidates.append(config.BUILD_DIR / "wdp_cli")
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def active_engine() -> str:
    """Which engine solve() will use, given the current environment."""
    if os.environ.get("WDP_ENGINE") == "python":
        return "python"
    if _core is not None:
        return "cpp (pybind11)"
    if _cli_path() is not None:
        return "cpp (cli)"
    return "python"


def has_cpp_engine() -> bool:
    return active_engine().startswith("cpp")


def _result(total, winning_ids, bids, engine):
    winning = set(winning_ids)
    return {
        "total_value_cents": total,
        "winning_bids": [b for b in bids if b["bid_id"] in winning],
        "engine": engine,
    }


def _solve_pybind(bids, enforce):
    # The second slot is the exclusivity key. The C++ core maps it through
    # bidder_to_index and only ever asks whether two bids share it, so handing
    # it the xor_group gives OR-of-XOR with no change on the C++ side.
    raw = [
        (b["bid_id"], exclusivity_key(b), b["price_cents"], mask_to_hex(b["item_mask"]))
        for b in bids
    ]
    total, winning_ids = _core.solve_winner_determination(raw, enforce)
    return _result(total, winning_ids, bids, "cpp (pybind11)")


def _solve_cli(bids, enforce, cli):
    lines = [f"{len(bids)} {1 if enforce else 0}"]
    for b in bids:
        lines.append(
            f"{b['bid_id']} {exclusivity_key(b)} {b['price_cents']} {mask_to_hex(b['item_mask'])}"
        )
    proc = subprocess.run(
        [cli], input="\n".join(lines) + "\n",
        capture_output=True, text=True, check=True,
    )
    out = proc.stdout.splitlines()
    total = int(out[0]) if out else 0
    ids = [int(x) for x in out[1].split()] if len(out) > 1 and out[1].strip() else []
    return _result(total, ids, bids, "cpp (cli)")


def solve(bids, enforce_one_bundle_per_bidder=True, prefer_cpp=True):
    engine = active_engine() if prefer_cpp else "python"

    if not bids:
        return {"total_value_cents": 0, "winning_bids": [], "engine": engine}

    if engine == "cpp (pybind11)":
        return _solve_pybind(bids, enforce_one_bundle_per_bidder)
    if engine == "cpp (cli)":
        return _solve_cli(bids, enforce_one_bundle_per_bidder, _cli_path())

    result = _solve_py(bids, enforce_one_bundle_per_bidder)
    result["engine"] = "python"
    return result

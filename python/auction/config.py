"""
Central configuration.

Every default an experiment depends on lives here rather than in the script
that happens to use it. Before this file, the same numbers were repeated across
nineteen scripts - max_bundle_size=3 appeared ten times, auction_id=1 six times
- so changing an experimental parameter meant finding every copy of it and
hoping none were missed.

Three things follow from keeping them in one place:

  1. a parameter can be changed once and every experiment agrees
  2. the experimental setup can be read off a single file rather than
     reconstructed from argparse defaults
  3. a run can record what it was configured with, which is what makes a
     result reproducible rather than merely repeatable

Anything that varies per run stays a command-line argument. What lives here is
the default that argument falls back to.

Environment variables override a few of these, because they describe the
machine rather than the experiment: OLLAMA_URL, OLLAMA_MODEL, WDP_ENGINE and
WDP_CLI. Everything else is fixed in code on purpose, so an experiment cannot
quietly change because a shell variable was left set.
"""

import os
from pathlib import Path

# --- paths ---------------------------------------------------------------
# Resolved from this file rather than the working directory, so a script run
# from anywhere still finds the right places.

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
SQL_DIR = REPO_ROOT / "sql"
BUILD_DIR = REPO_ROOT / "build"

# Frozen outputs. These names are referenced by the plot scripts, so changing
# one here changes it everywhere.
XOR_RESULTS_CSV = RESULTS_DIR / "xor_results.csv"
SWEEP_CSV = RESULTS_DIR / "sweep_10seed.csv"
SWEEP_PICKS_CSV = RESULTS_DIR / "sweep_picks.csv"

# OR-of-XOR, once exclusivity moved from bidder_id to xor_group. The first
# holds the controlled comparison at one retrieval width; the second sweeps
# the width, which is where the interesting part shows up.
OR_XOR_CSV = RESULTS_DIR / "or_xor_language_gain.csv"
BIDDER_SWEEP_CSV = RESULTS_DIR / "bidder_sweep.csv"

# --- catalogues ----------------------------------------------------------
# Two auctions exist. The 28-item one is the headline catalogue; the 200-item
# one exists because a claim about 20+ items cannot be tested on a catalogue
# where a top-8 window is already most of the items.

DEMO_AUCTION_ID = 1
DEMO_AUCTION_TITLE = "Salvage Sale"

LARGE_AUCTION_ID = 2
LARGE_AUCTION_TITLE = "Large Salvage Catalogue"
LARGE_CATALOGUE_SIZE = 200

# --- auction rules -------------------------------------------------------

# Bundle size cap. This is the single most load-bearing number in the project:
# the oracle enumerates every bundle up to this size, so raising it by one
# multiplies the search by roughly the catalogue size.
MAX_BUNDLE_SIZE = 3

# Bundles a bidder may submit under XOR bidding. One is the restricted format
# that caps welfare near 46%; five is what the experiments use.
N_BUNDLES_XOR = 5

# Whether a bidder may win more than one bundle. False everywhere - that is
# what makes the bids exclusive (XOR) rather than additive.
ALLOW_MULTIPLE_WINS_PER_BIDDER = False

# --- retrieval -----------------------------------------------------------

# The retrieval window. Fixed, and deliberately not scaled with catalogue size:
# holding it constant while N grows is what the focus experiment measures.
DEFAULT_TOP_K = 8

# Embedding model. 384 dimensions, which is what the item_vec and bundle_vec
# columns in the schema expect.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# Minimum token length for the lexical retriever's query terms. Shorter words
# are function words that match everything and signal nothing.
LEXICAL_MIN_TERM_LENGTH = 4

# --- models --------------------------------------------------------------

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3")

# The capacity ladder. Results are reported across all three, because the whole
# finding is that the benefit of retrieval depends on which of these you use.
MODEL_LADDER = ("qwen3:0.6b", "qwen3:1.7b", "qwen3:latest")

# Generation settings. num_ctx is the important one: Ollama defaults to 4096,
# which silently truncates a full-catalogue prompt from the front and drops the
# system instructions and the buyer profile with it. The model then bids blind
# and every bidder returns the same bundle.
LLM_NUM_CTX = 16384
LLM_TEMPERATURE = 0.2
LLM_NUM_PREDICT = 800
LLM_NUM_PREDICT_XOR = 1600      # more output needed for several bundles
LLM_TIMEOUT_SECONDS = 300
LLM_RETRIES = 3                  # Ollama drops a connection occasionally

# --- experiment grids ----------------------------------------------------

# Catalogue sizes. The first list spans the 28-item catalogue, from below the
# old six-item ceiling up to the 20+ regime the claim is about.
SWEEP_SIZES_DEMO = (6, 12, 20, 28)
SWEEP_SIZES_LARGE = (30, 60, 120, 200)

# Repeats. Ten for the headline sweep, three where a run is expensive.
DEFAULT_SEEDS = 10
QUICK_SEEDS = 3

# Bundles per bidder, for the expressiveness curve. Goes well past the point
# where welfare saturates so the saturation itself is visible.
EXPRESSIVENESS_M_VALUES = (1, 2, 3, 5, 10, 20, 50, 100)

# Synergy strength multiplier. 1.0 is the stated magnitudes, 0.0 removes
# complementarity entirely. Sweeping this is what stops the conclusions
# resting on numbers that were chosen rather than measured.
SYNERGY_SCALES = (0.0, 0.5, 1.0, 1.5, 2.0)

# Market thickness. Gets expensive fast: exact oracle allocation past roughly
# ten bidders does not finish in reasonable time.
BIDDER_COUNTS = (3, 5, 10, 20)
BIDDER_MENU_CAP = 200
BIDDER_MENU_CAPS_TO_CHECK = (25, 50, 100, 200)

# Generated bidder budgets, in cents.
BIDDER_BUDGET_RANGE = (70_000, 165_000)

# --- solver --------------------------------------------------------------

# Bit width of an item mask. Matches bit(256) in the schema and uint64_t[4] in
# the C++ solver, so all three agree on what an item set is.
MASK_WIDTH = 256


def wdp_cli_path() -> Path:
    """
    Where the compiled solver binary lives.

    WDP_CLI overrides it, which is useful when the build sits outside the repo.
    """
    override = os.environ.get("WDP_CLI")
    return Path(override) if override else BUILD_DIR / "wdp_cli"

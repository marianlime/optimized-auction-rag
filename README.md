# Combinatorial-auction focused RAG aimed at helping smaller parameter LLM models

A measurement instrument for studying whether a retrieval-augmented (RAG) LLM
bidding agent can retain focus over 20+ catalogue items. Combinatorial auctions
with hidden bundle-synergy valuations make focus failures quantifiable: an
oracle computes the optimal allocation, and each agent's allocation is scored
against it.

- **Python reasoning plane** — retrieval (keyword + semantic BGE), prompts, the
  LLM proxy (Qwen via Ollama), the deterministic proxy, validation gate, oracle,
  metrics.
- **C++ market plane** — exact winner determination (branch-and-bound over
  256-bit masks), used through `auction.wdp`.
- **Postgres + pgvector** — catalogue, bids, item/bundle embeddings.

## Headline results

The main evaluation uses a controlled combinatorial auction containing 28
items and five hand-written bidder profiles. Retrieval-augmented prompting is
compared with full-catalogue prompting across multiple retrieval budgets.

1. **A small retrieval budget substantially improves the 0.6B model.**

   The strongest result for `qwen3:0.6b` occurs at \(k=5\). The model is shown
   only five of the 28 catalogue items, corresponding to 17.9% of the complete
   catalogue. Despite this restriction, the retrieved set preserves 93.7% of
   the maximum bidder-value ceiling.

   At \(k=5\), allocation efficiency increases from 10.6% under full
   relevance-ranked prompting to 47.6% under retrieval-augmented prompting.
   The accepted-action rate increases from 20.0% to 93.3%, while prompt-token
   usage is reduced by 62.1%.

2. **Retrieval performance is non-monotonic in the context budget.**

   Increasing the number of retrieved items does not consistently improve
   downstream bidding. For the 0.6B model, performance is strongest at
   \(k=5\), but collapses at \(k=8\) and \(k=12\), despite the corresponding
   retrieved contexts preserving approximately 98% and 100% of the available
   bidder-value ceiling.

   This indicates that retrieval quality alone is insufficient. Very small
   language models may perform best when the retrieved context is both
   economically informative and tightly constrained.

3. **The 1.7B model also achieves its strongest trade-off near \(k=5\).**

   For `qwen3:1.7b`, a top-five retrieval budget retains 91.6% of the
   allocation efficiency achieved under full relevance-ranked prompting while
   reducing prompt-token usage by 62.1%. The generated bids retain 105.0% of
   the bidder value selected under the full-ranked condition.

   Increasing the budget from \(k=5\) to \(k=8\) improves the theoretical
   retrieval ceiling from 93.7% to 98.0%, but reduces allocation-efficiency
   retention from 91.6% to 67.9%. This provides further evidence that exposing
   a small language model to more relevant information does not necessarily
   improve its ability to construct effective combinatorial bids.

4. **Retrieval effectiveness depends on model capacity.**

   The results suggest a model-capacity threshold. The 0.6B model requires a
   narrowly constrained context to produce reliable bids, while the 1.7B model
   remains functional over a broader range of retrieval budgets. The Qwen3 8B
   model retains 94.2% of full-ranked allocation efficiency at
   \(k=8\), while using 54.5% fewer prompt tokens.

   These findings support retrieval augmentation as a focus mechanism for
   small language-model bidding proxies, while showing that retrieval cannot
   independently compensate for weak instruction following, abstention, or
   invalid structured-action generation.

The reported experiments use three repeated decoding runs per configuration.
Because the selected generation settings produce largely deterministic
outputs, these repetitions should be interpreted as consistency checks rather
than independent samples from a broad stochastic population.
   rather than an isolated RAG effect.

## Reproducing the results

Assumes the install in [SETUP.md](SETUP.md) is complete and the per-shell
preamble below has been run. Every command is read-only with respect to your
data except the seeding step.

```bash
source .venv/bin/activate
set -a; source .env; set +a
export PYTHONPATH=python
```

**1. Verify the installation (about 1 minute).** Sixteen checks covering the
solver engine, database, ground-truth integrity, both retrievers, the payment
rule and one full mechanism round. Exits non-zero if anything is broken.

```bash
python python/scripts/smoke_test.py
```

**2. Unit tests (about 1 minute).**

```bash
python python/scripts/test_validation.py   # bid validation gate
python python/scripts/test_oracle.py       # oracle vs exhaustive enumeration
python python/scripts/test_payments.py     # VCG, incl. a core-violation case
make diff-test                             # C++ solver == Python, 200 instances
```

**3. Deterministic benchmarks — no LLM required (about 5 minutes).** These
reproduce results 2 and 3 above and need no GPU.

```bash
# Retrieval quality: semantic (BGE) vs lexical, IR metrics
python python/scripts/run_retrieval_bench.py --auction-id 1

# Welfare vs bid expressiveness (M bundles per bidder)
python python/scripts/run_expressiveness.py --auction-id 1

# Synergy-magnitude sensitivity (the robustness check)
python python/scripts/run_robustness.py --mode synergy --auction-id 1
```

**4. Retrieval-budget experiment (requires `ollama serve`).**

The main experiment evaluates the 28-item auction with five hand-written
bidder profiles. Each model is tested using the complete relevance-ranked
catalogue and retrieval budgets of \(k \in \{3,5,8,12\}\).

```bash
mkdir -p results

SUMMARY=results/auction1_28_topk_summary.csv
ACTIONS=results/auction1_28_topk_actions.csv

rm -f "$SUMMARY" "$ACTIONS"

for M in qwen3:0.6b qwen3:1.7b; do
  echo "Running full-ranked baseline for $M"

  OLLAMA_MODEL="$M" \
  python python/scripts/run_llm_sweep.py \
    --auction-id 1 \
    --sizes 28 \
    --top-k 28 \
    --seeds 3 \
    --temperature 0 \
    --conditions full_ranked \
    --csv "$SUMMARY" \
    --dump-actions "$ACTIONS"

  for K in 3 5 8 12; do
    echo "Running $M with top-k=$K"

    OLLAMA_MODEL="$M" \
    python python/scripts/run_llm_sweep.py \
      --auction-id 1 \
      --sizes 28 \
      --top-k "$K" \
      --seeds 3 \
      --temperature 0 \
      --conditions rag \
      --csv "$SUMMARY" \
      --dump-actions "$ACTIONS"
  done
done
```

Validate the generated files:

```bash
python results/check_sweep.py \
  --summary results/auction1_28_topk_summary.csv \
  --actions results/auction1_28_topk_actions.csv
```

Generate the retrieval-budget figures:

```bash
python results/plot_retrieval_budget.py \
  results/auction1_28_topk_06b_summary.csv \
  results/auction1_28_topk_summary.csv \
  --out-dir results/final
```

The checker reports allocation-efficiency retention, selected-value retention,
prompt reduction, retrieval ceiling and accepted-action rate separately for
each retrieval budget.

### Notes on reproducibility

- **Exact numbers will differ.** Ollama's seed does not fully determinise GPU
  generation, so re-runs drift by roughly 5-8 percentage points. The
  *differences between conditions* are what reproduce; absolute levels are not
  stable. Claims in the write-up are stated as gaps for this reason.
- **The oracle, solver and validation gate are fully deterministic.** Step 2
  reproduces bit-for-bit, and `smoke_test.py` asserts the oracle optimum is
  exactly £5552.13 (auction 1) and £5800.00 (auction 2).
- **`results/auction1_28_all_actions.csv` records every bidder-level model
  response** for the retrieval-budget experiment, including the model,
  retrieval budget, seed, bidder, action status, selected item IDs, displayed
  candidate items, validation result, rejection codes, selected value,
  available value ceiling and token usage. These records allow the aggregate
  metrics to be inspected and recomputed without rerunning the language model.

- **Superseded result sets and figures from earlier experimental designs are
  retained under `results/archive_removed/` for record-keeping only.** These
  files should not be used when reproducing or reporting the current
  retrieval-budget results.
  
### Model configuration

The experiments use explicit Ollama model tags rather than the mutable
`latest` alias:

- `qwen3:0.6b`
- `qwen3:1.7b`
- `qwen3:8b`

All reported experiments use temperature zero. The exact model IDs,
quantisation settings and context lengths can be inspected using
`ollama list` and `ollama show <model-tag>`.

## Setup

**Installing from scratch (new machine or new repo): see [SETUP.md](SETUP.md)** —
it covers system packages, Postgres + pgvector, Ollama, the virtualenv, the C++
build, seeding, verification, and every benchmark command end to end.

Once installed, each shell needs:

```bash
source .venv/bin/activate            # or wherever your venv lives
set -a; source .env; set +a          # DATABASE_URL etc.
export PYTHONPATH=python
```

Check the environment and which solver engine is active:

```bash
python python/scripts/check_env.py
```

## Database

```bash
python python/scripts/bootstrap_db.py          # apply sql/*.sql (idempotent)
python python/scripts/seed_demo_data.py        # auction 1: 28-item catalogue
python python/scripts/seed_large_catalogue.py  # auction 2: 200-item catalogue
```

## Other entry points

Not needed to reproduce the headline results (see *Reproducing the results*
above), but useful for inspecting the system:

```bash
# Which solver engine is active, and is everything installed?
python python/scripts/check_env.py

# Iterative mechanism, deterministic or LLM-driven, lexical or semantic retrieval
python python/scripts/run_mechanism_demo.py --auction-id 1 --top-k 5,8,12
python python/scripts/run_mechanism_demo.py --auction-id 1 --proxy llm --mode semantic

# Single-catalogue welfare decomposition with token cost
python python/scripts/run_welfare_analysis.py --auction-id 1 --top-k 8 --seeds 3

# LLM adapter smoke test (needs Ollama)
python python/scripts/test_llm_proxy.py --auction-id 1
```

Each experiment header prints the model and the **winner-determination engine**
so you can confirm the C++ solver is running.

## C++ winner-determination engine

`auction.wdp.solve()` auto-selects a backend, all three proven equivalent by
`make diff-test`:

1. `cpp (pybind11)` — in-process, fastest (needs the module built, below)
2. `cpp (cli)` — the `build/wdp_cli` binary; **default once `make cpp` has run**
3. `python` — the reference solver

Confirm which is active any time with `python python/scripts/check_env.py`.

### Build the CLI backend (no extra dependencies)

```bash
make cpp          # cmake -S cpp -B build && cmake --build build -j
make diff-test    # verify C++ optima == Python on 200 random instances
make bench        # standalone C++ solver benchmark
```

After this, experiments report `engine: cpp (cli)` automatically.

### Build the in-process pybind11 module (optional, removes subprocess overhead)

```bash
sudo apt install python3-dev                       # one-time, needs sudo
pip install pybind11
cmake -S cpp -B build -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j
cp build/auction_core*.so python/                  # put it on PYTHONPATH
```

`check_env.py` should then report `ACTIVE engine: cpp (pybind11)`.

Force the Python reference solver (e.g. to double-check results):

```bash
WDP_ENGINE=python python python/scripts/run_llm_experiment.py --auction-id 2
```

## Notes
- Qwen runs locally via Ollama (`localhost:11434`); embeddings are local BGE.
  Nothing calls a paid API.

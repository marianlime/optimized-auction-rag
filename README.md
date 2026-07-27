# Combinatorial-auction RAG focus testbed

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

1. **Retrieval + multi-bundle (XOR) bidding makes small models economically
   competitive.** On the 200-item catalogue, `qwen3:1.7b` with RAG and 5-bundle
   bidding reaches 66.6% of the perfect-elicitation optimum using 3,946 tokens,
   matching `qwen3:8b` under the same conditions (66.5%) and beating `qwen3:8b`
   with full-context single-bundle bidding (50.6%) at roughly a tenth of the
   elicitation cost. See `results/frontier.png`.

2. **Retrieval lets the smallest model participate at all.** For `qwen3:0.6b` at
   20-28 items, retrieval raises on-profile selection from ~68% to ~84%
   (non-overlapping standard errors) and cuts abstention from 38% to 16% at
   N=28. The benefit disappears at 1.7B and 8B, which never abstain and select
   as well from the full catalogue. See `results/model_scaling.png`.

3. **The single-bundle bidding format, not agent reasoning, causes most of the
   welfare loss** at moderate catalogue sizes, and this is invariant to the
   stipulated synergy magnitudes (46% +/- 2 across synergy scales 0 to 2.0).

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

**4. LLM experiments (about 60 minutes, needs `ollama serve`).** These
reproduce the two figures. Each model runs in its own process and appends to
CSV, so a failure costs one model rather than the batch.

```bash
# Welfare-per-token frontier -> results/xor_results.csv
rm -f results/xor_results.csv
for M in qwen3:0.6b qwen3:1.7b qwen3:latest; do
  for A in 1 2; do
    OLLAMA_MODEL=$M python python/scripts/run_xor_experiment.py \
      --auction-id $A --n-bundles 5 --seeds 3 --csv results/xor_results.csv
  done
done

# Retention sweep -> results/sweep_10seed.csv (+ every individual pick)
rm -f results/sweep_10seed.csv results/sweep_picks.csv
for M in qwen3:0.6b qwen3:1.7b qwen3:latest; do
  OLLAMA_MODEL=$M python python/scripts/run_llm_sweep.py \
    --auction-id 1 --sizes 6,12,20,28 --top-k 8 --seeds 10 \
    --csv results/sweep_10seed.csv --dump-picks results/sweep_picks.csv
done
```

**5. Regenerate the figures from the CSVs.**

```bash
python results/plot_frontier.py         # -> results/frontier.png/.svg
python results/plot_model_scaling.py    # -> results/model_scaling.png/.svg
```

### Notes on reproducibility

- **Exact numbers will differ.** Ollama's seed does not fully determinise GPU
  generation, so re-runs drift by roughly 5-8 percentage points. The
  *differences between conditions* are what reproduce; absolute levels are not
  stable. Claims in the write-up are stated as gaps for this reason.
- **The oracle, solver and validation gate are fully deterministic.** Step 2
  reproduces bit-for-bit, and `smoke_test.py` asserts the oracle optimum is
  exactly £5552.13 (auction 1) and £5800.00 (auction 2).
- **`results/sweep_picks.csv` records every individual pick** (model, catalogue
  size, condition, seed, bidder, item, true relevance, in-window flag), so
  retention metrics can be recomputed under a different definition without
  re-running any model.
- Superseded result sets from earlier design iterations are kept under
  `results/pre_enrichment/`, `results/obfuscated_profiles/` and
  `results/superseded_metric/`.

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

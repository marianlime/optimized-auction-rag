# Setup from zero

Every command needed to take a fresh machine (or a fresh clone in a new repo)
to reproducing all benchmarks and figures. Written for Ubuntu / WSL2; adapt
package names for other distros.

Nothing here calls a paid API — Qwen runs locally via Ollama and embeddings are
local BGE. Costs are disk, RAM and time only.

---

## 1. System prerequisites

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl \
                    python3 python3-venv python3-dev \
                    postgresql postgresql-contrib
```

`python3-dev` is only needed for the optional in-process C++ bindings; the C++
solver itself runs without it.

### pgvector (Postgres extension)

```bash
sudo apt install -y postgresql-16-pgvector    # match your Postgres major version
# check with: psql --version
```

If no package exists for your version, build it:

```bash
git clone --branch v0.7.0 https://github.com/pgvector/pgvector.git /tmp/pgvector
cd /tmp/pgvector && make && sudo make install
```

### Ollama (runs Qwen locally)

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &          # leave running; listens on localhost:11434
```

---

## 2. Database

Create the role and database (must match what you put in `.env`):

```bash
sudo -u postgres psql -c "CREATE USER auction WITH PASSWORD 'CHANGEME';"
sudo -u postgres psql -c "CREATE DATABASE auction OWNER auction;"
sudo -u postgres psql -d auction -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

Verify it is up:

```bash
pg_isready
```

---

## 3. Clone, virtualenv, dependencies

```bash
git clone <your-repo-url> auction && cd auction
python3 -m venv .venv
source .venv/bin/activate

# CPU torch FIRST (avoids pulling multi-GB CUDA wheels)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r python/requirements.txt
```

---

## 4. Configuration

```bash
cp .env.example .env
# edit .env: set DATABASE_URL / PGPASSWORD to the password used in step 2
```

Every command below assumes this per-shell preamble:

```bash
source .venv/bin/activate
set -a; source .env; set +a
export PYTHONPATH=python
```

---

## 5. Pull the models

```bash
ollama pull qwen3:0.6b     # ~0.5 GB
ollama pull qwen3:1.7b     # ~1.4 GB
ollama pull qwen3          # 8B, ~5.2 GB
ollama list                # confirm all three
```

The BGE embedding model (~130 MB) downloads automatically on first use.

---

## 6. Build the C++ solver

```bash
make cpp          # builds build/wdp_cli + the static library
make diff-test    # verifies C++ optima == Python reference on 200 instances
```

After this the pipeline automatically uses the C++ engine (`cpp (cli)`).

Optional — in-process pybind11 module (removes ~2.6 ms/solve subprocess
overhead; requires `python3-dev` from step 1):

```bash
cmake -S cpp -B build -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j
cp build/auction_core*.so python/
```

---

## 7. Create the schema and seed the catalogues

```bash
python python/scripts/bootstrap_db.py          # applies sql/*.sql (idempotent)
python python/scripts/seed_demo_data.py        # auction 1: 28-item catalogue
python python/scripts/seed_large_catalogue.py  # auction 2: 200-item catalogue
```

---

## 8. Verify everything works

```bash
python python/scripts/check_env.py        # engine + package status
python python/scripts/test_validation.py  # bid validation gate
python python/scripts/test_oracle.py      # oracle vs exhaustive enumeration
python python/scripts/test_llm_proxy.py --auction-id 2   # LLM adapter (needs Ollama)
```

`check_env.py` should report `ACTIVE engine: cpp (cli)` (or `cpp (pybind11)`).
If it says `python`, step 6 did not complete.

---

## 9. Run the benchmarks

Approximate runtimes on a GPU-backed Ollama; CPU-only will be slower.

```bash
# (a) Retrieval quality: semantic (BGE) vs keyword, IR metrics       ~1 min
python python/scripts/run_retrieval_bench.py --auction-id 2

# (b) Bid expressiveness: welfare vs M bundles/bidder (no LLM)      ~2 min
python python/scripts/run_expressiveness.py --auction-id 1
python python/scripts/run_expressiveness.py --auction-id 2 --m-values 1,2,3,5,10,20,50

# (c) Welfare decomposition + token cost                            ~5 min
OLLAMA_MODEL=qwen3 python python/scripts/run_welfare_analysis.py --auction-id 1 --top-k 8 --seeds 3
OLLAMA_MODEL=qwen3 python python/scripts/run_welfare_analysis.py --auction-id 2 --top-k 8 --seeds 3

# (d) Iterative mechanism demo (deterministic or Qwen)              ~1-3 min
python python/scripts/run_mechanism_demo.py --auction-id 1 --top-k 5,8,12
python python/scripts/run_mechanism_demo.py --auction-id 1 --top-k 5,8,12 --proxy llm --mode semantic
```

### Main retrieval-budget experiment

The principal experiment uses Auction 1, containing 28 catalogue items and
five hand-written bidder profiles. The full relevance-ranked catalogue is used
as the baseline, followed by independent RAG evaluations at
\(k \in \{3,5,8,12\}\).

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

Validate the outputs:

```bash
python results/check_sweep.py \
  --summary results/auction1_28_topk_summary.csv \
  --actions results/auction1_28_topk_actions.csv
```

### Model-capacity comparison

The second experiment compares the three explicit Qwen3 model sizes at a
empirically selected retrieval budget of k=5

```bash
SUMMARY=results/auction1_28_models_summary.csv
ACTIONS=results/auction1_28_models_actions.csv

rm -f "$SUMMARY" "$ACTIONS"

for M in qwen3:0.6b qwen3:1.7b qwen3:8b; do
  echo "Running model-capacity comparison for $M"

  OLLAMA_MODEL="$M" \
  python python/scripts/run_llm_sweep.py \
    --auction-id 1 \
    --sizes 28 \
    --top-k 5 \
    --seeds 3 \
    --temperature 0 \
    --conditions full_original,full_ranked,rag \
    --csv "$SUMMARY" \
    --dump-actions "$ACTIONS"
done
```

Validate the outputs:

```bash
python results/check_sweep.py \
  --summary results/auction1_28_models_summary.csv \
  --actions results/auction1_28_models_actions.csv
```

### XOR multi-bundle experiment

```bash
rm -f results/xor_results.csv

for M in qwen3:0.6b qwen3:1.7b qwen3:8b; do
  for A in 1 2; do
    echo "Running model=$M auction=$A"

    OLLAMA_MODEL="$M" \
    python python/scripts/run_xor_experiment.py \
      --auction-id "$A" \
      --n-bundles 5 \
      --seeds 3 \
      --csv results/xor_results.csv
  done
done
```


---

## 10. Regenerate the figures

Create the output directory:

```bash
mkdir -p results/final
```

### Retrieval-budget figures

The main dissertation figures are generated from the corrected 28-item
retrieval-budget experiments for Qwen3 0.6B and Qwen3 1.7B:

```bash
python results/plot_retrieval_budget.py \
  results/auction1_28_topk_06b_summary.csv \
  results/auction1_28_topk_summary.csv \
  --out-dir results/final
```

This creates:

```text
results/final/retrieval_budget_efficiency.pdf
results/final/retrieval_budget_efficiency.png
results/final/retrieval_budget_context.pdf
results/final/retrieval_budget_context.png
```

The PDF versions should be used in the dissertation because they preserve
vector-quality text and lines.

### Welfare-token frontier

Regenerate the exploratory XOR welfare-token frontier using:

```bash
python results/plot_frontier.py
```

The older model-scaling figure based on the superseded pick-level metric is
archived under `results/archive_removed/` and should not be used in the
dissertation.
---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `check_env.py` says engine `python` | run `make cpp`; check `build/wdp_cli` exists |
| `Ollama request failed ... is ollama serve up?` | start `ollama serve`; confirm `curl localhost:11434/api/tags` |
| All bidders return identical bundles | context truncation — ensure `num_ctx` is set (it is, at 16384, in `call_ollama_chat`) |
| `CREATE EXTENSION vector` fails | pgvector not installed server-side — see step 1 |
| `RemoteDisconnected` mid-sweep | already retried 3× automatically; if persistent, lower `--seeds` or restart Ollama |
| torch install is huge / slow | you skipped the CPU index URL in step 3 |

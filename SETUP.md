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

### The two headline experiments

**Focus-decay / retention sweep** (produces `results/sweep_10seed.csv`, ~30–40 min):

```bash
rm -f results/sweep_10seed.csv
for M in qwen3:0.6b qwen3:1.7b qwen3:latest; do
  OLLAMA_MODEL=$M python python/scripts/run_llm_sweep.py \
    --auction-id 1 --sizes 6,12,20,28 --top-k 8 --seeds 10 \
    --csv results/sweep_10seed.csv
done
```

**XOR (multi-bundle) bidding matrix** (produces `results/xor_results.csv`, ~40 min):

```bash
rm -f results/xor_results.csv
for M in qwen3:0.6b qwen3:1.7b qwen3:latest; do
  for A in 1 2; do
    echo "### model=$M auction=$A"
    OLLAMA_MODEL=$M python python/scripts/run_xor_experiment.py \
      --auction-id $A --n-bundles 5 --seeds 3 \
      --csv results/xor_results.csv
  done
done
```

---

## 10. Regenerate the figures

```bash
python results/plot_model_scaling.py    # -> results/model_scaling.png/.svg
python results/plot_frontier.py         # -> results/frontier.png/.svg
```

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

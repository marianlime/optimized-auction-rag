# Final reported results

This directory contains the figures and validated result data intended for the
dissertation.

## Main retrieval-budget experiment

- `data/auction1_28_topk_06b_summary.csv`
- `data/auction1_28_topk_06b_actions.csv`
- `data/auction1_28_topk_summary.csv`
- `data/auction1_28_topk_actions.csv`

These files contain the 28-item retrieval-budget experiments at
\(k \in \{3,5,8,12\}\) for Qwen3 0.6B and Qwen3 1.7B.

## Model-capacity comparison

- `data/auction1_28_large_model_summary.csv`
- `data/auction1_28_large_model_actions.csv`

These files contain the reproducible Qwen3 8B experiment using the explicit
model tag rather than `qwen3:latest`.

## Figures

- `model_capacity_efficiency.pdf`
- `model_capacity_efficiency.png`
- `retrieval_budget_efficiency.pdf`
- `retrieval_budget_efficiency.png`
- `retrieval_budget_context.pdf`
- `retrieval_budget_context.png`

Only files in this directory should be treated as final dissertation evidence.
Earlier experimental outputs are retained under `results/archive_removed/`.

# ATOM Alphas

Standalone **Single-Dataset (`ATOM`) Regular Alpha** research studio for WorldQuant BRAIN across all regions.

## Key Capabilities

- **Strict ATOM Gate (`verdict`)**: Rejects `QUICK` mode, rejects multi-dataset expressions, rejects `FAIL`/`ERROR`, and refuses any metric `WARNING` (`LOW_SHARPE`, `LOW_FITNESS`, `LOW_2Y_SHARPE`, `LOW_SUB_UNIVERSE_SHARPE`, `CONCENTRATED_WEIGHT`, turnover, or regional failures) so only genuine all-`PASS` Alphas count as submittable.
- **Single-Dataset Enforcement Across All Labs & Tools**: Enforces 1-dataset expressions in **ATOM AI Lab**, **LLM Remix Lab**, **Search Lab**, **Template Lab**, **Evolution Lab**, **Correlation Breaker**, **Fields Sampler**, and **Paste Alphas**, while blocking `SuperAlpha` tasks.
- **2-Year Sharpe & Multi-Field Synthesis**: Penalizes `LOW_2Y_SHARPE < 1.58` shortfalls in Optuna TPE, displays `2y` and exact metric gaps in LLM memory, polishes near-misses across tighter universes/decays/neutralizations, and synthesizes 2-field same-dataset combinations inside **Search Lab** (`enqueue_search_polish`).
- **ATOM Daily Hunter (`labs/atom_hunter.py`)**: Ranks top datasets per region/delay using catalog quality + Vault traction and seeds targeted near-miss rescue batches on `/api/today/run` and `/api/today/atom-hunt`.
- **Isolated Storage & Safe Self-Launch**: Stores all local SQLite/DuckDB data in `~/.atom-alphas` (`127.0.0.1:8010`), imports credentials/LLM keys read-only on first boot, and opens in Chrome via `run_atom_alphas.py`.

## Running Locally

```powershell
python run_atom_alphas.py
```

## Verification

```powershell
python -m unittest discover -s tests -p test_atom_edition.py -v
```

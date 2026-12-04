# Guide for coding agents

Implements the numerical verification of "Joint Exclusivity" (Nawaf Mohammed, arXiv:2604.17490), 14 experiments, all synthetic.

## Layout
- `src/` flat library modules; `src/config.py` = all parameters (UPPER_CASE, commented, grouped by experiment).
- `data/generate_synthetic.py` = every sampler; there is no market-data loader (no experiment uses market data).
- `exp/exp_N.py` = experiment N, `run(n_paths=None) -> DataFrame`, writes `results/exp_N_metrics.csv` (+ figures).
- `tests/` = pytest; `tests/conftest.py` redirects `config.RESULTS_DIR` to a temp dir so tests never overwrite `results/`.
- `results/` = aggregate metric tables and PNG figures only; `results/RESULTS.md` = findings.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -q` (equivalently `python -m pytest -m "not market_data"`; there are no market-data tests)
- Experiment: `python -m exp.exp_N` (full configuration: 10^6 paths); all: `./reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; samplers only in `data/`; no `sys.path` edits.
- Never write simulated paths or any date/bar-indexed series to the repo; only aggregate rows and static figures.
- After a rerun the experiment commands overwrite `results/`; numbers and verdicts in `results/RESULTS.md` must be re-checked against the new files and updated by hand.
- No API keys are needed.

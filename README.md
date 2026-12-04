# Replication: Joint Exclusivity

Paper: **Joint Exclusivity**, Nawaf Mohammed, arXiv:2604.17490 (math.ST), 2026 — https://arxiv.org/abs/2604.17490

The paper introduces joint exclusivity (JE) of non-negative random vectors (never all components positive at once) as a relaxation of mutual exclusivity. It gives the existence criterion `tau = sum_i Fbar_i(0) <= n-1`, the wrap-around (clock) construction, inclusion-exclusion identities, canonical and generalised JE families, the m-exclusivity hierarchy, exclusion-graph admissibility, tail-exclusivity and worst/best-case stop-loss and TVaR results. This repository verifies these results numerically (Monte Carlo with 10^6 paths and exact formulas / quadrature / linear programmes) in fourteen experiments. All experiments are fully synthetic; no market data is used.

## Layout

- `src/` – library modules (wrap-around construction, pattern polytopes, inclusion-exclusion, canonical and distorted JE, risk measures, super-risk construction, worst-case TVaR programme, reporting); `src/config.py` holds all parameters.
- `data/generate_synthetic.py` – synthetic samplers used by the experiments.
- `exp/exp_1.py … exp_14.py` – one script per experiment.
- `tests/` – pytest suite.
- `results/` – aggregate metric tables (`exp_N_metrics.csv`, `exp_12_table3.csv`), static figures, and `RESULTS.md` (comparison to the paper, deviations, items not reproduced).

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q                  # all tests (about 15 s)
python -m exp.exp_1                  # one experiment, 10^6 paths; N = 1..14
./reproduce.sh                       # tests + all experiments (about 2 minutes)
```

The experiments overwrite the files in `results/`. Experiment titles:

| exp | content (paper reference) |
|---|---|
| 1 | Wrap-around construction, existence criterion, claim-count minimality (Lemma 3.1, Thm 3.2) |
| 2 | Inclusion-exclusion identities: CDF, CF, LST, tails, stop-loss (Thm 2.3, Prop 2.4, Cor 2.5) |
| 3 | Seasonal covers on a circular calendar (Example 2.9) |
| 4 | Canonical JE, face copulas, correlation profiles (Def. 3.3, Example 3.10) |
| 5 | Generalised JE with distorted severities, capacities, distortion risk measures (Def. 3.11, Thm 3.12, Examples 3.14, B.2, Prop 4.14) |
| 6 | m-exclusivity hierarchy (Def. 3.15, Thm 3.16, Prop 3.17, eq. 4.3) |
| 7 | Laminar multi-peril programme (Cor 3.23, Example 3.24, Prop 3.26) |
| 8 | Exclusion graphs and stable-set polytope (Thm 3.22, Example 3.25) |
| 9 | Exclusivity above VaR thresholds (Props 4.1, 4.2, Examples 4.4, 4.5) |
| 10 | Safest / most dangerous dependence, exchangeable severities, Table 2 first block (Thm 4.7, Example 4.11) |
| 11 | Most dangerous m-exclusive structure over the Fréchet class, Table 2 second block, Example B.3 (Thm 4.9, Cor 4.10) |
| 12 | Worst-case TVaR under a cap on simultaneous exceedances, Table 3 (Thm 4.12, Examples 4.4, 4.5, 4.13) |
| 13 | Joint mixability at the JE boundary (Prop 4.15) |
| 14 | Failure of convex-order extrema under heterogeneous severities (Example B.1) |

Monte Carlo size and seeds are in `src/config.py` (`N_PATHS`, `SEED`). The paper does not specify them. Every experiment accepts `run(n_paths=...)`; the full configuration is the default.

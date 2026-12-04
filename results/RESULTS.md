# Results: replication of "Joint Exclusivity"

Paper: *Joint Exclusivity*, Nawaf Mohammed, arXiv:2604.17490 (math.ST), 2026 — https://arxiv.org/abs/2604.17490

All experiments are synthetic and use the paper's own parameters. Monte Carlo runs use 10^6 paths (`src/config.py`, `N_PATHS`); exact values come from closed forms, quadrature or linear programmes. Every number below is taken from the files `results/exp_N_metrics.csv` (and `results/exp_12_table3.csv`) written by the final run (`./reproduce.sh`, about 90 s in total for the experiments). Each CSV row has columns `metric, value, target, tolerance, passed`; `target` is the paper's (or the exact analytic) value, `tolerance` is the rounding of the quoted decimals for paper numbers and about four standard errors for Monte Carlo quantities. Verdict rule: *reproduced* if within the tolerance (rounding of the paper's value or Monte Carlo error) and the qualitative statement holds.

## Summary of checks per experiment

| exp | checks passed / checked | verdict |
|---|---|---|
| 1 | 101 / 101 | reproduced |
| 2 | 132 / 132 | reproduced |
| 3 | 136 / 136 | reproduced |
| 4 | 178 / 178 | reproduced |
| 5 | 140 / 140 | reproduced |
| 6 | 161 / 161 | reproduced |
| 7 | 82 / 82 | reproduced |
| 8 | 48 / 48 | reproduced |
| 9 | 42 / 42 | reproduced |
| 10 | 33 / 33 | reproduced |
| 11 | 95 / 95 | reproduced |
| 12 | 122 / 122 | reproduced |
| 13 | 42 / 42 | reproduced |
| 14 | 122 / 122 | reproduced |

Rows without a pass flag (for example exact reference values such as the co-monotone count variances, or the quoted upper end 9.16 of the Example 4.4 interval) are informational.

## Wrap-around construction, existence criterion, claim-count minimality (Lemma 3.1, Theorem 3.2) — exp_1

Parameter sets of the paper: n=3, q=(0.5,0.7,0.3); n=4, q=0.4; n=10, q=0.15; boundary n=3, q=2/3; inadmissible n=3, q=0.9. Results (`exp_1_metrics.csv`): arcs have Lebesgue measure q_i; marginals pass KS tests; kappa* is two-point on {floor(tau), ceil(tau)}; for tau=1.5, P(kappa*=1)=0.5002, P(kappa*=2)=0.4998, Var(kappa*)=0.2500 (exact 0.25), below the variances under independent and co-monotone indicators; for tau=1.6, Var=0.2398 (exact 0.24); at the boundary tau=2 the count equals 2 with probability one and exactly one component vanishes with P(A=N\{k})=F_k(0); for tau=2.7>2 the event {min X*>0} has positive probability. Convex functions k², exp(k), (k-2)+ are smallest under the wrap-around vector. Verdict: reproduced.

## Inclusion-exclusion identities (Theorem 2.3, Proposition 2.4, Corollary 2.5) — exp_2

n=3, q=(0.5,0.6,0.4). For the JE vector, the identities (2.4), CDF (2.5), CF, LST (2.6), the single-point LST test at s=(1,1,1), the approach of the right-hand side of (2.7) to (-1)^n P(min X>0), and the aggregate tail, LST and stop-loss identities (Corollary 2.5(c)) hold within Monte Carlo error (relative errors below 1e-2). For the independent control the gaps equal E[Δg 1{min X>0}] to machine precision (rows `control: … |gap - E[Delta g 1{min>0}]|`). The signed measure ν of Corollary 2.5(b) has total mass 1 and non-negative cells for consistent margins and develops negative cells after one bivariate margin is mixed with independence (rows `extension: …`). Verdict: reproduced.

## Seasonal covers on a circular calendar (Example 2.9) — exp_3

Pattern probabilities 2/3 (single), 1/3 (pairs), 0 for the triple; |A|=2 a.s. Cov(X_i,X_j)=(E Y)²(3CV²-1)/9: 0.2222 for Exp(1) (sample 0.2219), −0.1111 for Y=1, with sign change at CV=1/√3; S matches Gamma(2,1) (KS); Σ_pairs Π_{X_i+X_j}(d) − Σ_i Π_{X_i}(d) equals (d+2)e^{−d}; coverage counts lie in {floor Σw, ceil Σw} and JE holds exactly when Σw ≤ n−1. Verdict: reproduced.

## Canonical joint exclusivity (Definition 3.3, Example 3.10) — exp_4

λ ∈ {1/3, 0.35, 0.4, 0.45, 1/2}. Pattern frequencies match the weights; origin mass 1.5λ−0.5 vanishes at λ=1/3 and axes mass vanishes at λ=1/2. Pearson correlations are linear in λ: at λ=1/3 (−0.2003, −0.0669, −0.3323) versus the paper's (−1/5, −1/15, −1/3); at λ=1/2 (0.0014, 0.1998, −0.1993) versus (0, 1/5, −1/5). CDF of Corollary 3.6 matches the empirical CDF; X_1=X_3 on face {1,3}, X_2+X_3=1 on {2,3}; the frequency-severity contradiction (E[Y_1Y_2]=1/6 versus required 1/4) is exhibited. Verdict: reproduced.

## Generalised JE with distorted face severities (Definition 3.11, Theorem 3.12, Examples 3.14, B.2, Proposition 4.14) — exp_5

Capacities by the grid scan (3.14) and by the likelihood-ratio formula (Proposition 4.14) agree: 3/8 (linear truncation), 1/2 (canonical), Fbar(0)/γ for γ>1 (e.g. 0.4546 vs 0.4545 at γ=1.1; the scan is a grid estimate that approaches the value from above), and decreasing to 0 for γ<1 as the grid refines. The admissibility condition (3.18) holds in the linear case (1/2 ≤ min{9/16, 3/4}) and the two equivalent inequalities (1.875 ≤ 2, 0.75 ≤ 1) hold. The simulated G-JE vector has correct marginals, joint losses below 3/4, losses in [3/4,1] only on the semi-axes, and tail mutual exclusivity at α=7/8. The admissible region in (τ, γ) shrinks from n−1 to 1; distortion-risk identities of Proposition 4.14 hold. Verdict: reproduced.

## m-exclusivity hierarchy (Definition 3.15, Theorem 3.16, Proposition 3.17, eq. 4.3) — exp_6

n=4, q=0.45 (τ=1.8): m=2 inadmissible, m=3,4 admissible. Var(κ*)=0.16 (exact); Var(κ#)=0.36 (m=3) and 2.16 (m=4) with empirical values 0.3599 and 2.1600; all random competitor laws have Var(|A|) between the bounds, E f(κ*) ≤ E f(|A|) ≤ E f(κ#) for f ∈ {k², exp k, (k−2)+, k(k−1)/2}; expected joint pairs lie in the stated bounds; the identity (4.3) matches Monte Carlo; the third-moment formula holds under 3-exclusivity. Note: the task text quotes the upper variance bound for m=4 as 1.08, while the exact formula τ(m−1−τ) gives 1.8·1.2=2.16, which is the value used and verified. Verdict: reproduced (upper bound for m=4 differs from the quoted figure, see Deviations).

## Laminar multi-peril programme (Corollary 3.23, Example 3.24, Proposition 3.26) — exp_7

Admissibility (3.23) holds (site sums 0.7, 0.7, 0.6 ≤ 1; τ=2 ≤ 2); the wrap-around vector claims exactly twice per period, always at different sites; pattern frequencies vanish off K; χ_K equals 1 on the 12 cross-site pairs, −3 on singletons, 7 on the empty set, 0 on same-site pairs. Site {1,2} count variance: 0.2100 (wrap-around), 0.4500 (independent), 0.8100 (co-monotone), as in the paper. The stop-loss identity Π_S(d)=Σ_pairs − 3Σ_i holds within Monte Carlo error for two different K-exclusive vectors; the LP confirms q ∈ Q(K) with a basic solution charging at most 7 patterns. Verdict: reproduced.

## Exclusion graphs and the stable-set polytope (Theorem 3.22, Example 3.25) — exp_8

C5: 11 stable sets (1+5+5), maximum size 2, h_K(1)=2. For q=1/2 every edge inequality holds with equality, the pattern LP is infeasible and w=1 separates (τ=2.5 > 2). For q=2/5 the law p_{i,i+2}=1/5 is balanced; simulation gives exactly two non-adjacent claims per period. The 4-vertex example has a one-point polytope p_{4}=p_{123}=1/2 with |A| ∈ {1,3} and mean 2. Clique inequalities suffice for the perfect-graph cases tested. Verdict: reproduced.

## Exclusivity above VaR thresholds (Propositions 4.1, 4.2, Examples 4.4, 4.5) — exp_9

| quantity | paper | this run |
|---|---|---|
| Ex 4.4 TME TVaR_0.99 (= log 150 + 1) | 6.01 | 6.0106 (MC 5.9997) |
| Ex 4.4 independence TVaR_0.99 | 7.73 | 7.7331 |
| Ex 4.4 co-monotone TVaR_0.99 | 14.74 | 14.7361 |
| Ex 4.5 Spearman ρ | 0.618 | 0.6180 (exact), 0.6186 (MC) |
| Ex 4.5 Pearson | 0.21 | 0.2109 |
| Ex 4.5 TVaR_0.99 constructed | 9.01 | 9.0064 (exact), 9.0067 (MC) |
| Ex 4.5 independence TVaR_0.99 | 9.64 | 9.6386 |
| Ex 4.5 co-monotone TVaR_0.99 | 16.82 | 16.8155 |
| P(≥2 units severe), independence | 2.8% | 0.0280 |

TME and tail-2-exclusivity conditions hold (0.7 ≤ 1, 0.3 ≤ 1); P(X_i>l, X_j>l)=0 in the constructions; monotone transforms (√x, e^x−1) preserve exclusivity above the transformed level and leave Spearman unchanged. Verdict: reproduced.

## Safest and most dangerous dependence, exchangeable severities, Table 2 first block (Theorem 4.7, Example 4.11) — exp_10

| structure | Var paper | Var run | TVaR_0.99 paper | TVaR_0.99 run |
|---|---|---|---|---|
| wrap-around S* | 1.75 | 1.7500 | 7.12 | 7.1154 |
| independent | 2.78 | 2.7750 | 8.55 | 8.5541 |
| most dangerous 3-exclusive | 2.25 | 2.2500 | 7.44 | 7.4431 |
| most dangerous JE | 12.75 | 12.7500 | 15.93 | 15.9292 |
| co-monotone | 14.25 | 14.2500 | 17.05 | 17.0502 |

The wrap-around TVaR improvement over independence is 0.1682 (paper ≈ 0.167). The bounds (4.5) hold for all random 3-exclusive pattern laws, with equality at d=0 and attained by the two-point law. Verdict: reproduced.

## Most dangerous m-exclusive structure over the Fréchet class (Theorem 4.9, Corollary 4.10, Examples 4.11, B.3) — exp_11

| quantity | paper | this run |
|---|---|---|
| n=10, m=3: TVaR_0.99 / Var | 10.64 / 3.75 | 10.6350 / 3.7500 |
| n=10, m=10: TVaR_0.99 / Var | 34.32 / 24.75 | 34.3207 / 24.7500 |
| n=10 co-monotone TVaR_0.99 / Var | 37.08 / 27.75 | 37.0805 / 27.7500 |
| B.3, c=2 (r=1, t=0.85) TVaR_0.99 | 11.00 | 10.9965 |
| B.3, c=3 (r=1, t=0.425) TVaR_0.99 | 15.05 | 15.0529 |
| B.3 co-monotone TVaR_0.99 | 18.51 | 18.5062 |

Arcs of lengths q_j/t cover each point exactly c−r times; marginals and exclusivity hold in simulation; competitor stop-loss curves lie below Π_{S#}(d) with equal means. Verdict: reproduced.

## Worst-case TVaR under a cap on simultaneous exceedances (Theorem 4.12, Examples 4.4, 4.5, 4.13, Table 3) — exp_12

| c | total paper | total run | excess paper | excess run |
|---|---|---|---|---|
| 5 | 28.03 | 28.0259 | 16.51 | 16.5129 |
| 4 | 25.61 | 25.6059 | 14.10 | 14.1029 |
| 3 | 22.91 | 22.9137 | 11.44 | 11.4402 |
| 2 | 19.86 | 19.8624 | 8.44 | 8.4378 |
| 1 | 16.27 | 16.2691 | 4.91 | 4.9120 |

Independence: 13.00 (run 13.0005) total, 5.62 (run 5.6168) excess. Successive differences 2.4199, 2.6922, 3.0513, 3.5934 increase as the cap tightens (paper 2.42, 2.69/2.70, 3.05, 3.59); c=1 closes 0.7825 of the co-monotone–independence gap (paper 78%). Example 4.4: W_1=9.1643, W_2=12.2279, W_3=14.7361 (paper 9.16, 12.23, 14.74). Example 4.5: W_1=11.2437 (paper 11.24). Water-filling and the convex programme (cvxpy) agree; marginal gains equalise across interior coordinates. Verdict: reproduced.

## Joint mixability at the JE boundary (Proposition 4.15) — exp_13

With F=(1/3)δ_0+(2/3)U(0,1): patterns {12},{13},{23} each 1/3 (unique at the boundary, confirmed by LP), |A|=2 a.s., S=1 identically (Var 0), indicator sum 2 identically, marginals pass KS, the centring map Φ and Φ^{-1} are mutual inverses between {min x=0} and the zero-sum hyperplane. Frequency-severity contrast: Var(T_2)=1/6 exactly (sample 0.1668). Verdict: reproduced.

## Failure of convex-order extrema under heterogeneous severities (Example B.1) — exp_14

Γ values match the paper exactly (Γ_12(1)=1, Γ_13(1)=Γ_23(1)=3/4, Γ_12(7/4)=1/4, Γ_13(7/4)=Γ_23(7/4)=1/2; case 2: Γ_ij(1)=1, Γ_12(5/2)=Γ_13(5/2)=1/2, Γ_23(5/2)=3/2). The optimal sets at the two retentions are disjoint in both cases (no minimum / no maximum in convex order); the optimal vertex switches at d=1.5 (case 1) and d=2.0 (case 2). The pair-weight polytope equals the projection of the full pattern-law polytope. The premium decomposition matches Monte Carlo. Verdict: reproduced.

## Deviations from the paper

- Monte Carlo sizes, seeds, grids, tolerances and the competitor structures (random pattern laws from the polytope, independent and co-monotone indicators) are not specified in the paper; they are choices in `src/config.py`. Convex-order claims are verified against these finite families of competitors.
- Kolmogorov–Smirnov checks over several lines use a Bonferroni-adjusted threshold (0.01 divided by the number of lines).
- Monte Carlo stop-loss comparisons are restricted to retentions with enough exceedances (`EXP10_D_MC_MAX`, `EXP11_PI_MIN`); the exact curves are compared on the full grid.
- Exp 2: the paper does not give a family of consistent (n−1)-margins; the extension criterion is tested on the margins of the simulated JE vector and on a perturbation mixing one bivariate margin with independence.
- Exp 4/5: the closed-form CDF is transcribed from Corollary 3.6 and Remark 3.13(3); the paper gives no numerical algorithm. Capacities for power distortions with γ<1 are shown to decrease to 0 along refining grids (the value 0 is a limit); with γ>1 the grid scan is an upper bound that converges to Fbar(0)/γ.
- Exp 6: the upper variance bound τ(m−1−τ) for τ=1.8, m=4 evaluates to 2.16 (verified exactly and empirically), not the 1.08 quoted in the experiment text; the formula is the paper's.
- Exp 9: the sub-threshold law on the neutral event of the Example 4.4 TME construction is independent truncated exponentials (the paper only requires components below their levels). The upper end 9.16 of the TVaR interval is checked in exp_12 (W_1=9.1643), not in exp_9.
- Exp 12: the independence benchmarks (13.00, 5.62, 7.73) are computed exactly as Gamma / compound-binomial mixtures; the paper does not state its method. The paper's 2.69/2.70 difference corresponds to 2.6922 exactly.
- Exp 13: the counter-monotone face coupling uses the fixed orientation (V, 1−V), equal in law to a random orientation.
- Data: the paper's examples are analytical and synthetic; no market data source is used.

## Not reproduced

Nothing to report: every selected experiment was run in its full configuration and all checks passed.

"""Parameters of all experiments (module-level variables; meaning, unit and source in the trailing comments)."""

import numpy as np

# ----------------------------------------------------------------------------- common
SEED = 20240607  # random seed of every experiment (not specified in the paper)
N_PATHS = 1_000_000  # Monte Carlo paths per configuration (not specified in the paper)
KS_ALPHA = 0.01  # a marginal check passes when the KS p-value exceeds this level (not specified in the paper)
RESULTS_DIR = "results"  # output directory of aggregate tables and static figures
TVAR_LEVEL = 0.99  # TVaR confidence level (Sections 4.1-4.2, Tables 2-3)

# ----------------------------------------------------------------------------- exp_1 (Lemma 3.1, Theorem 3.2)
EXP1_CONFIGS = {  # name -> claim probabilities q_i = Fbar_i(0) (Section 3.1; the families are not prescribed)
    "n3_tau1.5": [0.5, 0.7, 0.3],
    "n4_tau1.6": [0.4, 0.4, 0.4, 0.4],
    "n10_tau1.5": [0.15] * 10,
    "boundary_n3_tau2": [2 / 3, 2 / 3, 2 / 3],
    "inadmissible_n3_tau2.7": [0.9, 0.9, 0.9],
}
EXP1_CONVEX_FUNCTIONS = ("k^2", "exp(k)", "(k-2)+")  # convex test functions of the claim count
EXP1_X_GRID = np.linspace(0.0, 4.0, 41)  # points x >= 0 for the marginal survival comparison

# ----------------------------------------------------------------------------- exp_2 (Theorem 2.3, Prop. 2.4, Cor. 2.5)
EXP2_Q = [0.5, 0.6, 0.4]  # claim probabilities of the trivariate JE vector (tau = 1.5)
EXP2_X_POINTS = [(0.5, 1.0, 2.0), (1.0, 1.0, 1.0), (2.0, 0.5, 3.0), (5.0, 5.0, 5.0), (0.0, 1.0, 0.5)]  # CDF test points in [0,5]^3
EXP2_T_POINTS = [(1.0, -2.0, 0.5), (3.0, 3.0, -4.0), (0.5, 0.5, 0.5)]  # characteristic-function points in [-5,5]^3
EXP2_S_POINTS = [(1.0, 1.0, 1.0), (0.5, 2.0, 4.0), (5.0, 5.0, 5.0)]  # LST points in (0,5]^3
EXP2_S_LIMIT = [1.0, 3.0, 10.0, 30.0, 100.0]  # common value of min s_i for the limit of (2.7)
EXP2_D_GRID = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0]  # retentions / thresholds in [0,8]
EXP2_S_AGG = [0.25, 0.5, 1.0, 2.0, 5.0]  # LST arguments of the aggregate in (0,5]
EXP2_NU_GRID_POINTS = 33  # grid points per axis of the signed-measure grid on [0,4]^3
EXP2_NU_MAX = 4.0  # upper end of the signed-measure grid
EXP2_PERTURB_GRID = [0.0, 0.05, 0.25, 1.0]  # weight of the independent replacement mixed into the (1,2) margin (not specified in the paper)

# ----------------------------------------------------------------------------- exp_3 (Example 2.9)
EXP3_WINDOWS = [(0.0, 2 / 3), (2 / 3, 1 / 3), (1 / 3, 1.0)]  # R_1, R_2 (wraps), R_3 as (start, end) on the circle; end < start wraps
EXP3_LOGNORMAL_CV = [0.3, 0.5, 0.577, 0.65, 1.0, 1.5]  # coefficients of variation of the lognormal severity around 1/sqrt(3)
EXP3_D_GRID = np.linspace(0.0, 8.0, 17)  # retentions for the stop-loss identity, d in [0,8]
EXP3_GENERAL_WINDOW_TRIALS = 200  # random window-length vectors for the general-window property (implementation choice)
EXP3_GENERAL_WINDOW_N = 6  # number of windows in each random trial (implementation choice)
EXP3_SEVERITY_MEAN = 1.0  # common mean of the lognormal severities in the covariance study (implementation choice)
EXP3_GENERAL_WINDOW_MC = 20_000  # theta draws per random window vector for the coverage-count check (implementation choice)
EXP3_GENERAL_MARGIN = 0.01  # minimal excess of sum(w) over n-1 in the non-JE trials (implementation choice)

# ----------------------------------------------------------------------------- exp_4 (Definition 3.3, Example 3.10)
EXP4_LAMBDA_GRID = [1 / 3, 0.35, 0.4, 0.45, 1 / 2]  # lambda grid (not specified in the paper beyond [1/3, 1/2])
EXP4_N_CDF_POINTS = 60  # random points of [0,1]^3 for the CDF comparison

# ----------------------------------------------------------------------------- exp_5 (Section 3.3, Examples 3.14, B.2, Prop. 4.14)
EXP5_A = 1 / 8  # lower end of the linear truncation (Example 3.14)
EXP5_B = 1 / 2  # upper end of the linear truncation = Fbar_i(0) (Example 3.14)
EXP5_N = 3  # number of lines
EXP5_LAMBDA_GRID = [1 / 6, 0.2, 1 / 4]  # lambda in [lambda_-, lambda_+] = [1/6, 1/4] for the simulated G-JE vector
EXP5_SCAN_POINTS = 2001  # grid points for the capacity scan (3.14); implementation choice
EXP5_GAMMAS = [0.25, 0.5, 0.9, 1.1, 1.5, 2.0, 3.0, 5.0, 10.0]  # power exponents in (0.1, 10)
EXP5_POWER_FBAR0 = 0.5  # Fbar_i(0) of the power-distortion capacity study (not specified in the paper)
EXP5_TAU_GRID_POINTS = 60  # tau grid of the admissible-region figure

# ----------------------------------------------------------------------------- exp_6 (Definition 3.15, Theorem 3.16, Prop. 3.17)
EXP6_SETTINGS = {"n4_q0.45": [0.45] * 4, "n5_q0.4": [0.4] * 5}  # q vectors (tau = 1.8 and 2.0)
EXP6_N_COMPETITORS = 12  # random m-exclusive competitor pattern laws per (setting, m) (implementation choice)
EXP6_N_PATHS_COMPETITOR = 200_000  # paths per competitor (implementation choice)
EXP6_PARETO_ALPHA = 6.0  # Pareto tail index of the severities in the moment test (implementation choice)
EXP6_CONVEX_FUNCTIONS = ("k^2", "exp(k)", "(k-2)+", "k(k-1)/2")  # convex test functions
EXP6_LEVELS = (2, 3, 4)  # exclusivity levels m (2 = ME, up to n)
EXP6_Z_MAX = 4.5  # largest admissible standardised Monte Carlo deviation (max over competitors; not in the paper)
EXP6_IE_PATHS = 20_000  # paths for the pathwise inclusion-exclusion check (implementation choice)
EXP6_BOX_POINT = 1.0  # common upper corner b_i of the box indicator in (4.3) (implementation choice)
EXP6_STOP_LOSS_D = 2.0  # retention d of g = (sum x - d)+ in (4.3) (implementation choice)

# ----------------------------------------------------------------------------- exp_7 (Corollary 3.23, Example 3.24, Prop. 3.26)
EXP7_Q = [0.3, 0.4, 0.2, 0.5, 0.35, 0.25]  # claim probabilities of the six covers (Example 3.24)
EXP7_LAMINAR = [((0, 1), 1), ((2, 3), 1), ((4, 5), 1), ((0, 1, 2, 3, 4, 5), 2)]  # (block, capacity) pairs
EXP7_D_GRID = np.linspace(0.0, 10.0, 21)  # retention grid d in [0,10]
EXP7_N_RANDOM_LAWS = 3  # random pattern laws in P_K(q) for the second K-exclusive vector (implementation choice)
EXP7_JE_ORDER = (0, 2, 1, 3, 4, 5)  # cover order (1,3,2,4,5,6) of the mislabelled JE wrap-around (0-based)
EXP7_GRID_POINTS = 200_001  # theta grid points for the exact arc-arithmetic cross-check (implementation choice)
EXP7_LOGNORMAL = (0.0, 0.75)  # (log-mean, log-sd) of the lognormal severity (implementation choice)
EXP7_N_VERTEX_TRIALS = 200  # random linear objectives for the vertex-support check (implementation choice)
EXP7_CONVEX_FUNCTIONS = ("k^2", "exp(k)", "(k-2)+")  # convex test functions of the per-site claim count
EXP7_Z_MAX = 4.5  # largest admissible standardised Monte Carlo deviation (not in the paper)
EXP7_Q_VIOLATING = [0.6, 0.5, 0.2, 0.5, 0.35, 0.25]  # q with site sum 1.1 > 1, outside Q(K) (contrast case)

# ----------------------------------------------------------------------------- exp_8 (Theorem 3.22, Example 3.25)
EXP8_C5_EDGES = [(i, (i + 1) % 5) for i in range(5)]  # exclusion graph C5
EXP8_C5_Q_INFEASIBLE = [0.5] * 5  # q_i = 1/2: edge conditions hold, no admissible vector
EXP8_C5_Q_FEASIBLE = [0.4] * 5  # q_i = 2/5: pattern law p_{i,i+2} = 1/5
EXP8_STAR_EDGES = [(0, 3), (1, 3), (2, 3)]  # forbidden groups {1,4},{2,4},{3,4} (0-based lines)
EXP8_STAR_Q = [0.5] * 4  # claim probabilities of the four-line example
EXP8_PERFECT_EDGES = [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4)]  # complete bipartite K_{3,2} (perfect graph)
EXP8_N_PERFECT_TRIALS = 200  # random q vectors for the perfect-graph check (implementation choice)
EXP8_N_C5_TRIALS = 400  # random q vectors for the C5 equivalence check (implementation choice)
EXP8_Q_RANGE = (0.2, 0.8)  # uniform range of the random claim probabilities (implementation choice)
EXP8_N_STAR_LP = 50  # random linear objectives for the star polytope single-point check (implementation choice)
EXP8_LAMINAR = [((0, 1), 1), ((2, 3), 1), ((0, 1, 2, 3, 4), 2)]  # laminar contrast family on n = 5 lines (Section 3.5)
EXP8_LAMINAR_Q = [0.4] * 5  # claim probabilities of the laminar contrast (site sums 0.8 <= 1, tau = 2 <= 2)
EXP8_Z_MAX = 4.5  # largest admissible standardised Monte Carlo deviation (not in the paper)

# ----------------------------------------------------------------------------- exp_9 (Section 4.1, Examples 4.4, 4.5)
EXP9_P_EXCEED = 0.1  # exceedance probability per line at the level (Examples 4.4, 4.5)
EXP9_LEVEL_44 = np.log(5.0)  # l_i of Example 4.4
EXP9_LEVEL_45 = np.log(10.0)  # l of Example 4.5
EXP9_MONOTONE_MAPS = ("sqrt", "exp-1")  # strictly increasing maps for the copula-invariance test

# ----------------------------------------------------------------------------- exp_10 (Theorem 4.7, Example 4.11, Table 2 first block)
EXP10_N = 10  # lines
EXP10_Q = 0.15  # common claim probability (tau = 1.5)
EXP10_D_GRID = np.linspace(0.0, 15.0, 61)  # retention grid d in [0,15]
EXP10_N_RANDOM_LAWS = 20  # random 3-exclusive pattern laws for the bound check (implementation choice)
EXP10_N_PATHS_RANDOM = 100_000  # paths per random law (implementation choice)
EXP10_TABLE2 = {  # structure -> (Var, TVaR_0.99) reported in Table 2, first block
    "wrap_around": (1.75, 7.12),
    "independent": (2.78, 8.55),
    "most_dangerous_3_exclusive": (2.25, 7.44),
    "most_dangerous_JE": (12.75, 15.93),
    "comonotone": (14.25, 17.05),
}

# ----------------------------------------------------------------------------- exp_11 (Theorem 4.9, Examples 4.11, B.3, Table 2 second block)
EXP11_TABLE2 = {  # structure -> (Var, TVaR_0.99) reported in Table 2, second block (n = 10, q = 0.15, Y ~ Exp(1))
    "most_dangerous_3_exclusive": (3.75, 10.64),
    "most_dangerous_JE": (24.75, 34.32),
    "comonotone": (27.75, 37.08),
}
EXP11_Q_B3 = [0.95, 0.35, 0.30, 0.20]  # Example B.3 claim probabilities
EXP11_B3_TARGETS = {2: 11.00, 3: 15.05}  # c = m - 1 -> TVaR_0.99(S#) of Example B.3
EXP11_B3_COMONOTONE = 18.51  # co-monotonic TVaR of Example B.3
EXP11_D_GRID = np.linspace(0.0, 40.0, 81)  # retention grid d in [0,40]
EXP11_N_COMPETITORS = 8  # random competitor pattern laws per setting (implementation choice)
EXP11_N_PATHS_COMPETITOR = 200_000  # paths per competitor (implementation choice)

# ----------------------------------------------------------------------------- exp_12 (Theorem 4.12, Table 3)
EXP12_TABLE3_TOTAL = {5: 28.03, 4: 25.61, 3: 22.91, 2: 19.86, 1: 16.27}  # cap c -> worst-case TVaR_0.99 of the total loss
EXP12_TABLE3_EXCESS = {5: 16.51, 4: 14.10, 3: 11.44, 2: 8.44, 1: 4.91}  # cap c -> worst-case TVaR_0.99 of the total excess
EXP12_INDEP_TOTAL = 13.00  # independence benchmark (Table 3)
EXP12_INDEP_EXCESS = 5.62  # independence benchmark of the excess (Table 3)
EXP12_EX44 = {1: 9.16, 2: 12.23, 3: 14.74}  # Example 4.4: cap c -> W_c
EXP12_EX45 = 11.24  # Example 4.5 bound W_1
EXP12_SPREAD_GAP_CLOSED = 0.78  # share of the co-monotone - independence gap closed by c = 1 (Example 4.13)

# ----------------------------------------------------------------------------- exp_13 (Proposition 4.15)
EXP13_N = 3  # lines
EXP13_FBAR0 = 2 / 3  # claim probability per line (F has an atom 1/3 at zero)

# ----------------------------------------------------------------------------- exp_14 (Example B.1)
EXP14_D_GRID = np.linspace(0.0, 4.0, 161)  # retention grid d in [0,4]
EXP14_CRITICAL_D = {"case1": [1.0, 7 / 4], "case2": [1.0, 5 / 2]}  # critical retentions of the example

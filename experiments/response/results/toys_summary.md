# Toy-model arm: response estimator vs CCM vs Granger

Configs: 4, replicates per config: 1, rows (config x rep x direction): 8.
Simulation errors (dropped, listed): 0 []. Total compute (sum over jobs, per config-rep): 0.8 worker-min.

Units: theta in standardized units of the observed series (sd(effect)/sd(cause) per unit). Truth = latent-state derivative
(central difference, common random numbers); with observation noise the observed-scale truth is the latent derivative
times sd_obs(cause)/sd_obs(effect), so attenuation of theta-hat relative to it is a finding, not a mislabel.

Rules (DESIGN.md §3): response = min_h two-sided p x H (Bonferroni) < 0.05 at the selected L; CCM = p_surr (Ebisuzaki) < 0.05 and
delta_rho > 0 (ccm_season: same with the seasonal surrogate, seasonal configs only); Granger = p < 0.05.

## 1. Per config and direction (raw values first)

med = median over replicates, [q25, q75]. cov = fraction of replicates with |theta-hat_h - theta_true_h| <= 1.96 se_h (selected L).
Det columns = number of replicates detected / total.

| config | dir | truth | R_true h1,h2,h3 (med) | theta_true h1,h2,h3 (med) | theta-hat h1 med [IQR] | h2 | h3 | z h1,h2,h3 (med) | kappa med [IQR] | L_sel counts | cov h1,h2,h3 | CCM rho_Lmax | CCM d_rho | CCM p_surr (med) | best_lag (mode) | Granger p (med) | det resp | det CCM | det Granger |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_uni_sd0.01 | xy | 1 | -0.088, 0.145, 0.123 | -0.089, 0.175, 0.149 | -0.077 [-0.077, -0.077] | 0.109 [0.109, 0.109] | -0.028 [-0.028, -0.028] | -8.52, 5.13, -0.92 | 0.160 [0.160, 0.160] | 1:0 2:1 3:0 | 1.00, 0.00, 0.00 | 0.551 | 0.381 | 0.020 | -1 | 1.02e-34 | 1/1 | 1/1 | 1/1 |
| logistic_uni_sd0.01 | yx | 0 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 | 0.002 [0.002, 0.002] | -0.016 [-0.016, -0.016] | 0.034 [0.034, 0.034] | 0.36, -0.90, 1.11 | 1.005 [1.005, 1.005] | 1:1 2:0 3:0 | 1.00, 1.00, 1.00 | -0.055 | -0.057 | 0.640 | -3 | 0.582 | 0/1 | 0/1 | 0/1 |
| ricker_uni_obs0.3 | xy | 1 | -1.207, 0.404, 0.743 | -0.976, 0.335, -0.086 | -0.413 [-0.413, -0.413] | 0.312 [0.312, 0.312] | -0.047 [-0.047, -0.047] | -13.59, 7.63, -1.27 | 0.329 [0.329, 0.329] | 1:0 2:1 3:0 | 0.00, 1.00, 1.00 | 0.757 | 0.280 | 0.020 | -3 | 1.58e-50 | 1/1 | 1/1 | 1/1 |
| ricker_uni_obs0.3 | yx | 0 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 | -0.078 [-0.078, -0.078] | 0.009 [0.009, 0.009] | 0.097 [0.097, 0.097] | -1.78, 0.21, 1.70 | 0.270 [0.270, 0.270] | 1:0 2:1 3:0 | 1.00, 1.00, 1.00 | 0.742 | 0.075 | 0.020 | 0 | 0.003 | 0/1 | 1/1 | 1/1 |
| henon_gs_sd0.0 | xy | 1 | 0.865, -0.330, -0.596 | 0.788, 0.294, 0.433 | 1.026 [1.026, 1.026] | 0.213 [0.213, 0.213] | 0.164 [0.164, 0.164] | 195.75, 4.05, 4.23 | 0.388 [0.388, 0.388] | 1:1 2:0 3:0 | 0.00, 1.00, 0.00 | 0.999 | 0.349 | 0.020 | -1 | 0.000 | 1/1 | 1/1 | 1/1 |
| henon_gs_sd0.0 | yx | 0 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 | 1.015 [1.015, 1.015] | -0.185 [-0.185, -0.185] | -0.294 [-0.294, -0.294] | 3.38, -0.29, -0.44 | 0.000998 [0.000998, 0.000998] | 1:0 2:1 3:0 | 0.00, 1.00, 1.00 | 0.999 | 0.077 | 0.020 | 1 | 2.27e-50 | 1/1 | 1/1 | 1/1 |
| season_uni_U | xy | 1 | -0.697, 0.403, -0.605 | -0.719, 0.344, -0.414 | -0.672 [-0.672, -0.672] | 0.441 [0.441, 0.441] | -0.448 [-0.448, -0.448] | -24.66, 9.49, -8.95 | 0.103 [0.103, 0.103] | 1:1 2:0 3:0 | 1.00, 0.00, 1.00 | 0.946 | 0.234 | 0.020 (season 0.020) | -2 | 1.15e-80 | 1/1 | 1/1 (season 1/1) | 1/1 |
| season_uni_U | yx | 0 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 | -0.030 [-0.030, -0.030] | -0.015 [-0.015, -0.015] | -0.015 [-0.015, -0.015] | -0.97, -0.32, -0.31 | 0.071 [0.071, 0.071] | 1:1 2:0 3:0 | 1.00, 1.00, 1.00 | 0.964 | 0.176 | 0.020 (season 0.020) | -2 | 2.94e-06 | 0/1 | 1/1 (season 1/1) | 1/1 |

## 2. Confusion counts (TP / FN / TN / FP), unit = (config, rep, direction)

| subset | response | ccm | granger |
|---|---|---|---|
| all | 4 / 0 / 3 / 1 | 4 / 0 / 1 / 3 | 4 / 0 / 1 / 3 |
| kappa < 0.05 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 |
| kappa >= 0.05 | 4 / 0 / 3 / 0 | 4 / 0 / 1 / 2 | 4 / 0 / 1 / 2 |
| kappa < 0.01 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 |
| 0.01 <= kappa < 0.05 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 0.05 <= kappa < 0.2 | 2 / 0 / 1 / 0 | 2 / 0 / 0 / 1 | 2 / 0 / 0 / 1 |
| kappa >= 0.2 | 2 / 0 / 2 / 0 | 2 / 0 / 1 / 1 | 2 / 0 / 1 / 1 |

CCM with the seasonal surrogate instead (seasonal configs only): 1 / 0 / 0 / 1

Response detection at each fixed L (all rows): L=1: 4 / 0 / 3 / 1; L=2: 4 / 0 / 3 / 1; L=3: 4 / 0 / 3 / 1

### By property class (a row belongs to every class it has)

| class | configs | response | ccm | granger |
|---|---|---|---|---|
| deterministic | 2 | 2 / 0 / 1 / 1 | 2 / 0 / 1 / 1 | 2 / 0 / 1 / 1 |
| stochastic | 2 | 2 / 0 / 2 / 0 | 2 / 0 / 0 / 2 | 2 / 0 / 0 / 2 |
| seasonal | 1 | 1 / 0 / 1 / 0 | 1 / 0 / 0 / 1 | 1 / 0 / 0 / 1 |
| trend | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| hidden driver | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| obs noise | 1 | 1 / 0 / 1 / 0 | 1 / 0 / 0 / 1 | 1 / 0 / 0 / 1 |
| GS | 3 | 3 / 0 / 2 / 1 | 3 / 0 / 1 / 2 | 3 / 0 / 1 / 2 |
| continuous-time | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

## 3. Coverage of the 95% CI for theta_true (selected L)

All rows: h1 0.625, h2 0.750, h3 0.750.
truth=0: h1 0.750, h2 1.000, h3 1.000
truth=1: h1 0.500, h2 0.500, h3 0.500
no obs noise: h1 0.667, h2 0.667, h3 0.667
obs noise: h1 0.500, h2 1.000, h3 1.000

## 4. Generalized-synchrony check (unidirectional configs)

Two-copy test: copies share the driver trajectory and all noise draws, response components start apart; collapsed = max spread < 1e-8
after 2300 steps. lyap_est = spread decay rate over the first quarter (can be 0 when copies land on different attractor branches).
smooth_cle = conditional Lyapunov exponent of the driven logistic map ignoring the [1e-3, 1-1e-3] clip (mean log|df/d resp|).

| config | collapsed / seeds | final spreads | lyap_est | smooth_cle | GS class |
|---|---|---|---|---|---|
| logistic_uni_sd0.0 | 1/5 | 1.0e-300, 2.9e-01, 4.5e-01, 4.3e-01, 3.0e-01 | -0.240 | -0.310 | no |
| logistic_uni_sd0.01 | 4/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 3.9e-01 | 0.000 | -0.200 | yes |
| logistic_uni_sd0.03 | 5/5 | 1.0e-300, 1.1e-14, 1.0e-300, 1.0e-300, 1.0e-300 | -0.025 | -0.025 | yes |
| logistic_uni_sd0.01_obs0.2 | 4/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 3.9e-01 | 0.000 | -0.200 | yes |
| logistic_uni_sd0.01_N200 | 4/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 3.9e-01 | 0.000 | -0.200 | yes |
| logistic_strong_sd0.0 | 0/5 | 5.7e-03, 3.8e-02, 1.1e-02, 1.1e-01, 3.8e-02 | -0.004 | 0.013 | no |
| logistic_strong_sd0.01 | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -0.721 | 0.046 | no |
| ricker_uni | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -1.196 | - | yes |
| ricker_uni_obs0.3 | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -1.196 | - | yes |
| var_uni | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -1.198 | - | yes |
| rossler_uni_weak | 0/5 | 2.9e+01, 2.2e+01, 2.4e+01, 1.8e+01, 1.9e+01 | 0.006 | - | no |
| rossler_uni_strong | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -0.032 | - | yes |
| rossler_uni_weak_obs0.2 | 0/5 | 2.9e+01, 2.2e+01, 2.4e+01, 1.8e+01, 1.9e+01 | 0.006 | - | no |
| henon_gs_sd0.0 | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -1.197 | - | yes |
| henon_gs_sdx0.005_sdy0.01 | 5/5 | 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300, 1.0e-300 | -1.197 | - | yes |
| logistic_rev_sd0.01_obs0.3 | 0/5 | 5.6e-01, 4.5e-01, 4.9e-01, 6.9e-01, 6.7e-01 | -0.000 | 0.332 | no |
| logistic_rev_sd0.0_obs0.3 | 0/5 | 5.1e-01, 6.9e-01, 4.8e-01, 4.2e-01, 5.8e-01 | -0.000 | 0.345 | no |


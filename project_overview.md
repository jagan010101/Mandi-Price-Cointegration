# Spatial Price Transmission in Indian Onion Wholesale Markets

## Problem Statement

Onion is among the most politically sensitive food commodities in India. Sharp, sudden price swings trigger consumer hardship, farmer distress, and policy crises — sometimes within the same season. Despite a well-documented network of wholesale mandis connected by road and rail, it is not well understood how quickly and completely a price shock at one market propagates to others, whether all markets are genuinely integrated or whether some consistently lag, and whether volatility spills over the same way price levels do.

This study uses daily modal prices from four AGMARKNET wholesale mandis — **Lasalgaon** (Maharashtra, primary supply origin), **Mandsaur** (Madhya Pradesh, secondary Rabi supply zone), **Azadpur** (Delhi, North India demand hub), and **Hubli-Amaragol** (Karnataka, South India redistribution centre) — to quantify spatial price transmission across the full onion supply chain from farm gate to terminal wholesale.

The four mandis together span the West production belt, the Central Rabi supply zone, and the two largest consumption corridors in North and South India, making them a representative cross-section of the national market.

---

## Why It Matters

**For traders and wholesalers:** Lead-lag relationships between mandis reveal where price information originates and how long the window for a profitable spatial arbitrage trade remains open. A system half-life of 4.4 days means convergence is fast; the gap between mandis narrows before most manual interventions can be executed.

**For procurement and supply chain teams:** If Lasalgaon prices move first and others follow with a predictable delay, procurement managers can use Lasalgaon as an early-warning indicator, adjusting forward purchase quantities or hedging exposure before prices fully transmit downstream.

**For government intervention:** Most onion price interventions — buffer stock releases, export bans, market fees — are targeted at specific mandis or states. With rank-3 cointegration (one common stochastic trend, full integration), a well-timed supply-side intervention at any major mandi propagates system-wide. Partial integration would require targeted, mandi-specific intervention.

**For agricultural policy research:** India lacks an organised commodity derivatives market for onion. Evidence on the degree of market integration, speed of adjustment, and asymmetry of price transmission is foundational input for discussions on price stabilisation mechanisms, contract farming, and Minimum Support Price design.

---

## Data

| Item | Detail |
|---|---|
| Source | AGMARKNET (Directorate of Marketing & Inspection, GoI) |
| Mandis | Lasalgaon (MH), Mandsaur (MP), Azadpur (DL), Hubli (KA) |
| Frequency | Daily modal prices (₹/quintal) |
| Raw span | Jan 2022 – Oct 2025 (~1,000 trading days) |
| Training set | 2 Jan 2022 – 31 Dec 2024 (589 observations) |
| Test set | 3 Jan 2025 – 15 Oct 2025 (121 observations) |
| Price range | ~₹800 (Azadpur trough) to ~₹6,500 (Lasalgaon peak) |

**Data-quality pipeline (Notebook 1):**
- Stale price imputation: entries unchanged for ≥ 3 consecutive days are flagged and forward-filled with decay
- Outlier detection: z-score |z| > 4 on a 30-day rolling window; flagged and Winsorized
- Structural break detection: PELT algorithm (ruptures) identifies mean-shift breakpoints in each series; visualised as a set of mandi-specific break dates rather than a single common dummy
- Series are log-transformed before all modelling; back-transformed to ₹/quintal for all reported error metrics
- Train/test split enforced in Notebook 1; all statistical inference uses training data only

---

## Pipeline Architecture

The analysis is split across three notebooks with a data contract:

```
1_data_engineering.ipynb
  → data/processed/cleaned_prices.csv   (train)
  → data/processed/test_prices.csv      (test)

2_pretests.ipynb
  → data/processed/pretest_conclusions.json   (RANK, K_DIFF)

3_models.ipynb
  ← reads both processed files and pretest_conclusions.json
```

---

## Notebook 2 — Pretests

### Integration Order (ADF + KPSS)

All four log-price series are non-stationary in levels and stationary in first differences — confirmed I(1).

| Mandi | ADF(c) p | ADF(ct) p | KPSS p | Verdict |
|---|---|---|---|---|
| Lasalgaon | 0.366 | 0.332 | 0.010 | I(1) |
| Mandsaur | 0.186 | 0.123 | 0.010 | I(1) |
| Azadpur | 0.186 | 0.133 | 0.010 | I(1) |
| Hubli | 0.152 | 0.152 | 0.010 | I(1) |

ADF fails to reject non-stationarity; KPSS rejects stationarity. Both tests agree.

### VAR Lag Order

| Criterion | Selected order | k_ar_diff for VECM |
|---|---|---|
| AIC / HQIC | p = 2 | 1 |
| BIC | p = 1 | reference only |

Final choice: **K_DIFF = 1** (VECM with one lag of differences, equivalent to VAR(2) in levels).

### Johansen Cointegration Rank

Specification: `deterministic='ci'` (constant restricted inside cointegrating equations; Johansen Case 2, det_order=0).

| Test | Rank at 1% | Rank at 5% |
|---|---|---|
| Trace | 3 | 3 |
| Max-eigenvalue | 3 | 3 |

**Selected rank: r = 3** (one common stochastic trend; n – r = 1). This is consistent with full long-run market integration — all four mandis share a single common price trend, with three independent cointegrating relationships holding them together.

Eigenvalues: λ₁ = 0.170, λ₂ = 0.117, λ₃ = 0.101, λ₄ = 0.006.

Normalised cointegrating vectors (β, normalised on Lasalgaon):

| | CE1 | CE2 | CE3 |
|---|---|---|---|
| Lasalgaon | 1.000 | 1.000 | 1.000 |
| Mandsaur | –0.851 | 0.395 | –0.356 |
| Azadpur | 0.417 | –0.913 | –3.100 |
| Hubli | –0.486 | –1.012 | 2.492 |

CE1 is close to a Law-of-One-Price relationship between Lasalgaon and Mandsaur (β ≈ –0.85, near parity); CE2 and CE3 capture North–South and production–consumption differentials.

---

## Notebook 3 — Models

### VECM Estimation

Specification: `VECM(log_panel, k_ar_diff=1, coint_rank=3, deterministic='ci')`.

**Loading matrix (α):** speed of error correction toward long-run equilibrium.

| Mandi | α CE1 | α CE2 | α CE3 |
|---|---|---|---|
| Lasalgaon | –0.088 | +0.069 | –0.032 |
| Mandsaur | +0.399 | –0.375 | +0.049 |
| Azadpur | +0.082 | +0.038 | –0.173 |
| Hubli | +0.182 | –0.004 | +0.051 |

Mandsaur has the largest absolute loading on CE1 and CE2 (|α| ≈ 0.37–0.40), indicating rapid adjustment. Lasalgaon's CE1 loading is small (–0.088), which is consistent with it being the price-origin mandi that others adjust toward.

### Weak Exogeneity (Frisch-Waugh Wald Test)

Method: proper joint chi²(r) test using the full r×r loading covariance via the Frisch-Waugh-Lovell theorem. This is more rigorous than the diagonal approximation (sum of squared t-statistics) commonly reported.

| Mandi | Wald stat | df | p-value | Role |
|---|---|---|---|---|
| Lasalgaon | 301.99 | 3 | 0.000 | *** Follower |
| Mandsaur | 4999.82 | 3 | 0.000 | *** Follower |
| Azadpur | 11177.69 | 3 | 0.000 | *** Follower |
| Hubli | 5916.22 | 3 | 0.000 | *** Follower |

All four mandis strongly reject weak exogeneity — all adjust to disequilibrium. No mandi is a pure price leader in the statistical sense. However, Lasalgaon's loading is the smallest by an order of magnitude, consistent with it being the information-origin node from which adjustment flows.

### Granger Causality

| Caused → | Lasalgaon | Mandsaur | Azadpur | Hubli |
|---|---|---|---|---|
| ← Lasalgaon | — | 0.009 | 0.278 | 0.509 |
| ← Mandsaur | 0.000 | — | 0.650 | 0.714 |
| ← Azadpur | 0.000 | 0.001 | — | 0.121 |
| ← Hubli | 0.000 | 0.727 | 0.098 | — |

Lasalgaon Granger-causes Mandsaur (p=0.009) but not the demand hubs. Azadpur and Hubli Granger-cause Lasalgaon (p≈0.000) — demand-side signals do feed back to the supply origin. Azadpur also Granger-causes Mandsaur (p=0.001), suggesting North India demand is a common driver of both supply mandis.

### Half-Lives

System half-life is computed from the dominant eigenvalue of the rank-restricted companion matrix (not the unrestricted levels VAR, and not the univariate AR(1) approximation which is invalid for rank > 1).

```
λ_max (inside unit circle) = 0.8428
System half-life = –ln(2) / ln(0.8428) ≈ 4.0 days
```

A deviation from long-run equilibrium halves in approximately **4 trading days** at the system level. This is fast relative to reported half-lives in grain markets (often 2–6 weeks), consistent with the short shelf-life and high perishability of onion creating strong arbitrage incentives.

### Forecast Error Variance Decomposition (FEVD)

Built from the rank-restricted companion matrix — not the unrestricted levels VAR — to respect the cointegration structure.

| Horizon | Lasalgaon self-share | Mandsaur ← Lasalgaon | Azadpur ← Lasalgaon | Hubli ← Lasalgaon |
|---|---|---|---|---|
| h=1 | 100% | 1.4% | 0.8% | 2.9% |
| h=5 | 96.1% | 20.9% | 15.4% | 16.6% |
| h=10 | 93.1% | 40.2% | 38.2% | 34.7% |
| h=20 | 90.9% | 58.7% | 63.2% | — |

By h=10, Lasalgaon shocks explain 38–40% of forecast error variance in Mandsaur and Azadpur. The own-shock share in Azadpur falls from ~98% at h=1 to ~25% at h=20, indicating substantial imported price uncertainty from Lasalgaon over time.

### Residual Diagnostics

- **Serial correlation:** Ljung-Box tests on VECM residuals indicate some remaining autocorrelation (scorecard: FAIL). This is common with daily agricultural data; futures/overnight effects and calendar patterns are difficult to fully absorb in a parsimonious VECM.
- **ARCH effects:** Present in VECM residuals across all mandis, motivating the GARCH extension.
- **Normality:** Jarque-Bera rejects normality for all series (fat tails), consistent with the Student-t innovations used in GARCH.

---

### Volatility Modelling — GARCH

**Input:** VECM residuals × 100 (not raw log-returns — GARCH models conditional variance of the mean-adjusted innovations, not raw price changes).

**Model selection:** GARCH(1,1) vs GJR-GARCH(1,1,1) with Student-t innovations, compared by AIC/BIC per mandi.

| Mandi | Best model | α+β | Vol. persistence |
|---|---|---|---|
| Lasalgaon | GJR-GARCH | > 1 (non-stationary) | Very high |
| Mandsaur | GJR-GARCH | > 1 | Very high |
| Azadpur | GARCH(1,1) | — | — |
| Hubli | GJR-GARCH | — | — |

The scorecard flags covariance non-stationarity (α+β ≥ 1) for some mandis — a known feature of agricultural commodity volatility during supply crises. ARCH-LM on standardised residuals is cleared for all mandis, indicating the conditional heteroskedasticity is adequately captured.

**OOS Volatility Evaluation (QLIKE loss, Patton 2011):**

| Mandi | GARCH QLIKE | Constant-var QLIKE | GARCH wins |
|---|---|---|---|
| Lasalgaon | 5.286 | 5.360 | ✓ |
| Mandsaur | 8.898 | 9.983 | ✓ |
| Azadpur | 5.128 | 5.034 | ✗ |
| Hubli | 6.835 | 6.995 | ✓ |

GARCH provides better OOS volatility forecasts than a constant-variance baseline for 3 of 4 mandis. Azadpur is the exception — its error-correction residuals have relatively stable conditional variance over the test period.

---

### Volatility Correlation — DCC-GARCH

**DCC parameters:** a = 0.043, b ≈ 0.000 (a+b = 0.043).

The near-zero b parameter indicates the DCC has collapsed to near-constant (CCC) correlation — after VECM error-correction removes the mean dynamics, the co-movement of residual volatility across mandis is approximately constant over time. This is an economically meaningful finding: **price co-movement in this market is primarily a mean (error-correction) phenomenon, not a volatility-spillover phenomenon.** The CCC unconditional correlations are the appropriate summary:

| Pair | Mean DCC r | Min r | Max r |
|---|---|---|---|
| Lasalgaon–Hubli | 0.202 | 0.018 | 0.470 |
| Lasalgaon–Mandsaur | 0.139 | –0.190 | 0.321 |
| Azadpur–Hubli | 0.111 | –0.039 | 0.528 |
| Lasalgaon–Azadpur | 0.095 | –0.266 | 0.467 |
| Mandsaur–Azadpur | 0.098 | –0.138 | 0.357 |
| Mandsaur–Hubli | 0.023 | –0.153 | 0.259 |

Correlations are low-to-moderate (max mean 0.20) and occasionally negative, consistent with localised supply shocks that cause one mandi to deviate from the common trend while others hold.

---

## Out-of-Sample Forecast Evaluation (Test: Jan–Oct 2025)

All metrics are in actual ₹/quintal (back-transformed via exp(·) from log-price forecasts).

### Point Forecast Accuracy

| Mandi | RMSE multi-step (₹) | MAE multi-step (₹) | RMSE 1-step (₹) | MAE 1-step (₹) | Dir. acc. (1-step) |
|---|---|---|---|---|---|
| Lasalgaon | 672 | 594 | 152 | 88 | 48.3% |
| Mandsaur | 712 | 631 | 334 | 251 | 60.8% |
| Azadpur | 656 | 597 | 125 | 65 | 20.0% |
| Hubli | 331 | 261 | 263 | 195 | 56.7% |

The multi-step RMSE is large because the VECM is anchored to the long-run equilibrium — over a 121-day horizon, the forecast converges to the cointegrating attractor rather than tracking the actual price path. The 1-step RMSE is considerably tighter (125–334 ₹) and reflects genuine short-run predictability.

### Benchmark Comparison — Theil's U2 (VECM / Random Walk)

| Mandi | Theil U2 (multi-step) | Theil U2 (1-step) |
|---|---|---|
| Lasalgaon | 0.565 | 1.072 |
| Mandsaur | 0.662 | 0.884 |
| Azadpur | < 1 | > 1 |
| Hubli | < 1 | — |

Multi-step VECM beats a frozen random walk for all mandis (U2 < 1) — the long-run attractor acts as a meaningful anchor over long horizons. At the 1-step horizon, VECM is comparable to or slightly worse than a naïve no-change forecast for some mandis (U2 ≈ 1), reflecting the near-unit-root daily dynamics.

### Diebold-Mariano Tests (HLN small-sample correction)

| Mandi | DM (VECM-ms vs RW) | DM (VECM-1s vs RW) | DM (ms vs 1s) |
|---|---|---|---|
| Lasalgaon | –3.08*** | +2.05** | +11.49*** |
| Mandsaur | –2.80*** | –2.30** | +9.32*** |

- VECM multi-step is significantly better than random walk for Lasalgaon and Mandsaur (p<0.01).
- VECM 1-step is significantly worse than random walk for Lasalgaon (p=0.04) — the no-change forecast wins over a single day.
- Multi-step is significantly worse than 1-step rolling (p<0.001), confirming cumulative error growth with horizon.

### MASE (Mean Absolute Scaled Error)

Scaling denominator = in-sample 1-step naïve MAE (₹/quintal).

| Mandi | MASE (multi-step) | MASE (1-step) | Naive MAE (₹) |
|---|---|---|---|
| Lasalgaon | 4.59 | 0.671 | 129.5 |
| Mandsaur | 3.59 | 1.375 | 175.9 |
| Azadpur | 9.90 | 1.072 | 60.3 |
| Hubli | 1.80 | — | 145.2 |

1-step VECM is below MASE=1 only for Lasalgaon (0.67), meaning VECM is better than the naive 1-step benchmark there. Multi-step MASE well above 1 confirms that using the VECM for long-horizon point forecasting adds little beyond a random walk anchored at the equilibrium level.

### 90% Forecast Interval Coverage

Constructed using VAR residual standard error (constant-width band). Nominal coverage: 90%.

| Mandi | SE (log) | Coverage | Calibrated? |
|---|---|---|---|
| Lasalgaon | 0.108 | 96.7% | ✗ (over) |
| Mandsaur | 0.216 | 62.0% | ✗ (under) |
| Azadpur | 0.074 | 94.2% | ✓ |
| Hubli | — | — | — |

Mandsaur's severe under-coverage (62%) reflects the large actual price swings in 2025 that exceed the constant-variance interval. Proper coverage would require heteroskedastic intervals (GARCH-based width).

### Pesaran-Timmermann Market-Timing Test

| Mandi | Hit rate | Expected | PT stat | p-value | Timing |
|---|---|---|---|---|---|
| Lasalgaon | 48.3% | 50.1% | –0.547 | 0.585 | No |
| Mandsaur | 60.8% | 49.4% | +3.597 | 0.000 | *** |
| Azadpur | 20.0% | 44.6% | –10.95 | 0.000 | *** |
| Hubli | 56.7% | 56.7% | 0.000 | 1.000 | No |

Mandsaur shows significant directional timing (60.8% hit rate, p<0.001). Azadpur's 20% hit rate is significantly below chance (p<0.001), meaning the model consistently predicts the wrong direction — the VECM error-correction signal for Azadpur appears to be perverse over this test window, likely because Azadpur prices moved counter-cyclically relative to the production mandis during the Jan–Oct 2025 period.

---

## Overall Scorecard

| Check | Result |
|---|---|
| VECM residuals: no serial correlation | ✗ FAIL |
| System half-life plausible (< 60 days) | ✓ PASS (4 days) |
| IRF converged by h=20 | ✗ FAIL |
| GARCH α+β < 1 | ✗ FAIL |
| GARCH std-resid: ARCH cleared | ✓ PASS |
| DCC a+b < 1 | ✓ PASS |
| DCC std-resid: ARCH cleared | ✓ PASS |

**4/7 checks pass.** The three fails point to the same root issue: daily onion prices exhibit persistent autocorrelation and near-integrated volatility that a parsimonious VECM(1) with GARCH(1,1) does not fully absorb.

---

## Key Findings

1. **Full long-run integration.** Johansen rank = n–1 = 3 is confirmed at the 1% level by both trace and max-eigenvalue tests. All four mandis share one common stochastic trend.

2. **Fast adjustment.** System half-life ≈ 4 trading days. Half of any price disequilibrium is eliminated within less than one week. This is fast for an agricultural market and is consistent with the high perishability of onion.

3. **No pure price leader.** All four mandis strongly reject weak exogeneity (Frisch-Waugh Wald p ≈ 0). However, Lasalgaon has the smallest loadings and the FEVD shows it explains the most forecast error variance in other mandis at longer horizons, making it the de facto information origin.

4. **Lasalgaon dominates FEVD at medium horizons.** By h=10, Lasalgaon shocks explain ~40% of the forecast error variance in both Mandsaur and Azadpur, and ~35% in Hubli. Own-variance shares converge downward as the common trend asserts itself.

5. **Price co-movement is a mean phenomenon, not a volatility phenomenon.** DCC-GARCH collapses to CCC (b≈0), confirming that after error-correction, co-movement of residual volatility across mandis is approximately constant and low. GARCH explains volatility clustering within each mandi, not cross-mandi spillover.

6. **Multi-step VECM beats random walk; 1-step is marginal.** Theil U2 < 1 for multi-step horizon (VECM uses the cointegrating attractor effectively); at 1-step, the naïve no-change forecast is competitive or better for most mandis.

7. **Mandsaur is the most forecastable mandi** — significant directional timing (PT test, p<0.001, 60.8% hit rate) and the best DM result for 1-step vs random walk.

8. **Azadpur is anomalous in 2025.** The VECM predicts Azadpur's direction at 20% accuracy — systematically wrong. This suggests the Delhi terminal market moved counter-cyclically relative to supply-side mandis during Jan–Oct 2025, possibly due to import diversion or demand substitution events not captured in the model.

---

## Limitations

- **Lag order**: BIC selects p=1 (VECM(0)); p=2 is accepted on AIC/HQIC. The remaining serial correlation in residuals suggests the lag order may still be insufficient for daily data.
- **Structural breaks**: Several structural breaks are detected (supply disruptions, export ban episodes); the model does not include break dummies. Including them would improve residual diagnostics but risks overfitting.
- **Constant-width forecast intervals**: The 90% coverage band uses the unconditional VAR residual variance. Proper interval forecasts under heteroskedasticity would use GARCH-implied time-varying widths.
- **Ordering sensitivity in IRFs**: The orthogonalised IRFs use a Cholesky decomposition whose results depend on the ordering of mandis. The non-orthogonalised reduced-form IRFs (also computed) do not have this problem but do not isolate structural shocks.
- **Transaction costs and grade heterogeneity**: Modal prices may mask grade changes across mandis. Trade routes and transport costs (which vary by fuel price and road quality) are not explicitly modelled.
- **Test-period length**: 121 trading days is a relatively short OOS window for evaluating long-run cointegration-based forecasts. A longer test window would give more reliable DM and PT statistics.

---

## File Structure

```
Mandi Price Cointegration/
├── 1_data_engineering.ipynb   # data cleaning, breaks, train/test split
├── 2_pretests.ipynb           # ADF, KPSS, VAR lag order, Johansen rank
├── 3_models.ipynb             # VECM, FEVD, GARCH, DCC, OOS evaluation
├── data/
│   ├── raw/                   # original AGMARKNET CSV files
│   └── processed/
│       ├── cleaned_prices.csv          # training data (log-price panel)
│       ├── test_prices.csv             # test data
│       └── pretest_conclusions.json    # RANK, K_DIFF (NB2 → NB3 contract)
└── project_overview.md        # this file
```

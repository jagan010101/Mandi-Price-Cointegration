# Spatial Price Transmission in Indian Onion Wholesale Markets

## Problem Statement

Onion is among the most politically sensitive food commodities in India. Sharp, sudden price swings trigger consumer hardship, farmer distress, and policy crises — sometimes within the same season. Despite a well-documented network of wholesale mandis connected by road and rail, it is not well understood how quickly and completely a price shock at one market propagates to others, whether all markets are genuinely integrated or whether some consistently lag, and whether volatility spills over the same way price levels do.

This study uses daily modal prices from four AGMARKNET wholesale mandis — **Lasalgaon** (Maharashtra, primary supply origin), **Surat** (Gujarat, West India demand and transit hub), **Agra** (Uttar Pradesh, North India demand hub), and **Uluberia** (West Bengal, East India terminal consumption market) — to quantify spatial price transmission across the full onion supply chain from farm gate to terminal wholesale.

The four mandis together span the West production belt, the West demand corridor, the North demand hub, and the East consumption terminal, making them a representative cross-section of the national market.

---

## Why It Matters

**For traders and wholesalers:** Lead-lag relationships between mandis reveal where price information originates and how long the window for a profitable spatial arbitrage trade remains open. Surat's fastest adjustment half-life of ~4.4 days (via CE2) means the West India price gap narrows quickly; Agra's half-life of ~11.8 days (via CE3) leaves a longer window for North India arbitrage.

**For procurement and supply chain teams:** Lasalgaon is statistically a price leader (weak exogeneity not rejected, Wald p=0.98) — its prices move first and others follow. Procurement managers can use Lasalgaon as an early-warning indicator, adjusting forward purchase quantities or hedging exposure before prices fully transmit downstream.

**For government intervention:** With rank-3 cointegration (one common stochastic trend, full integration), a well-timed supply-side intervention at any major mandi propagates system-wide. Partial integration would require targeted, mandi-specific intervention.

**For agricultural policy research:** India lacks an organised commodity derivatives market for onion. Evidence on the degree of market integration, speed of adjustment, and asymmetry of price transmission is foundational input for discussions on price stabilisation mechanisms, contract farming, and Minimum Support Price design.

---

## Data

| Item | Detail |
|---|---|
| Source | [AGMARKNET](https://data.gov.in) — Directorate of Marketing & Inspection, GoI, via [Kaggle mirror](https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india) |
| Raw files | Included in `data/raw/` as Parquet (converted from original year-wise CSVs) |
| Mandis | Lasalgaon (MH), Surat (GJ), Agra (UP), Uluberia (WB) |
| Frequency | Daily modal prices (₹/quintal) |
| Raw span | Jan 2018 – Oct 2025 (1,502 trading days) |
| Training set | 3 Jan 2022 – 31 Dec 2024 (641 observations) |
| Test set | 2 Jan 2025 – 16 Oct 2025 (166 observations) |
| Price range | ₹320 (Lasalgaon low) – ₹6,580 (Agra peak) |

**Data-quality pipeline (Notebook 1):**
- Stale price detection: entries unchanged for ≥ 3 consecutive days are flagged
- Outlier detection: additive, innovative, level-shift, and temporary-change outlier types (Chen & Liu 1993); classified per mandi using AR(*p*) residuals (|z| > 4)
- Structural break detection: Bai-Perron PELT algorithm identifies mean-shift breakpoints per series; shared breaks across ≥ 3 mandis are primary VECM dummy candidates
- Series are log-transformed before all modelling; back-transformed to ₹/quintal for all reported error metrics
- Train/test split enforced in Notebook 1; all statistical inference uses training data only

---

## Pipeline Architecture

The analysis is split across four notebooks and two screening scripts with a data contract:

```
onion_markets_profile.py
  → data/market reports/onion_market_profile.csv   (market × year quality profile)

market_candidates.py
  → data/market reports/market_screen_results.csv  (candidate screening scores)

1_data_engineering.ipynb
  → data/processed/cleaned_data.csv    (full panel, 2018–2025)
  → data/processed/train.csv           (train split, 641 obs)
  → data/processed/test.csv            (test split, 166 obs)

2_pretests.ipynb
  → pretest_conclusions.json           (RANK=3, K_DIFF=2, det_order=0)

3_models.ipynb
  ← reads train.csv, test.csv, pretest_conclusions.json

4_extensions.ipynb
  ← reads train.csv, pretest_conclusions.json
```

---

## Notebook 2 — Pretests

### Integration Order (ADF + KPSS)

All four log-price series are non-stationary in levels and stationary in first differences — confirmed I(1).

| Mandi | ADF(c) p | ADF(ct) p | KPSS p | Verdict |
|---|---|---|---|---|
| Lasalgaon | 0.423 | 0.311 | 0.010 | I(1) |
| Surat | 0.181 | 0.096 | 0.010 | I(1) |
| Agra | 0.459 | 0.452 | 0.010 | I(1) |
| Uluberia | 0.452 | 0.413 | 0.010 | I(1) |

ADF fails to reject non-stationarity; KPSS rejects stationarity. Both tests agree.

### Structural Breaks

Bai-Perron PELT identifies the following break dates. Shared breaks (≥ 3 mandis) are primary dummy candidates for VECM.

| Break date | Mandis affected | Candidate VECM dummy |
|---|---|---|
| ~2022-07-06 | All four | Yes |
| ~2023-01-28 | Agra, Surat, Uluberia | Yes |
| ~2023-07-25 | Lasalgaon, Surat, Uluberia | Yes |

### VAR Lag Order

| Criterion | Selected order | k_ar_diff for VECM |
|---|---|---|
| AIC / HQIC | p = 2 (raw VAR) | 2 |
| BIC | p = 1 | reference only |
| Ljung-Box floor | p = 3 (raw VAR AIC) | 2 |

Final choice: **K_DIFF = 2** (VECM with two lags of differences, equivalent to VAR(3) in levels).

### Johansen Cointegration Rank

Specification: `det_order=0` (restricted constant inside cointegrating equations; Johansen Case 2).

| Test | Rank at 1% | Rank at 5% |
|---|---|---|
| Trace | 3 | 3 |
| Max-eigenvalue | 3 | 3 |

**Selected rank: r = 3** (one common stochastic trend; n – r = 1). This is consistent with full long-run market integration — all four mandis share a single common price trend, with three independent cointegrating relationships holding them together.

Eigenvalues: λ₁ = 0.1365, λ₂ = 0.0612, λ₃ = 0.0465, λ₄ = 0.0057.

Normalised cointegrating vectors (β, normalised on Lasalgaon):

| | CE1 | CE2 | CE3 |
|---|---|---|---|
| Lasalgaon | 1.000 | 1.000 | 1.000 |
| Surat | –0.087 | –2.785 | 4.749 |
| Agra | –0.192 | 1.124 | 15.357 |
| Uluberia | –0.973 | 0.664 | –21.281 |

CE1 is close to a Law-of-One-Price relationship between Lasalgaon and Uluberia (β ≈ –0.97, near parity); CE2 and CE3 capture West–North and cross-corridor price differentials.

---

## Notebook 3 — Models

### VECM Estimation

Specification: `VECM(log_panel, k_ar_diff=2, coint_rank=3, deterministic='ci')`.

**Loading matrix (α):** speed of error correction toward long-run equilibrium.

| Mandi | α CE1 | α CE2 | α CE3 |
|---|---|---|---|
| Lasalgaon | –0.013 (n.s.) | –0.004 (n.s.) | –0.018 (n.s.) |
| Surat | +0.160*** | –0.147*** | +0.011 (n.s.) |
| Agra | +0.041*** | +0.020 (n.s.) | –0.057*** |
| Uluberia | +0.086*** | +0.024 (n.s.) | +0.007 (n.s.) |

Lasalgaon's loadings are all statistically insignificant — consistent with it being the price-origin mandi. Surat has the largest significant loadings across two cointegrating relationships.

### Weak Exogeneity (Frisch-Waugh Wald Test)

Method: proper joint chi²(r) test using the full r×r loading covariance via the Frisch-Waugh-Lovell theorem.

| Mandi | Wald stat | df | p-value | Role |
|---|---|---|---|---|
| Lasalgaon | 0.161 | 3 | 0.984 | Leader (fails to reject H₀) |
| Surat | 8.124 | 3 | 0.044 | ** Follower |
| Agra | 8.830 | 3 | 0.032 | ** Follower |
| Uluberia | 24.825 | 3 | 0.000 | *** Follower |

**Lasalgaon is statistically weakly exogenous** (p=0.984) — it does not adjust to disequilibrium; the other three mandis do. This is the clearest leader signal in this panel.

### Half-Lives

| Mandi | Channel | Half-life |
|---|---|---|
| Lasalgaon | — | Weakly exogenous; no converging α |
| Surat | CE2 | ~4.4 days |
| Agra | CE3 | ~11.8 days |
| Uluberia | CE1 | ~8.0 days |

### Granger Causality

| Caused → | Lasalgaon | Surat | Agra | Uluberia |
|---|---|---|---|---|
| ← Lasalgaon | — | 0.336 | 0.474 | 0.119 |
| ← Surat | 0.000*** | — | 0.749 | 0.047** |
| ← Agra | 0.132 | 0.077* | — | 0.898 |
| ← Uluberia | 0.000*** | 0.134 | 0.581 | — |

Surat and Uluberia Granger-cause Lasalgaon (p≈0.000) — demand-side signals feed back to the supply origin. Lasalgaon does not Granger-cause any mandi at conventional significance levels, reinforcing its role as a contemporaneous price anchor rather than a short-run leader.

### Forecast Error Variance Decomposition (FEVD)

Built from the rank-restricted companion matrix to respect the cointegration structure. Rows = mandi being explained; columns = source of shock.

**h = 5:**

| | ← Lasalgaon | ← Surat | ← Agra | ← Uluberia |
|---|---|---|---|---|
| Lasalgaon | 98.2% | 0.1% | 0.4% | 1.3% |
| Surat | 24.4% | 74.5% | 0.0% | 1.1% |
| Agra | 3.9% | 2.5% | 93.6% | 0.1% |
| Uluberia | 17.6% | 2.3% | 0.8% | 79.3% |

**h = 10:**

| | ← Lasalgaon | ← Surat | ← Agra | ← Uluberia |
|---|---|---|---|---|
| Lasalgaon | 97.7% | 0.1% | 0.6% | 1.7% |
| Surat | 50.7% | 48.5% | 0.2% | 0.6% |
| Agra | 20.0% | 3.4% | 76.6% | 0.1% |
| Uluberia | 46.4% | 2.6% | 0.4% | 50.7% |

**h = 20:**

| | ← Lasalgaon | ← Surat | ← Agra | ← Uluberia |
|---|---|---|---|---|
| Lasalgaon | 97.4% | 0.0% | 0.7% | 1.9% |
| Surat | 75.1% | 24.1% | 0.4% | 0.4% |
| Agra | 55.9% | 2.7% | 41.3% | 0.1% |
| Uluberia | 75.1% | 1.5% | 0.4% | 22.9% |

By h=20, Lasalgaon shocks explain 75% of forecast error variance in both Surat and Uluberia, and 56% in Agra — strong long-run dominance consistent with its price-leader role.

### Residual Diagnostics

- **Serial correlation:** Ljung-Box tests on VECM residuals show no significant autocorrelation for any mandi (all p > 0.80). ✓ PASS
- **ARCH effects:** Present in Surat and Agra residuals; absent in Lasalgaon and Uluberia, motivating the selective GARCH extension.
- **Normality:** Jarque-Bera rejects normality (fat tails), consistent with Student-t innovations in GARCH.

---

### Volatility Modelling — GARCH

**Input:** VECM residuals × 100 (conditional variance of mean-adjusted innovations, not raw price changes).

**Model selection:** GARCH(1,1) vs GJR-GARCH(1,1,1) with Student-t innovations, compared by AIC/BIC per mandi.

| Mandi | Best model | ARCH present |
|---|---|---|
| Lasalgaon | GJR-GARCH | No |
| Surat | GARCH(1,1) | Yes |
| Agra | GARCH(1,1) | Yes |
| Uluberia | GARCH(1,1) | No |

**OOS Volatility Evaluation (QLIKE loss, Patton 2011):**

| Mandi | GARCH QLIKE | Constant-var QLIKE | GARCH wins |
|---|---|---|---|
| Lasalgaon | 4.863 | 4.967 | ✓ |
| Surat | 4.653 | 4.786 | ✓ |
| Agra | 3.581 | 3.601 | ✓ |
| Uluberia | 5.155 | 4.896 | ✗ |

GARCH provides better OOS volatility forecasts for 3 of 4 mandis. Uluberia is the exception — its residuals have relatively stable conditional variance over the test period.

---

### Volatility Correlation — CCC-GARCH

DCC MLE converges to a≈b≈0 across all starting points, indicating no time-varying component. CCC (Constant Conditional Correlation, Bollerslev 1990) is the appropriate model.

**Unconditional CCC correlations:**

| Pair | r |
|---|---|
| Surat–Uluberia | 0.144 |
| Lasalgaon–Surat | 0.119 |
| Lasalgaon–Uluberia | 0.098 |
| Agra–Uluberia | 0.042 |
| Surat–Agra | 0.023 |
| Lasalgaon–Agra | 0.012 |

Correlations are uniformly low (max 0.14), consistent with the finding that **price co-movement in this market is primarily a mean (error-correction) phenomenon, not a volatility-spillover phenomenon.**

---

## Out-of-Sample Forecast Evaluation (Test: Jan–Oct 2025)

All metrics are in actual ₹/quintal (back-transformed via exp(·) from log-price forecasts).

### Point Forecast Accuracy

| Mandi | RMSE multi-step (₹) | MAE multi-step (₹) | RMSE 1-step (₹) | MAE 1-step (₹) | Dir. acc. (1-step) |
|---|---|---|---|---|---|
| Lasalgaon | 571 | 496 | 110 | 75 | 48.5% |
| Surat | 497 | 450 | 99 | 65 | 42.4% |
| Agra | 679 | 602 | 57 | 38 | 54.5% |
| Uluberia | 621 | 536 | 225 | 84 | 13.9% |

### Benchmark Comparison — Theil's U2 (VECM / Random Walk)

| Mandi | Theil U2 (multi-step) | Theil U2 (1-step) |
|---|---|---|
| Lasalgaon | 0.469 | 1.025 |
| Surat | 0.672 | 0.972 |
| Agra | 0.740 | 0.939 |
| Uluberia | 0.575 | 0.940 |

Multi-step VECM beats a frozen random walk for all mandis (U2 < 1) — the long-run attractor acts as a meaningful anchor over long horizons. At the 1-step horizon, VECM is comparable to or marginally worse than a naïve no-change forecast (U2 ≈ 1), reflecting the near-unit-root daily dynamics.

### Diebold-Mariano Tests (HLN small-sample correction)

| Mandi | DM (VECM-ms vs RW) | DM (VECM-1s vs RW) | DM (ms vs 1s) |
|---|---|---|---|
| Lasalgaon | –3.812*** | +0.855 | +13.218*** |
| Surat | –2.335** | –0.573 | +14.897*** |
| Agra | –2.189** | –1.920* | +16.345*** |
| Uluberia | –2.829*** | –1.444 | +13.507*** |

- VECM multi-step is significantly better than random walk for all four mandis (p ≤ 0.03).
- VECM 1-step is not significantly different from random walk for Lasalgaon, Surat, and Uluberia. Agra shows marginal 1-step improvement (p=0.057).
- Multi-step is significantly worse than 1-step rolling for all mandis (p<0.001), confirming cumulative error growth with horizon.

### 90% Forecast Interval Coverage

| Mandi | SE (log) | Coverage | Calibrated? |
|---|---|---|---|
| Lasalgaon | 0.092 | 95.2% | ✗ (over) |
| Surat | 0.081 | 95.8% | ✗ (over) |
| Agra | 0.039 | 92.2% | ✓ |
| Uluberia | 0.047 | 92.2% | ✓ |

Lasalgaon and Surat are over-covered — their constant-width intervals are wider than needed for the 2025 period. Agra and Uluberia are well-calibrated.

### Pesaran-Timmermann Market-Timing Test

| Mandi | Hit rate | Expected | PT stat | p-value | Timing |
|---|---|---|---|---|---|
| Lasalgaon | 48.5% | 47.7% | +0.295 | 0.768 | No |
| Surat | 42.4% | 51.1% | –3.750 | 0.000 | *** (below chance) |
| Agra | 54.5% | 49.3% | +1.941 | 0.052 | * (marginal) |
| Uluberia | 13.9% | 61.1% | –33.625 | 0.000 | *** (far below chance) |

Agra shows marginal directional skill. Surat and Uluberia consistently predict the wrong direction — the VECM error-correction signal appears perverse for both during Jan–Oct 2025, likely because these demand-side markets moved counter-cyclically relative to Lasalgaon during this period.

---

## Overall Scorecard

| Check | Result |
|---|---|
| VECM residuals: no serial correlation | ✓ PASS |
| System half-life plausible (< 60 days) | ✓ PASS (Surat: 4.4d, Agra: 11.8d) |
| GARCH ARCH-LM cleared on std. residuals | ✓ PASS |
| DCC collapses to CCC (a≈b≈0) | ✓ PASS |
| VECM multi-step beats random walk | ✓ PASS (all 4 mandis, U2 < 1) |
| GARCH beats constant-variance OOS | ✓ PASS (3/4 mandis) |
| 1-step directional skill | ✗ FAIL (Surat and Uluberia below chance) |

**6/7 checks pass.** The one fail — directional accuracy for Surat and Uluberia — reflects demand-side mandis moving counter-cyclically to the Lasalgaon supply anchor during the 2025 test window.

---

## Key Findings

1. **Full long-run integration.** Johansen rank = n–1 = 3 is confirmed at the 1% level by both trace and max-eigenvalue tests. All four mandis share one common stochastic trend.

2. **Lasalgaon is the price leader.** Weak exogeneity is not rejected for Lasalgaon alone (Wald p=0.984). All other mandis significantly adjust to disequilibrium. By h=20, Lasalgaon shocks explain 55–75% of forecast error variance in the other mandis.

3. **Surat adjusts fastest.** Surat's half-life via CE2 is ~4.4 days. Agra adjusts more slowly (~11.8 days via CE3). Uluberia has the largest Wald statistic (24.8), indicating the strongest statistical error-correction despite a longer practical adjustment horizon.

4. **Lasalgaon does not short-run Granger-cause demand mandis.** Despite being the FEVD leader at medium and long horizons, Lasalgaon does not Granger-cause Surat, Agra, or Uluberia. Feedback flows go the other direction: Surat and Uluberia Granger-cause Lasalgaon, suggesting demand-side signals propagate contemporaneously to the supply hub.

5. **Price co-movement is a mean phenomenon, not a volatility phenomenon.** DCC-GARCH collapses to CCC (a≈b≈0), confirming that after error-correction, co-movement of residual volatility across mandis is approximately constant and low (max pair r=0.14).

6. **Multi-step VECM beats random walk for all mandis.** Theil U2 ranges from 0.47 to 0.74. DM tests are significant at p≤0.03 for all four mandis. At 1-step, the naïve no-change forecast is competitive.

7. **Agra is the most forecastable demand mandi** — lowest RMSE (₹57 at 1-step), best 1-step DM result (marginal improvement over RW, p=0.057), and marginal directional skill (PT p=0.052).

8. **Uluberia and Surat are anomalous in 2025.** Both mandis predict direction significantly below chance (PT p<0.001), suggesting East India and West India demand centres moved counter-cyclically relative to the supply origin during Jan–Oct 2025.

---

## Limitations

- **Lag order**: VAR AIC selects p=3 (K_DIFF=2); BIC would prefer fewer lags. The VECM specification reflects the AIC/Ljung-Box floor rather than strict parsimony.
- **Structural breaks**: Several shared breaks are detected (2022-07, 2023-01, 2023-07); the model does not include break dummies. Including them would improve residual diagnostics but risks overfitting.
- **Constant-width forecast intervals**: The 90% coverage band uses the unconditional VAR residual variance. Proper interval forecasts under heteroskedasticity would use GARCH-implied time-varying widths.
- **Ordering sensitivity in IRFs**: The orthogonalised IRFs use a Cholesky decomposition whose results depend on the ordering of mandis. Generalised FEVD (ordering-invariant) is computed in Notebook 4 and gives consistent conclusions.
- **Transaction costs and grade heterogeneity**: Modal prices may mask grade changes across mandis. Trade routes and transport costs are not explicitly modelled.
- **Test-period length**: 166 trading days is a short OOS window. Demand-side counter-cyclicality observed in Surat and Uluberia may reflect the specific 2025 supply conditions rather than a structural model failure.

---

## File Structure

```
Mandi Price Cointegration/
├── 1_data_engineering.ipynb      # data cleaning, breaks, train/test split
├── 2_pretests.ipynb              # ADF, KPSS, VAR lag order, Johansen rank
├── 3_models.ipynb                # VECM, FEVD, GARCH, CCC, OOS evaluation
├── 4_extensions.ipynb            # asymmetric ECM, band-TAR, Diebold-Yilmaz
├── onion_markets_profile.py      # profile all mandis from raw AGMARKNET files
├── market_candidates.py          # screen and rank candidate mandis for the panel
├── pretest_conclusions.json      # RANK=3, K_DIFF=2, det_order=0 (NB2 → NB3 contract)
├── data/
│   ├── raw/                      # AGMARKNET year files as Parquet (2001–2026)
│   │   ├── 2001.parquet          # source: kaggle.com/datasets/khandelwalmanas/
│   │   ├── ...                   #         daily-commodity-prices-india
│   │   └── 2026.parquet
│   ├── processed/
│   │   ├── cleaned_data.csv      # full panel 2018–2025 (1,502 obs × 4 mandis)
│   │   ├── train.csv             # training data 2022–2024 (641 obs)
│   │   └── test.csv              # test data 2025 (166 obs)
│   └── market reports/
│       ├── onion_market_profile.csv      # per-market × year quality profile
│       └── market_screen_results.csv     # candidate screening composite scores
└── project_overview.md           # this file
```

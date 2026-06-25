# Spatial Price Transmission in Indian Onion Wholesale Markets

## Data Source

| | |
|---|---|
| **Kaggle dataset** | https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india |
| **Original source** | [data.gov.in](https://data.gov.in) — AGMARKNET daily commodity arrival & price data, Directorate of Marketing & Inspection, Government of India |

The Kaggle dataset is a community-maintained mirror scraped from data.gov.in. It contains daily modal, minimum, and maximum prices for hundreds of agricultural commodities across Indian wholesale mandis, organised as one file per year. The raw files are stored in this repository as Parquet (converted from the original CSV download) under `data/raw/`.

---

## Raw Data

The year-wise Parquet files (`2001.parquet` – `2026.parquet`) are included in this repository under:

```
data/raw/
├── 2001.parquet
├── 2002.parquet
├── ...
└── 2026.parquet
```

Each file contains the following columns (matching the original AGMARKNET schema):

```
State, District, Market, Commodity, Variety, Grade,
Arrival_Date, Min_Price, Max_Price, Modal_Price, Commodity_Code
```

---

## Running Order

```
1. onion_markets_profile.py data/raw    # profile all mandis → data/market reports/
2. market_candidates.py data/raw        # score and rank candidates → data/market reports/
3. 1_data_engineering.ipynb             # clean data, train/test split → data/processed/
4. 2_pretests.ipynb                     # unit root, Johansen → pretest_conclusions.json
5. 3_models.ipynb                       # VECM, GARCH, OOS evaluation
6. 4_extensions.ipynb                   # asymmetric ECM, band-TAR, Diebold-Yilmaz
```

Steps 1–2 are optional if you are using the four mandis already chosen for this study
(Lasalgaon, Surat, Agra, Uluberia). Steps 3–6 are required in order.

See `project_overview.md` for full methodology and results.

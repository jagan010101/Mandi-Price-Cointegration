# Spatial Price Transmission in Indian Onion Wholesale Markets

## Raw Data — Not Included

The raw AGMARKNET price files are **not committed to this repository** because of their combined size. You need to download them separately before running any notebook or script.

---

## Data Source

| | |
|---|---|
| **Kaggle dataset** | https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india |
| **Original source** | [data.gov.in](https://data.gov.in) — AGMARKNET daily commodity arrival & price data, Directorate of Marketing & Inspection, Government of India |

The Kaggle dataset is a community-maintained mirror scraped from data.gov.in. It contains daily modal, minimum, and maximum prices for hundreds of agricultural commodities across Indian wholesale mandis, organised as one CSV per year.

---

## Download Instructions

1. Go to the Kaggle dataset page linked above (you need a free Kaggle account).
2. Click **Download** to get the full archive, or use the Kaggle CLI:

   ```bash
   kaggle datasets download khandelwalmanas/daily-commodity-prices-india --unzip
   ```

3. You will get a folder of year-wise CSV files named `2001.csv`, `2002.csv`, ..., `2025.csv`. Each file has the following columns:

   ```
   State, District, Market, Commodity, Variety, Grade,
   Arrival_Date, Min_Price, Max_Price, Modal_Price, Commodity_Code
   ```

---

## Where to Save the Files

Place all year CSV files into:

```
Mandi Price Cointegration/
└── data/
    └── raw/
        └── csv/
            ├── 2001.csv
            ├── 2002.csv
            ├── ...
            └── 2025.csv
```

> **Important:** The notebooks and scripts expect files to be at exactly this path.
> `1_data_engineering.ipynb` reads from `data/raw/csv/` and the screening scripts
> (`onion_markets_profile.py`, `market_candidates.py`) take this folder as their
> first positional argument.

---

## Running Order

Once the raw data is in place, run in this order:

```
1. onion_markets_profile.py data/raw/csv    # profile all mandis → data/market reports/
2. market_candidates.py data/raw/csv        # score and rank candidates → data/market reports/
3. 1_data_engineering.ipynb                 # clean data, train/test split → data/processed/
4. 2_pretests.ipynb                         # unit root, Johansen → pretest_conclusions.json
5. 3_models.ipynb                           # VECM, GARCH, OOS evaluation
6. 4_extensions.ipynb                       # asymmetric ECM, band-TAR, Diebold-Yilmaz
```

Steps 1–2 are optional if you are using the four mandis already chosen for this study
(Lasalgaon, Surat, Agra, Uluberia). Steps 3–6 are required in order.

See `project_overview.md` for full methodology and results.

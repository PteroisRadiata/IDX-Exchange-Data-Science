# IDX-Exchange-Data-Science
Personal public repository for IDX internship real estate project. This project creates a model that predicts the sale price (`ClosePrice`) of single-family homes in California from CRMLS sold listings, and usable Streamlit app that values a home from its listing details.

## Overview
The repository contains exploratory data analysis, preprocessing and cleaning notebooks, feature engineering, model development, performance evaluation, and an interactive Streamlit application.

### 1. Dataset
The dataset consists of 28 monthly data files obtained from the California Regional Multiple Listing Service (CRMLS), covering January 2024 through April 2026. The CRMLS data contains residential property characteristics, geographical information, listing attributes, and historical closing prices. A chronological splitting strategy was used to evaluate the ability of the models to generalize to future property transactions. The test month was held out while features and settings were chosen, then scored once. The raw data is confidential and not in this repository.

Target Variable
The prediction target is `ClosePrice`, representing the final closing price of a residential property. A logarithmic transformation is applied to the target variable during model development to reduce the impact of price skewness. Model predictions were converted back to the original dollar scale for performance evaluation and application use.

**Chronological split** (no random shuffling, to avoid leakage):

| Split | Months |
|---|---|
| Train | Jan 2024 – Feb 2026 |
| Validation | Mar 2026 |
| Test | Apr 2026 |

---

### 2. Preprocessing
- **Scope:** kept single-family residential homes in California. Dropped rows with a missing or ≤0 price or living area.
- **Impossible records:** close date before the listing date, under 70 sqft of living area per bedroom, and lat/long equal to 0 or outside California.
- **Duplicates:** same address + close date, or the same listing re-reported in a later file (kept the latest version).
- **Outliers:** removed outliers in ClosePrice and in price per sqft (2,804 and 1,589 train rows).
- **Missing values:** median fill plus a `_missing` indicator column for numeric features, fit on training rows only.
- **Categoricals:** cross-fitted target encoding (5 folds, seed 42), e.g. for ZIP, city, and school district.
- **Target:** log(ClosePrice). Predictions are converted back with `exp`.

---

### 3. Features
**Final collaborated set**:
- Base: living area, lot size, beds, baths, year built / age at sale, garage, stories, pool, lat/long, ZIP, city, county
- **School district:** elementary and high school district from the CDE boundary shapefile, plus `DistrictSEDPct` (% socio-economically disadvantaged students in the district)
- **HOA:** monthly fee (converted from mixed billing frequencies), `HasHOA`, and a missing flag
- **Flooring:** one 0/1 column per flooring material, plus a missing flag

**Tested but not kept:** elevation and the bed/bath ratio, and comparable sales.

**Most important features**: longitude, latitude, and living area by a wide margin, followed by ZIP and county.

### 4. Model testing

| Model | Notes |
|---|---|
| Linear regression (county / ZIP) | ZIP one-hot encoding |
| Decision tree | Needs regularization, prone to overfitting |
| Random forest | Large jump over linear models |
| **XGBoost (final)** | `max_depth=7`, `learning_rate=0.05`, up to 3,000 trees with early stopping (100 rounds), `subsample=0.8`, `colsample_bytree=0.8`, seed 42 |
| LightGBM boosting | Improved over Random Forest with rolling CV |

**Validation method:** 5-month rolling CV (Nov 2025 – Mar 2026). Each month is predicted by a model trained only on earlier months, and features learned from data (encoders, clusters, comp pools) are fit on that fold's train rows only.

### 5. Results

| Model | MdAPE | MAPE | R² | MAE | Within 10% |
|---|---|---|---|---|---|
| Median price | 39.66% | 49.87% | −0.105 | $585,657 | 13.7% |
| Linear regression (ZIP) | 9.52% | 13.56% | 0.830 | $181,042 | 51.8% |
| Decision tree (depth 20, log target) | 9.31% | 14.07% | 0.839 | $187,414 | 52.7% |
| Random forest (log target) | 7.69% | 11.30% | 0.892 | $151,133 | 60.2% |
| **XGBoost, team features (U0, the app's model)** | **7.08%** | **10.26%** | **0.913** | **$138,084** | **63.4%** |

### XGBoost tuned with selected features

| Model | MdAPE | MAPE | R² | MAE | Within 10% |
|---|---|---|---|---|---|
| U0 Team: base + school + HOA + flooring | 7.16% | 10.61% | 0.908 | $137,369 | 62.8% |
| U1 Team + comps | 7.18% | 10.55% | 0.910 | $136,483 | 62.9% |
| M1 Team + month index + similar comps | 7.18% | 10.56% | 0.905 | $138,473 | 62.9% |
| M2 M1 + geo group | 6.99% | 10.24% | 0.913 | $133,308 | 63.9% |

### Error by price band

| Band | Homes | MdAPE | MAPE | Within 10% | Median bias |
|---|---|---|---|---|---|
| <$500K | 1,689 | 7.04% | 12.51% | 62.5% | +0.80% |
| $500K–1M | 5,156 | 5.49% | 8.22% | 73.3% | −0.60% |
| $1–2M | 3,795 | 8.08% | 10.49% | 59.7% | −1.96% |
| $2–4M | 1,374 | 9.77% | 12.69% | 51.1% | −3.79% |
| $4M+ | 326 | 12.39% | 15.63% | 37.7% | −10.52% |

- **Most accurate on mid-priced homes:** $500K–1M, the largest band (42% of test homes), has 5.49% MdAPE.
- **Error and underprediction grow with price.** Bias goes from +0.8% under $500K to −10.5% above $4M, so the model pulls prices toward the middle. 
- **Overall bias** is −1.08%: the typical April home is predicted about 1% low.
- Median bias = median of (predicted − actual) / actual, so positive means overpredicted. R² inside a band is not shown because each band covers a narrow price range.

---

## Streamlit app
The price predictor lets a user enter a single resident home address, any known property details, and see
the predicted sale price before listing. It uses investigated best features in an XGBoost model
to determine the price, and finds other comparable properties.

<img width="480" height="510" alt="Screenshot 2026-11-23 132918" src="https://github.com/user-attachments/assets/ff17d5ba-5371-441f-a624-e687d6397ffe" />
<img width="480" height="510" alt="Screenshot 2026-11-23 132939" src="https://github.com/user-attachments/assets/a3a7d7d1-0ede-43c6-ae90-d190e8e653e0" />

## How to re-run
Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
# 1. install dependencies
uv sync

# 2. put the raw CRMLS CSVs in dataset/

# 3. run the notebooks in order
uv run jupyter lab
#    01_exploration → 02_preprocessing → 03_baseline → 04_trees
#    → 05_feature_engineering → 06_error_analysis → 06_new_findings → 07_evaluation

# 4. train the final model and write app_artifacts/
uv run python build_app_model.py
```

`build_app_model.py` refits the model on every month through March 2026. It prints the March validation metrics and saves them to `app_artifacts/build_info.json`. It never scores the test month.

---

## Launch the app

```bash
uv run streamlit run app.py
```

The app opens at http://localhost:8501. You can:
- **Enter a home:** type the key inputs (size, beds, baths, ...). Location fields come from the nearest recorded sale.
- See the predicted price with a range based on validation error for that price band, plus a map and comparable sales.

`requirements.txt` pins the versions for Streamlit Community Cloud. The scikit-learn and xgboost versions must match the ones that built `app_artifacts/`.

---

## Repository structure

| File | Purpose |
|---|---|
| `01_exploration.ipynb` | EDA: price distributions, location patterns, missing data, outliers |
| `02_preprocessing.ipynb` | Cleaning, filtering, outlier removal, chronological split → `dataset/processed/` |
| `03_baseline.ipynb` | Baselines: median price, linear regression by county and by ZIP |
| `04_trees.ipynb` | Decision trees and random forests |
| `05_feature_engineering.ipynb` | Feature experiments (geo, comps, HOA, schools, ...) with rolling CV |
| `06_error_analysis.ipynb`, `06_new_findings.ipynb` | Error by price band and county, gradient boosting, paired bootstrap tests |
| `07_evaluation.ipynb` | XGBoost: team model vs. alternatives on 5-month rolling CV, then the one-time test-month score → `dataset/processed/models/metrics_summary.csv` |
| `idx_pipeline.py` | Shared helpers: metrics, rolling folds, comps, geo features, error breakdowns |
| `unified_preprocessing.py` | Team's shared cleaning and preprocessor (imputation, target encoding) |
| `unified_feature_engineering.py` | Team's shared feature engineering (HOA, school districts, geo clusters, comps) |
| `build_app_model.py` | Trains the final model and writes `app_artifacts/` |
| `app.py` | Streamlit app |
| `app_artifacts/` | Saved model (`model.joblib`), app data, and `build_info.json` |

---

## Authors
Stephanie Maciejewski - ![LinkedIn](https://www.linkedin.com/in/stephanie-maciejewski-75151332/) · [r0hankrishnan](https://github.com/r0hankrishnan) · [Jehad142](https://github.com/Jehad142) · [eemilycchen](https://github.com/eemilycchen) · [soonbee207](https://github.com/soonbee207)

---

## 9. Limitations and future steps

- **No condition or quality data:** renovations, views, and interior quality aren't in the MLS fields we use. That is the main source of error, especially for luxury homes.
- **Top price band:** on test, homes above $4M have 12.4% MdAPE and are underpredicted by a median of 10.5%. Homes at $2–4M are underpredicted by 3.8%.
- **One test month:** April 2026 is a single snapshot of the market (12,340 homes, only 326 above $4M).


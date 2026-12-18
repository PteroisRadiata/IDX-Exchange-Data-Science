# California Residential Real Estate Price Prediction

A collaborative data science internship project with IDX Exchange that predicts the closing price of single-family homes in California using historical California Regional Multiple Listing Service (CRMLS) records.

The project examines the relationship between property characteristics, location, and sale price through exploratory analysis, chronological model validation, feature engineering, and ensemble regression. It also includes a Streamlit application that uses the team's selected XGBoost model to estimate a home's sale price from its address and listing characteristics.

**Tech stack:** Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · GeoPandas · Jupyter · Streamlit

## Project at a glance

| | |
|---|---:|
| Data coverage | January 2024 – April 2026 (28 monthly files) |
| Prediction target | Closing sale price (`ClosePrice`) |
| Reported test period | April 2026 |
| Reported test sample | 12,340 homes |
| Deployed model | Team XGBoost |
| Reported test R² | 0.913 |
| Median absolute percentage error | 7.08% |
| Predictions within 10% of actual price | 63.4% |

## Application

The interactive Streamlit application allows users to enter a California single-family home address and available property details, estimate its potential closing price, and explore comparable sales and nearby locations.

<p>
  <img width="46%" alt="Streamlit home valuation application screenshot 1" src="https://github.com/user-attachments/assets/ff17d5ba-5371-441f-a624-e687d6397ffe" />
  <img width="46%" alt="Streamlit home valuation application screenshot 2" src="https://github.com/user-attachments/assets/a3a7d7d1-0ede-43c6-ae90-d190e8e653e0" />
</p>

The application uses the team's selected trained model rather than a separate model created from every experimental notebook.

## Dataset and evaluation design

The source dataset comprises 28 monthly CRMLS sold-listing files containing residential property characteristics, location information, listing attributes, and recorded closing prices. Analysis was restricted to single-family residential properties in California.

Raw CRMLS data is confidential and is not included in this public repository. Reproducing the original experiments requires authorized access to the source data and any relevant external feature layers.

### Chronological validation

The original project used a chronological holdout instead of a randomly shuffled train/test split to better approximate the prediction of future transactions.

| Partition | Period |
|---|---|
| Initial training history | January 2024 – February 2026 |
| Final validation month | March 2026 |
| Test month | April 2026 |

For the team's rolling validation comparison, five historical months (November 2025–March 2026) were evaluated by training models on earlier records only. Training-window length was an experimental choice in the project rather than a fixed requirement. Learned imputers, encoders, and data-derived features should be fitted within each training fold.

April 2026 was reserved for the reported final comparison. The preliminary experiments and subsequent team comparison used different model and feature configurations; their results are reported separately below.

### Preprocessing and feature engineering

The team's final workflow included:

- Filtering to valid California single-family residential records and removing duplicate or implausible observations.
- Reviewing impossible date sequences, living area per bedroom, and invalid geographic coordinates.
- Applying training-data-derived outlier rules to sale price and price per square foot.
- Imputing missing numeric features with training medians and retaining missingness indicators.
- Encoding categorical features, such as ZIP code, city, and school district, using cross-fitted target encoding.
- Transforming the price target to reduce right skew and inverting the transformation before reporting dollar-denominated predictions.

The individual notebooks also explore alternative cleaning and transformation strategies. They are research experiments, not necessarily identical implementations of the team's application preprocessing.

## Feature investigations

| Feature group | Approach | Outcome or purpose |
|---|---|---|
| Property characteristics | Living area, lot size, bedrooms, bathrooms, age, amenities | Core predictors |
| Location | Coordinates, ZIP, city, county | Strong location-related signal |
| School districts | CDE district boundaries and district-level socioeconomically disadvantaged student percentage | Included in team feature set |
| HOA | Standardized monthly fees, HOA presence, missingness | Included in team feature set |
| Flooring | Material indicators and missingness; explored geographic and construction-era imputation | Material indicators retained in team feature set |
| Environmental risk | FEMA flood and CAL FIRE wildfire features | Exploratory analysis on a limited sample |
| Elevation and bed/bath ratio | Additional geographic or structural predictors | Investigated, not retained in selected team configuration |
| Comparable sales | Historical comparable-property features | Tested as model inputs; not retained in U0, but comparable listings are useful in the application |

The team’s reported feature-importance analysis ranked longitude, latitude, and living area highest, followed by ZIP code and county. Feature importance is model-specific and does not establish a causal effect.

## Results

### Preliminary individual modeling

The original individual notebooks recorded the following results on their April 2026 test evaluation:

| Model | R² | MAE | RMSE | MAPE |
|---|---:|---:|---:|---:|
| Linear regression | 0.8094 | $217,213 | $429,005 | 15.9% |
| Tuned decision tree | **0.8574** | **$186,241** | **$370,991** | **13.6%** |

Relative to this preliminary linear baseline, the tuned decision tree reduced MAE by approximately 14.3%.

These values are from the original cached decision tree notebook results. They are not a direct comparison with the final team's feature set and do not imply that the individual models were used in the application.

### Final collaborative model comparison

The team's reported April 2026 results are shown below. Predictions are evaluated on the original dollar scale.

| Model | R² | MdAPE | MAPE | MAE | Within 10% |
|---|---:|---:|---:|---:|---:|
| Median price baseline | −0.105 | 39.66% | 49.87% | $585,657 | 13.7% |
| Linear regression (ZIP) | 0.830 | 9.52% | 13.56% | $181,042 | 51.8% |
| Decision tree (depth 20, log target) | 0.839 | 9.31% | 14.07% | $187,414 | 52.7% |
| Random forest (log target) | 0.892 | 7.69% | 11.30% | $151,133 | 60.2% |
| **XGBoost — team features (U0, app model)** | **0.913** | **7.08%** | **10.26%** | **$138,084** | **63.4%** |

**Metric definitions:** R² describes explained variation relative to a constant-mean baseline; MAE and RMSE measure error on the dollar scale; MAPE and MdAPE are the mean and median absolute percentage errors, respectively; “within 10%” is the fraction of predictions whose absolute percentage error is at most 10%.

### XGBoost feature-set experiments

The team also evaluated alternative sets of features. The detailed table is retained for technical readers.

<details>
<summary>View alternative XGBoost feature configurations</summary>

| Feature configuration | R² | MdAPE | MAPE | MAE | Within 10% |
|---|---:|---:|---:|---:|---:|
| Base + school + HOA + flooring | 0.908 | 7.16% | 10.61% | $137,369 | 62.8% |
| Base + comparable homes | 0.910 | 7.18% | 10.55% | $136,483 | 62.9% |
| Base + month index + comparable homes | 0.905 | 7.18% | 10.56% | $138,473 | 62.9% |
| Base + geography | 0.913 | 6.99% | 10.24% | $133,308 | 63.9% |

</details>

Model C is the model integrated into the application, not the lowest-error configuration in every reported comparison. Alternative configurations are documented for analytical context.

<details>
<summary>Reported XGBoost settings for the selected team model</summary>

- Maximum depth: 7
- Learning rate: 0.05
- Up to 3,000 trees with early stopping (100 rounds)
- Row subsampling: 0.8
- Column subsampling: 0.8
- Random seed: 42

</details>

## Run locally

### Launch the application

Requirements: Python 3.11 or later, [uv](https://docs.astral.sh/uv/), and compatible application artifacts.

```bash
uv sync
uv run streamlit run app.py
```

Open http://localhost:8501. The application requires the trained model, supporting property/location data, and associated configuration files. If compatible artifacts are not available, the model must be rebuilt using authorized source data.

The application displays an estimate, a range based on historical validation error, a map, and comparable properties. The range is an empirical error-based estimate, not a calibrated prediction interval or formal appraisal.

### Reproduce the original modeling workflow

With authorized CRMLS files placed in `dataset/`, install the dependencies and launch Jupyter:

```bash
uv sync
uv run jupyter lab
```

Run the analysis notebooks in their documented order, starting with exploration and preprocessing, then proceeding through baseline models, tree-based models, feature engineering, error analysis, and evaluation. Any optional data layers must also be obtained through their appropriate sources.

The team model build script creates the application artifacts:

```bash
uv run python build_app_model.py
```

The build script is intended to refit the selected configuration using data through March 2026, without including the April test month in training. The saved build metadata records the model configuration and reported validation metrics.

The scikit-learn and XGBoost versions used to load the saved model should match the versions used to train it. The original repository uses `requirements.txt` for Streamlit deployment dependencies.

## Repository structure

The following describes the original repository layout. Personal notebook experiments are being organized separately from the shared modeling and serving code.

| Path | Purpose |
|---|---|
| `01_exploration.ipynb`, `02_preprocessing.ipynb` | Data audit, exploration, cleaning and preparation |
| `03_baseline.ipynb`, `04_trees.ipynb` | Baseline models and tree-based regression |
| `05_feature_engineering.ipynb` | Feature experiments |
| `06_error_analysis.ipynb`, `06_new_findings.ipynb` | Diagnostics, advanced models and follow-up experiments |
| `07_evaluation.ipynb` | Team XGBoost evaluation |
| `build_app_model.py` | Application model training and serialization |
| `dashboard.py` | Streamlit interface |

## Limitations and future work

Future investigations include improving high-price error analysis, evaluating flooring and environmental features on strictly chronological holdouts, and assessing calibrated prediction intervals.

## Authors and acknowledgments

**Internship project:** IDX Exchange.

- Stephanie Maciejewski — [LinkedIn](https://www.linkedin.com/in/stephanie-maciejewski-75151332/)
- [r0hankrishnan](https://github.com/r0hankrishnan)
- [Jehad142](https://github.com/Jehad142)
- [eemilycchen](https://github.com/eemilycchen)
- [soonbee207](https://github.com/soonbee207)

This personal repository presents the author's analytical contributions alongside the collaborative team's model comparisons and application model. Raw CRMLS records are not redistributed.

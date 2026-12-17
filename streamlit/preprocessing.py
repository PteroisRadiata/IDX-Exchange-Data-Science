"""Shared CRMLS preparation and the existing tabular preprocessor."""

import numpy as np
import pandas as pd

TARGET = "ClosePrice"
DATE_COL = "CloseDate"
LISTING_DATE_COL = "ListingContractDate"
TEST_MONTHS = 6
ADDRESS_CANDIDATES = ["UnparsedAddress", "StreetAddress", "Address", "PropertyAddress"]
DATE_COLUMNS = [DATE_COL, LISTING_DATE_COL, "PurchaseContractDate", "ContractStatusChangeDate"]
SCOPE = {
    "StateOrProvince": "CA",
    "PropertyType": "Residential",
    "PropertySubType": "SingleFamilyResidence",
}


def load_csv_exports(directory):
    """Load sorted CRMLS CSV exports and preserve postal codes as text."""
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV exports found in {directory.resolve()}")
    return pd.concat(
        [pd.read_csv(path, dtype={"PostalCode": "string"}, low_memory=False) for path in files],
        ignore_index=True,
    )


def filter_property_scope(frame):
    require_columns(frame, SCOPE)
    mask = pd.Series(True, index=frame.index)
    for column, expected in SCOPE.items():
        values = frame[column].astype("string").str.strip()
        if column == "StateOrProvince":
            values = values.str.upper()
        mask &= values.eq(expected).fillna(False)
    return frame.loc[mask].copy()


def require_columns(frame, required):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def parse_dates(frame):
    for column in DATE_COLUMNS:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce", format="mixed")


def normalize_postal_codes(values):
    text = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    text = text.str.replace(r"^(\d{5})-?\d{4}$", r"\1", regex=True)
    return text.where(text.str.fullmatch(r"\d{1,5}", na=False)).str.zfill(5)


def normalize_binary(values):
    text = values.astype("string").str.strip().str.lower()
    return text.map({
        "y": True, "yes": True, "true": True, "1": True, "1.0": True,
        "n": False, "no": False, "false": False, "0": False, "0.0": False,
    }).astype("boolean")


def normalize_lot_size(frame):
    if "LotSizeSquareFeet" in frame:
        sqft = pd.to_numeric(frame["LotSizeSquareFeet"], errors="coerce")
        frame["LotSizeSquareFeet"] = sqft.where(np.isfinite(sqft) & sqft.gt(0))
    if "LotSizeAcres" in frame:
        acres = pd.to_numeric(frame.pop("LotSizeAcres"), errors="coerce")
        converted = acres.where(np.isfinite(acres) & acres.gt(0)) * 43_560
        if "LotSizeSquareFeet" in frame:
            converted = frame["LotSizeSquareFeet"].fillna(converted)
        frame["LotSizeSquareFeet"] = converted


def clean_coordinates(frame):
    bounds = {"Latitude": (32, 42.1), "Longitude": (-125, -114)}
    for column, limits in bounds.items():
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = values.where(values.between(*limits))


def prepare_closed_sales(raw):
    """Apply fixed modeling eligibility and duplicate rules before splitting."""
    require_columns(raw, [TARGET, DATE_COL])
    frame = filter_property_scope(raw)
    parse_dates(frame)
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    valid = frame[DATE_COL].notna() & np.isfinite(frame[TARGET]) & frame[TARGET].gt(0)
    if LISTING_DATE_COL in frame:
        valid &= ~frame[DATE_COL].lt(frame[LISTING_DATE_COL])
    frame = frame.loc[valid].drop_duplicates().copy()

    address_col = next((col for col in ADDRESS_CANDIDATES if col in frame), None)
    if address_col is not None:
        address = (
            frame[address_col].astype("string").str.lower().str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        keys = pd.DataFrame({
            "address": address, DATE_COL: frame[DATE_COL].dt.normalize(),
        })
        # Include available location fields to distinguish identical street addresses.
        for column in ["PostalCode", "City"]:
            if column in frame:
                keys[column] = (
                    normalize_postal_codes(frame[column]) if column == "PostalCode"
                    else frame[column].astype("string").str.strip().str.casefold()
                )
        duplicate = address.notna() & address.ne("") & keys.duplicated()
        frame = frame.loc[~duplicate]

    return frame.sort_values(DATE_COL, kind="stable").reset_index(drop=True), address_col


def split_closed_sales(frame, test_months=TEST_MONTHS):
    """Hold out the trailing date window ending at the latest observed close."""
    if test_months < 1:
        raise ValueError("test_months must be at least 1.")
    cutoff = frame[DATE_COL].max().normalize() - pd.DateOffset(months=test_months)
    train = frame.loc[frame[DATE_COL] < cutoff].copy()
    test = frame.loc[frame[DATE_COL] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError(
            f"Empty split (train={len(train)}, test={len(test)}). "
            "Check date coverage or adjust TEST_MONTHS."
        )
    return train, test, cutoff


BINARY_CANDIDATES = [
    "ViewYN", "PoolPrivateYN", "FireplaceYN", "NewConstructionYN"
]


def normalize_binary_columns(X):
    X = X.copy()

    for col in BINARY_CANDIDATES:
        if col not in X.columns:
            continue
        normalized = normalize_binary(X[col])
        X[f"{col}_was_missing"] = normalized.isna().astype("int8")
        labels = normalized.map({True: "Yes", False: "No"}).astype(object)
        X[col] = labels.where(labels.notna(), np.nan)
    return X


def engineer_features(X, input_columns):
    """Create numeric and categorical predictors from unencoded listing data."""
    X = X.reindex(columns=input_columns).copy()

    if LISTING_DATE_COL in X:
        listed = pd.to_datetime(X.pop(LISTING_DATE_COL), errors="coerce", format="mixed")
        X["ListingContract_month"] = listed.dt.month.astype(float)
        X["ListingContract_year"] = listed.dt.year.astype(float)

    if "YearBuilt" in X:
        year_built = pd.to_numeric(X.pop("YearBuilt"), errors="coerce")
        if "ListingContract_year" in X:
            age = X["ListingContract_year"] - year_built
            X["BuildingAge"] = age.where(np.isfinite(age) & age.ge(0))

    if "PostalCode" in X:
        X["PostalCode"] = normalize_postal_codes(X["PostalCode"])
    for col in ["City", "CountyOrParish", "PostalCode"]:
        if col in X:
            labels = X[col].astype("string").str.strip().astype(object)
            X[col] = labels.where(labels.notna() & labels.ne(""), np.nan)

    clean_coordinates(X)
    normalize_lot_size(X)

    positive_cols = ["LivingArea", "TaxAnnualAmount", "OriginalListPrice"]
    nonnegative_cols = [
        "BedroomsTotal", "BathroomsTotalInteger", "GarageSpaces",
        "ParkingTotal", "Stories", "AssociationFee",
    ]
    for col in positive_cols + nonnegative_cols:
        if col in X:
            values = pd.to_numeric(X[col], errors="coerce").astype(float)
            valid = values.gt(0) if col in positive_cols else values.ge(0)
            X[col] = values.where(np.isfinite(values) & valid)

    return normalize_binary_columns(X)


class PropertyPreprocessor:
    """
    Fit preprocessing parameters on training data, then reuse them
    to transform training, validation, and test datasets.
    """

    def __init__(self, reference_year=2026, max_missing=0.80):
        self.reference_year = reference_year
        self.max_missing = max_missing

    def _prepare_records(self, df):
        """Apply deterministic row-level cleaning rules."""
        df = df.copy()

        # Keep California single-family residential properties.
        required_filters = [
            "StateOrProvince",
            "PropertyType",
            "PropertySubType",
        ]
        missing = set(required_filters) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        df = df[
            df["StateOrProvince"].eq("CA")
            & df["PropertyType"].eq("Residential")
            & df["PropertySubType"].eq("SingleFamilyResidence")
        ].copy()

        # Remove invalid sale prices.
        if "ClosePrice" in df.columns:
            df["ClosePrice"] = pd.to_numeric(
                df["ClosePrice"], errors="coerce"
            )
            df = df[
                np.isfinite(df["ClosePrice"])
                & df["ClosePrice"].gt(0)
            ].copy()

        # Parse dates before comparing them.
        date_cols = [
            "CloseDate",
            "ListingContractDate",
        ]
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        # Remove transactions closing before listing.
        if all(c in df.columns for c in date_cols):
            invalid_dates = (
                df["CloseDate"].notna()
                & df["ListingContractDate"].notna()
                & (
                    df["CloseDate"]
                    < df["ListingContractDate"]
                )
            )
            df = df.loc[~invalid_dates].copy()

        # Remove invalid living area.
        if "LivingArea" in df.columns:
            df["LivingArea"] = pd.to_numeric(
                df["LivingArea"], errors="coerce"
            )
            df = df[
                df["LivingArea"].isna()
                | df["LivingArea"].gt(0)
            ].copy()

        if "PostalCode" in df.columns:
            df["PostalCode"] = normalize_postal_codes(df["PostalCode"])

        # Create date-derived features.
        if "ListingContractDate" in df.columns:
            df["ListingContractDate_month"] = (
                df["ListingContractDate"].dt.month
            )

        if "CloseDate" in df.columns:
            df["CloseYear"] = df["CloseDate"].dt.year

        # Calculate building age.
        if "YearBuilt" in df.columns:
            year_built = pd.to_numeric(
                df["YearBuilt"], errors="coerce"
            )
            df["BuildingAge"] = (
                self.reference_year - year_built
            )
            df.loc[
                df["BuildingAge"] < 0, "BuildingAge"
            ] = np.nan

        normalize_lot_size(df)
        clean_coordinates(df)

        return df

    def fit(self, train_df):
        """Learn all data-dependent values from training only."""
        train = self._prepare_records(train_df)

        if train.empty:
            raise ValueError("No training rows remain after record cleaning.")

        # Learn which columns to exclude using training missingness.
        self.drop_cols_ = [
            col for col in train.columns
            if train[col].isna().mean() > self.max_missing
        ]

        train = train.drop(columns=self.drop_cols_, errors="ignore")

        # Learn price-outlier limits from training only.
        self.price_limits_ = None
        if "ClosePrice" in train.columns:
            self.price_limits_ = train["ClosePrice"].quantile(
                [0.005, 0.995]
            ).to_numpy()

        # Learn numeric medians and categorical/binary modes.
        self.medians_ = {}
        self.modes_ = {}

        for col in train.columns:
            if col == "ClosePrice":
                continue

            if pd.api.types.is_numeric_dtype(train[col]):
                median = train[col].median()
                if pd.notna(median):
                    self.medians_[col] = median
            else:
                mode = train[col].mode(dropna=True)
                if not mode.empty:
                    self.modes_[col] = mode.iloc[0]

        # Learn geographic lookup tables from training only.
        self.zip_coords_ = {}
        self.county_coords_ = {}

        if {"Latitude", "Longitude"}.issubset(train.columns):
            coords = train

            if "PostalCode" in coords.columns:
                self.zip_coords_ = (
                    coords.dropna(
                        subset=["PostalCode", "Latitude", "Longitude"]
                    )
                    .groupby("PostalCode")[
                        ["Latitude", "Longitude"]
                    ]
                    .median()
                    .to_dict("index")
                )

            if "CountyOrParish" in coords.columns:
                self.county_coords_ = (
                    coords.dropna(
                        subset=[
                            "CountyOrParish",
                            "Latitude",
                            "Longitude",
                        ]
                    )
                    .groupby("CountyOrParish")[
                        ["Latitude", "Longitude"]
                    ]
                    .median()
                    .to_dict("index")
                )

            self.overall_coords_ = coords[
                ["Latitude", "Longitude"]
            ].median().to_dict()
        else:
            self.overall_coords_ = {}

        return self

    def transform(self, df):
        """Apply training-derived rules to a dataset."""
        if not hasattr(self, "drop_cols_"):
            raise ValueError("Fit PropertyPreprocessor on training data before transforming.")
        df = self._prepare_records(df)

        # Apply the fixed feature exclusions learned during fit.
        df = df.drop(columns=self.drop_cols_, errors="ignore")

        # Apply training-derived price thresholds.
        # Outlier rows are removed consistently in each split.
        if self.price_limits_ is not None and "ClosePrice" in df.columns:
            low, high = self.price_limits_
            df = df[
                df["ClosePrice"].between(low, high)
            ].copy()

        # Impute geographic coordinates using ZIP, county, then
        # training-wide medians.
        if {"Latitude", "Longitude"}.issubset(df.columns):
            for col in ["Latitude", "Longitude"]:
                for group, lookup in [
                    ("PostalCode", self.zip_coords_),
                    ("CountyOrParish", self.county_coords_),
                ]:
                    if group in df.columns and lookup:
                        values = {key: coords[col] for key, coords in lookup.items()}
                        df[col] = df[col].fillna(df[group].map(values))
                fallback = self.overall_coords_.get(col)
                if pd.notna(fallback):
                    df[col] = df[col].fillna(fallback)

        # Add missingness indicators before imputing.
        # Binary columns should be explicitly identified.
        binary_cols = [
            c for c in [
                "PoolPrivateYN",
                "SpaYN",
                "FireplaceYN",
                "AssociationYN",
            ]
            if c in df.columns
        ]

        for col in binary_cols:
            df[f"{col}_was_missing"] = (
                df[col].isna().astype("int8")
            )

        # Impute using training-derived medians and modes.
        for col, median in self.medians_.items():
            if col in df.columns:
                df[col] = df[col].fillna(median)

        for col, mode in self.modes_.items():
            if col in df.columns and col not in {"City", "CountyOrParish", "PostalCode"}:
                df[col] = df[col].fillna(mode)

        # Unknown category rather than a training-derived mode.
        for col in ["City", "CountyOrParish", "PostalCode"]:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown").astype(str)

        # Keep square feet as the canonical lot-size feature.
        if "LotSizeAcres" in df.columns:
            df = df.drop(columns="LotSizeAcres")

        return df

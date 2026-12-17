"""Version-aware resources. Shared large frames are read-only by convention."""
from pathlib import Path
import os
import tempfile
from threading import RLock
import pandas as pd
import streamlit as st
from idx_exchange_data_science import cleaning, features as ft, serving
from idx_exchange_data_science.paths import APP_TABLE_PATH, DATASET_A_PATH, FILTERED_PATH, DISTRICTS_PATH
from .search import SearchIndex


def signature(paths):
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in map(Path, paths))


def district_signature():
    return signature(sorted(p for p in DISTRICTS_PATH.parent.glob(DISTRICTS_PATH.stem+'.*') if p.is_file()))


def data_signature():
    return signature([DATASET_A_PATH, FILTERED_PATH, DISTRICTS_PATH, Path(ft.__file__),
                      Path(cleaning.__file__), Path(__file__)]) + district_signature()


def build_homes():
    df = ft.build_table()
    extra = pd.read_csv(FILTERED_PATH, usecols=['ListingKey','UnparsedAddress','ListPrice','DaysOnMarket'])
    df = df.merge(extra.drop_duplicates('ListingKey'), on='ListingKey', how='left', validate='many_to_one')
    df['Address'] = df.UnparsedAddress.fillna('Address unknown').str.strip()
    return df


@st.cache_resource(show_spinner='Loading historical sales…', max_entries=1)
def load_homes(version):
    # Avoid a large copy on every search rerun. All callers must treat these resources as immutable.
    latest = max(x[1] for x in version)
    if APP_TABLE_PATH.exists() and APP_TABLE_PATH.stat().st_mtime_ns >= latest:
        df = pd.read_parquet(APP_TABLE_PATH)
    else:
        df = build_homes()
        APP_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(suffix='.parquet', dir=APP_TABLE_PATH.parent)
        os.close(fd)
        try:
            df.to_parquet(temporary, index=False)
            os.replace(temporary, APP_TABLE_PATH)
        finally:
            Path(temporary).unlink(missing_ok=True)
    df = df.reset_index(drop=True)
    df[cleaning.DATE_COL] = pd.to_datetime(df[cleaning.DATE_COL])
    df[ft.LISTING_DATE] = pd.to_datetime(df[ft.LISTING_DATE])
    df['PostalCode'] = df.PostalCode.astype('string')
    df['CloseMonth'] = df[cleaning.DATE_COL].dt.to_period('M')
    if df.empty or df.ListingKey.duplicated().any():
        raise ValueError('Expected a nonempty table with one row per ListingKey.')
    return df, SearchIndex.build(df)


@st.cache_resource(show_spinner='Loading saved model…', max_entries=1)
def load_model(version):
    bundle = serving.load()
    required = {'model','ranges','validation','validation_months','train_first','train_last','n_train'}
    if not isinstance(bundle, dict) or not required <= bundle.keys():
        raise ValueError('Expected the model bundle produced by serving.py.')
    return bundle, RLock()


@st.cache_resource(show_spinner=False, max_entries=1)
def load_districts(version):
    return ft.load_school_districts(DISTRICTS_PATH)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_explainer(version, _model):
    import shap
    from .prediction import pipeline_of
    return shap.TreeExplainer(pipeline_of(_model)[-1])

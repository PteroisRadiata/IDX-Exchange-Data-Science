"""Validation metrics are from the bundle; optional rows must be generated offline."""
import hashlib
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from idx_exchange_data_science import serving
from idx_exchange_data_science.paths import MODELS_DIR

VALIDATION_PATH=MODELS_DIR/'validation_predictions.csv'
META_PATH=MODELS_DIR/'validation_predictions.json'


def sha256(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@st.cache_data(show_spinner=False,max_entries=2)
def load_validation(version):
    meta=json.loads(META_PATH.read_text())
    if meta['model_sha256']!=sha256(serving.MODEL_PATH) or meta['csv_sha256']!=sha256(VALIDATION_PATH):
        raise ValueError('Validation artifact does not match saved model or CSV.')
    df=pd.read_csv(VALIDATION_PATH)
    if df.empty or not {'actual','predicted','month'}<=set(df.columns) or (df[['actual','predicted']]<=0).any().any() or df[['actual','predicted']].isna().any().any():
        raise ValueError('Invalid validation data.')
    return df


def render(bundle):
    v=bundle['validation']
    st.subheader('Rolling validation performance')
    st.caption(f"Training: {bundle['train_first']:%Y-%m} through {bundle['train_last']:%Y-%m} · {bundle['n_train']:,} rows. "
               f"Validation: {', '.join(bundle['validation_months'])}. Metrics are pooled across evaluated months.")
    cols=st.columns(5)
    for c,(label,value) in zip(cols,[('Median APE',f"{v['median_ape']:.2%}"),('MAPE',f"{v['mape']:.2%}"),
              ('MAE',f"${v['mae']:,.0f}"),('R²',f"{v['r2']:.3f}"),('Within 10%',f"{v['within_10pct']:.1%}")]):
        c.metric(label,value)
    st.caption('Existing backtest trains on earlier close months; it is not a strict listing-date-as-of test. '
               'The training-derived price trim also restricts the evaluation population.')
    if not VALIDATION_PATH.exists() or not META_PATH.exists():
        st.info('Optional error charts: run `python scripts/export_validation.py` offline to generate validation predictions. No retraining occurs inside Streamlit.')
        return
    try:
        version=tuple(p.stat().st_mtime_ns for p in [serving.MODEL_PATH,VALIDATION_PATH,META_PATH])
        df=load_validation(version)
        if set(df.month.astype(str))!=set(bundle['validation_months']):
            raise ValueError('Validation month mismatch.')
    except (ValueError,OSError,KeyError) as exc:
        st.warning(f'Error charts unavailable: {exc}')
        return
    df=df.assign(residual=df.actual-df.predicted,ape=(df.actual-df.predicted).abs()/df.actual*100)
    sample=df.sample(min(5000,len(df)),random_state=42)
    left,right=st.columns(2)
    with left:
        fig=px.scatter(sample,x='actual',y='predicted',opacity=.35,labels={'actual':'Actual ($)','predicted':'Predicted ($)'})
        lo=min(sample.actual.min(),sample.predicted.min()); hi=max(sample.actual.max(),sample.predicted.max())
        fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi,line={'dash':'dash','color':'gray'})
        st.plotly_chart(fig)
    with right:
        st.plotly_chart(px.histogram(df,x='residual',nbins=70,labels={'residual':'Actual − predicted ($)'}))
    st.plotly_chart(px.scatter(sample,x='predicted',y='residual',opacity=.35).add_hline(y=0,line_dash='dash'))
    monthly=df.groupby('month',as_index=False).ape.median()
    st.plotly_chart(px.line(monthly,x='month',y='ape',markers=True,labels={'ape':'Median APE (%)'}))
    st.caption('Scatter plots use a reproducible sample of up to 5,000 rows; histogram and monthly metrics use all validation rows.')

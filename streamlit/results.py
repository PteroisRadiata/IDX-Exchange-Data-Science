"""Display saved prediction results. No prediction or explanation is recomputed here."""
import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from idx_exchange_data_science import features as ft
from idx_exchange_data_science.cleaning import DATE_COL, TARGET
from .prediction import pipeline_of


def money(value):
    return 'Unknown' if pd.isna(value) else f'${value:,.0f}'


def overview(result,bundle,key):
    home=result.row.iloc[0]
    st.subheader(str(home.Address))
    month=ft.listing_months(result.row).iloc[0]
    st.caption(f'Listing month: {month}'+(' · Approximate ZIP location' if result.manual else ' · Historical listing'))
    a,b,c=st.columns(3)
    a.metric('Estimated sale price',money(result.estimate))
    if result.sale is not None:
        b.metric('Recorded sale price',money(result.sale[TARGET]))
        c.metric('Original-details estimate',money(result.original))
        with st.expander('Recorded sale details'):
            st.write(f"Closed: {result.sale[DATE_COL]:%Y-%m-%d} · List price: {money(result.sale['ListPrice'])} · Days on market: {result.sale['DaysOnMarket']}")
        if result.edited:
            st.caption('Edited estimate is a what-if scenario. The recorded sale is not its ground truth.')
        elif result.sale[DATE_COL] <= pd.Timestamp(bundle['train_last']):
            st.caption('This historical sale may have been used in fitting, and the current model may postdate its listing. Not a retrospective out-of-sample test.')
        else:
            st.caption('Recorded sale is for context; use rolling validation for model accuracy.')
    else:
        b.metric('Living area',f'{home.LivingArea:,.0f} sq ft')
        c.metric('Nearby sales',len(result.comparables))
    ranges=bundle['ranges']
    level=st.radio('Empirical price range',sorted(ranges),format_func=lambda v:f'{v:.0%}',
                   horizontal=True,key=f'range_{key}')
    low,high=(result.estimate*r for r in ranges[level])
    st.write(f'**{money(low)} – {money(high)}**')
    st.caption('Historical rolling-validation actual/predicted ratio quantiles; not a guaranteed coverage level for this individual property.')
    fields=['LivingArea','BedroomsTotal','BathroomsTotalInteger','LotSizeSquareFeet','PropertyAge','City',
            'PostalCode','ElementaryDistrict','HighDistrict','HOAFeeMonthly']
    with st.expander('Submitted property details'):
        st.dataframe(pd.DataFrame({'Field':fields,'Value':[str(home.get(f,'Unknown')) if pd.notna(home.get(f)) else 'Unknown' for f in fields]}),hide_index=True)


def map_figure(comps,home):
    fig=go.Figure()
    if not comps.empty:
        hover=[f'{html.escape(str(r.Address))}<br>{money(r[TARGET])}<br>{r.DistanceKm:.2f} km' for _,r in comps.iterrows()]
        fig.add_trace(go.Scattermap(lat=comps.Latitude,lon=comps.Longitude,mode='markers',text=hover,
                          hovertemplate='%{text}<extra></extra>',marker={'size':10,'color':'#64748b'},name='Comparable sales'))
    fig.add_trace(go.Scattermap(lat=[home.Latitude],lon=[home.Longitude],mode='markers',
                   text=[html.escape(str(home.Address))],hovertemplate='%{text}<extra></extra>',
                   marker={'size':17,'color':'#3b5bdb'},name='Subject property'))
    zoom=12 if comps.empty else float(np.clip(13.2-np.log2(max(comps.DistanceKm.max(),0.3)),8,15))
    fig.update_layout(map={'style':'carto-positron','center':{'lat':home.Latitude,'lon':home.Longitude},'zoom':zoom},
                      margin={'l':0,'r':0,'t':0,'b':0},height=380,legend={'orientation':'h'})
    return fig


def comparables(result):
    comps=result.comparables
    home=result.row.iloc[0]
    st.subheader('Property and comparable sales')
    st.caption(f'{ft.COMP_K} nearest eligible sales, closed in the {ft.COMP_LOOKBACK_MONTHS} months before the listing month. '
               'Distance-based comparables are not necessarily structurally similar.')
    if result.manual:
        st.caption('Subject marker is based on median coordinates of sales in the selected ZIP, not the typed address.')
    if pd.notna(home.Latitude) and pd.notna(home.Longitude):
        st.plotly_chart(map_figure(comps,home),config={'scrollZoom':True})
    else:
        st.info('No subject coordinates available; map omitted. The model uses its fitted geographic imputer.')
    if comps.empty:
        st.info('Not enough eligible nearby sales; comparable features may be imputed by the model.')
        return
    a,b,c=st.columns(3)
    a.metric('Median sale price',money(comps[TARGET].median()))
    b.metric('Median $/sq ft',money(comps.PricePerSqft.median()))
    c.metric('Mean distance',f'{comps.DistanceKm.mean():.2f} km')
    table=comps[['Address',DATE_COL,TARGET,'LivingArea','PricePerSqft','DistanceKm']].copy()
    table[DATE_COL]=table[DATE_COL].dt.strftime('%Y-%m-%d')
    st.dataframe(table,hide_index=True,column_config={TARGET:st.column_config.NumberColumn('Sold price',format='dollar'),
                  'PricePerSqft':st.column_config.NumberColumn('Price / sq ft',format='dollar'),
                  'DistanceKm':st.column_config.NumberColumn('Distance (km)',format='%.2f')})


def drivers(explanation,model):
    if explanation is None:
        st.info('Feature explanation unavailable for this prediction.')
        return
    values,base=explanation
    log=hasattr(model,'regressor_')
    top=values.head(8)
    if len(values)>8:
        top=pd.concat([top,pd.Series({'All other features':values.iloc[8:].sum()})])
    frame=top.rename('SHAP').rename_axis('Feature').reset_index()
    frame['Direction']=np.where(frame.SHAP>=0,'Raises estimate','Lowers estimate')
    st.plotly_chart(px.bar(frame,x='SHAP',y='Feature',color='Direction',orientation='h',
                         color_discrete_map={'Raises estimate':'#3b5bdb','Lowers estimate':'#c2410c'},
                         labels={'SHAP':'Contribution to log1p(price)' if log else 'Contribution ($)'}).update_layout(yaxis={'autorange':'reversed'}))
    st.caption(f'Baseline model output: {money(np.expm1(base) if log else base)}. SHAP describes model associations, not causal effects. '
               + ('Contributions add on the log1p(price) scale, not in dollars.' if log else ''))

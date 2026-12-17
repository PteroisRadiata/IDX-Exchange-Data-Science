"""Single-page property search -> explicit submission -> saved result."""
from pathlib import Path
import sys
import hashlib
import inspect
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
for path in [ROOT,ROOT/'src']:
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))
from idx_exchange_data_science import serving, features as ft
from idx_exchange_data_science.cleaning import DATE_COL
from app import resources, prediction, forms, results, diagnostics


def main():
    st.set_page_config(page_title='Home Price Explorer',page_icon='🏠',layout='wide')
    st.title('Home Price Explorer')
    st.caption('IDX Exchange · California single-family residential properties')
    try:
        dv=resources.data_signature()
        mv=resources.signature([serving.MODEL_PATH])
        bundle,lock=resources.load_model(mv)
        homes,index=resources.load_homes(dv)
        inputs=serving.input_columns(bundle['model'])
        missing=inputs-set(homes.columns)
        if missing:
            raise ValueError(f'Missing model columns in sales table: {sorted(missing)}')
    except Exception as exc:
        st.error(f'Cannot initialize dashboard: {exc}')
        st.info('Check the README for required local data, shapefile sidecars, model and environment versions.')
        st.stop()
    version=(dv,mv)
    if st.session_state.get('data_model_version')!=version:
        st.session_state.pop('result',None)
        st.session_state['data_model_version']=version
    st.caption(f'{len(homes):,} historical sales · {homes[DATE_COL].min():%b %Y} – {homes[DATE_COL].max():%b %Y}')
    st.header('1. Find a property')
    mode=st.radio('Input method',['Search historical sales','Enter property manually'],horizontal=True)
    selected=None
    if mode=='Search historical sales':
        live_options={'live':'500ms'} if 'live' in inspect.signature(st.text_input).parameters else {}
        query=st.text_input('Address, city or ZIP',key='address_query',placeholder='123 Main St, Irvine',**live_options)
        if not live_options:
            st.caption('Press Enter or leave the search box to update matches.')
        search_key=(dv,query)
        if st.session_state.get('search_key')!=search_key:
            st.session_state['search_matches']=index.match(query)
            st.session_state['search_key']=search_key
        matches=st.session_state['search_matches']
        if len(query.strip())>=3 and matches.empty:
            st.info('No reliable matches. Check the street number or use manual entry.')
        if not matches.empty:
            labels={i:f"{r.Address} | {r.City} {r.PostalCode} | sold {r.CloseDate:%b %Y} | {r.match_type} ({r.score:.0f})" for i,r in matches.iterrows()}
            token=hashlib.sha1(repr((dv,query)).encode()).hexdigest()[:12]
            selected=st.selectbox('Select the correct sale record',list(labels),index=None,format_func=labels.get,key=f'match_{token}')
            st.caption('Up to 12 matches. Scores measure text similarity, not prediction confidence.')
        else:
            st.caption('Enter at least three characters to search.')
    context=(mode,None if selected is None else str(homes.loc[selected,'ListingKey']))
    if st.session_state.get('context')!=context:
        st.session_state.pop('result',None)
        st.session_state['context']=context
    if selected is not None or mode=='Enter property manually':
        st.header('2. Review property characteristics')
        manual=selected is None
        defaults=prediction.defaults_from(None if manual else homes.loc[selected])
        key='manual' if manual else 'edit_'+context[1]
        zips=sorted(homes.PostalCode.dropna().unique().tolist()) if manual else None
        if manual:
            st.caption(f'Manual estimates use the month after the latest sale ({homes.CloseMonth.max()+1}), with approximate ZIP coordinates. No address geocoding.')
        values=forms.property_form(defaults,inputs,key,zips,st.session_state.get('address_query',''))
        if values is not None:
            st.session_state.pop('result',None)
            try:
                with st.spinner('Preparing features and generating prediction…'):
                    districts=resources.load_districts(resources.district_signature()) if manual else None
                    with lock:
                        result=prediction.predict(homes,bundle['model'],values,selected,districts)
                        explanation=None
                        try:
                            explainer=resources.load_explainer(mv,bundle['model'])
                            explanation=prediction.explain(bundle['model'],explainer,result.row)
                        except Exception as exc:
                            st.session_state['shap_warning']=str(exc)
                        else:
                            st.session_state.pop('shap_warning',None)
                    st.session_state['result']=(result,explanation)
            except Exception as exc:
                st.error(f'Prediction could not be generated: {exc}')
    if 'result' in st.session_state:
        result,explanation=st.session_state['result']
        st.header('3. Prediction results')
        st.caption('Showing the last submitted inputs. Submit the form again to update the estimate.')
        results.overview(result,bundle,context[1] or 'manual')
        try:
            results.comparables(result)
        except Exception as exc:
            st.warning(f'Comparable-sales display unavailable: {exc}')
        with st.expander('What drives this estimate?'):
            results.drivers(explanation,bundle['model'])
            if explanation is None and st.session_state.get('shap_warning'):
                st.caption(st.session_state['shap_warning'])
    st.divider()
    if st.toggle('Show model diagnostics',key='show_diagnostics'):
        diagnostics.render(bundle)


if __name__=='__main__':
    main()

"""Widget layout only; return values only when a form is submitted."""
import streamlit as st
from idx_exchange_data_science import features as ft
from .prediction import FLAGS, FLAG_VALUES


def property_form(defaults, inputs, key, zips=None, address=''):
    manual = zips is not None
    with st.form(key):
        values = {}
        if manual:
            a,b = st.columns([2,1])
            values['Address'] = a.text_input('Address (optional; not geocoded)', value=address)
            values['PostalCode'] = b.selectbox('ZIP code', zips, index=None)
        st.caption('Leave numerical fields blank when unknown. For manual estimates, living area and ZIP are required.')
        cols = st.columns(4)
        for col, (name, label, step) in zip(cols, [('LivingArea','Living area (sq ft)',50),
                ('LotSizeSquareFeet','Lot size (sq ft)',500),('BedroomsTotal','Bedrooms',1),
                ('BathroomsTotalInteger','Bathrooms',1)]):
            values[name] = col.number_input(label, value=defaults[name], step=step)
        cols = st.columns(4)
        for col, (name,label,step) in zip(cols, [('YearBuilt','Year built',1),('GarageSpaces','Garage spaces',1),
                ('ParkingTotal','Parking spaces',1),('HOAFeeMonthly','Monthly HOA ($)',25)]):
            if name!='HOAFeeMonthly' or name in inputs:
                values[name] = col.number_input(label, value=defaults[name], step=step)
        with st.expander('Additional property features'):
            cols=st.columns(3)
            for i,(name,label) in enumerate(FLAGS.items()):
                values[name]=cols[i%3].selectbox(label,list(FLAG_VALUES),index=list(FLAG_VALUES).index(defaults[name]))
            if any(c.startswith('Flooring') for c in inputs):
                values['FlooringUnknown']=st.checkbox('Flooring unknown',value=defaults['FlooringUnknown'])
                values['Flooring']=st.multiselect('Flooring types (empty + known = other)',ft.FLOORING_TYPES,
                                                  default=defaults['Flooring'])
        for name in defaults:
            values.setdefault(name,defaults[name])
        submitted=st.form_submit_button('Generate prediction',type='primary')
    return values if submitted else None

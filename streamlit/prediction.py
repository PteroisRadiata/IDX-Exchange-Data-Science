"""Pure serving helpers. Reuse the team's engineered features and fitted pipeline."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from idx_exchange_data_science import cleaning, features as ft, serving

COUNTS = ['LivingArea','LotSizeSquareFeet','BedroomsTotal','BathroomsTotalInteger','GarageSpaces','ParkingTotal']
FLAGS = {'PoolPrivateYN':'Pool','ViewYN':'View','FireplaceYN':'Fireplace','AttachedGarageYN':'Attached garage',
         'NewConstructionYN':'New construction'}
FLAG_VALUES = {'Yes':1.,'No':0.,'Unknown':np.nan}


def pipeline_of(model):
    return model.regressor_ if isinstance(model, TransformedTargetRegressor) else model


def as_int(value):
    return None if pd.isna(value) else int(round(value))


def defaults_from(home=None):
    if home is None:
        return {**dict.fromkeys(COUNTS+['YearBuilt','HOAFeeMonthly']), **dict.fromkeys(FLAGS,'Unknown'),
                'Flooring':[], 'FlooringUnknown':True}
    return {**{c:as_int(home[c]) for c in COUNTS},
            'YearBuilt':as_int(home[cleaning.DATE_COL].year-home.PropertyAge),
            **{c:{1.:'Yes',0.:'No'}.get(home[c],'Unknown') for c in FLAGS},
            'HOAFeeMonthly':as_int(home.get('HOAFeeMonthly')),
            'Flooring':[t for t in ft.FLOORING_TYPES if home.get('Flooring'+t)==1],
            'FlooringUnknown':bool(home.get('FlooringMissing',1)==1)}


def validate(values, defaults, year_base, manual=False):
    if manual and (not values.get('PostalCode') or not values.get('LivingArea')):
        raise ValueError('Select a ZIP code and enter living area.')
    for c, (low, high) in cleaning.VALID_RANGES.items():
        v = values.get(c)
        if c=='YearBuilt':
            high=min(high,year_base)
        if v is not None and (manual or v!=defaults.get(c)) and not low <= v <= high:
            raise ValueError(f'{c} must be between {low:,} and {high:,}.')
    fee = values.get('HOAFeeMonthly')
    if fee is not None and fee < 0 and (manual or fee!=defaults.get('HOAFeeMonthly')):
        raise ValueError('HOA fee cannot be negative.')
    if values.get('FlooringUnknown') and values.get('Flooring'):
        raise ValueError('Choose flooring types or mark flooring unknown, not both.')


def apply_details(base, values, defaults, year_base):
    row = base.copy(deep=True)
    for c in COUNTS:
        if values[c] != defaults[c]:
            row[c] = np.nan if values[c] is None else float(values[c])
    if values['YearBuilt'] != defaults['YearBuilt']:
        row['PropertyAge'] = np.nan if values['YearBuilt'] is None else float(year_base-values['YearBuilt'])
    for c in FLAGS:
        if values[c]!=defaults[c]:
            row[c] = FLAG_VALUES[values[c]]
    if values.get('HOAFeeMonthly') != defaults.get('HOAFeeMonthly'):
        fee = values['HOAFeeMonthly']
        row['HOAFeeMonthly'] = np.nan if fee is None else float(fee)
        row['HasHOA'] = float(fee is not None and fee>0)
        row['HOAFeeMissing'] = float(fee is None)
    if (values.get('Flooring')!=defaults.get('Flooring') or
            values.get('FlooringUnknown')!=defaults.get('FlooringUnknown')):
        for t in ft.FLOORING_TYPES:
            row['Flooring'+t] = float(not values['FlooringUnknown'] and t in values['Flooring'])
        row['FlooringMissing'] = float(values['FlooringUnknown'])
    if values['LivingArea'] != defaults['LivingArea']:
        row['LogCompImpliedPrice'] = row.LogCompPricePerSqft + np.log(row.LivingArea.where(row.LivingArea>0))
    return row


def mode_or_nan(s):
    modes = s.mode()
    return modes.iloc[0] if len(modes) else np.nan


def new_home(homes, zip_code, address, districts):
    subset = homes[homes.PostalCode==zip_code]
    if subset.empty:
        raise ValueError('ZIP is not present in the sales table.')
    listed = (homes.CloseMonth.max()+1).to_timestamp()
    city = mode_or_nan(subset.City)
    geo = subset.loc[ft.has_coordinates(subset), ['Latitude','Longitude']].median()
    row = pd.DataFrame([{c:np.nan for c in homes.columns}]).assign(
        PostalCode=zip_code, City=city, CountyOrParish=mode_or_nan(subset.CountyOrParish),
        Latitude=geo.Latitude, Longitude=geo.Longitude,
        MLSHighSchoolDistrict=mode_or_nan(subset.MLSHighSchoolDistrict),
        HasHOA=0., HOAFeeMissing=1., FlooringMissing=1.,
        **{'Flooring'+t:0. for t in ft.FLOORING_TYPES},
        **{ft.LISTING_DATE:listed, cleaning.DATE_COL:listed+pd.DateOffset(months=ft.DEFAULT_MONTHS_TO_CLOSE)},
        Address=address.strip() or f'Home in {zip_code}')
    if ft.has_coordinates(row).iloc[0]:
        row = ft.add_school_districts(row, districts)
    return row


@dataclass
class PredictionResult:
    row: pd.DataFrame
    comparables: pd.DataFrame
    estimate: float
    original: float | None
    sale: pd.Series | None
    manual: bool
    edited: bool


def predict(homes, model, values, selected_index=None, districts=None):
    manual = selected_index is None
    sale = None if manual else homes.loc[selected_index].copy()
    defaults = defaults_from(sale)
    base = (new_home(homes, values['PostalCode'], values.get('Address',''), districts) if manual
            else homes.loc[[selected_index]].copy(deep=True))
    year_base = base[cleaning.DATE_COL].iloc[0].year
    validate(values, defaults, year_base, manual)
    comps = ft.find_comparables(homes, base)
    if manual:
        base = base.assign(**ft.comparable_features(comps, np.nan))
    row = apply_details(base, values, defaults, year_base)
    # The fitted preprocessor selects only its inputs; exclude known sale and list prices explicitly.
    required = sorted(serving.input_columns(model))
    missing = set(required)-set(row.columns)
    if missing:
        raise ValueError(f'Model inputs missing: {sorted(missing)}')
    if {'ClosePrice','ListPrice','DaysOnMarket'} & set(required):
        raise ValueError('Unexpected sale-derived inputs in the served model.')
    estimate = float(model.predict(row[required])[0])
    edited = not manual and any(values.get(c)!=defaults.get(c) for c in defaults)
    original = (float(model.predict(base[required])[0]) if edited else estimate) if not manual else None
    if not np.isfinite(estimate) or estimate<=0 or (original is not None and not np.isfinite(original)):
        raise ValueError('Model returned an invalid price.')
    return PredictionResult(row, comps, estimate, original, sale, manual, edited)


def explain(model, explainer, row):
    features = pipeline_of(model)[:-1].transform(row[sorted(serving.input_columns(model))])
    explanation = explainer(features)
    values = pd.Series(explanation.values[0], index=features.columns)
    # Keep raw log1p-dollar SHAP values additive, rather than implying additive dollar contributions.
    return values.reindex(values.abs().sort_values(ascending=False).index), float(np.asarray(explanation.base_values).ravel()[0])

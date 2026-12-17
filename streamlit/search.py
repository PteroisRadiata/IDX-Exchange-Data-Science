"""Rank historical sale records; never silently select an address."""
import re
from dataclasses import dataclass
import pandas as pd
from rapidfuzz import fuzz, process

ABBREVIATIONS = {'street':'st','avenue':'ave','road':'rd','boulevard':'blvd',
                 'drive':'dr','court':'ct','lane':'ln','place':'pl','north':'n',
                 'south':'s','east':'e','west':'w','parkway':'pkwy','terrace':'ter'}


def normalize(value):
    return ' '.join(ABBREVIATIONS.get(t, t) for t in re.findall(r'[a-z0-9]+', str(value).lower()))


@dataclass
class SearchIndex:
    records: pd.DataFrame

    @classmethod
    def build(cls, homes):
        records = homes[['Address','City','PostalCode','CloseDate','ListingKey']].copy()
        records['normalized'] = (records.Address.fillna('') + ' ' + records.City.fillna('') + ' ' +
                                 records.PostalCode.fillna('').astype(str)).map(normalize)
        records['house_number'] = records.Address.fillna('').str.extract(r'^\s*(\d+)', expand=False)
        return cls(records.sort_values('CloseDate', ascending=False, kind='stable'))

    def match(self, query, limit=12, cutoff=70):
        q = normalize(query)
        if len(q) < 3:
            return self.records.iloc[:0].assign(score=pd.Series(dtype=float), match_type=pd.Series(dtype=str))
        tokens = q.split()
        candidates = self.records
        if len(tokens) > 1 and tokens[0].isdigit():
            # A typo in a house number should not silently point at another house.
            candidates = candidates[candidates.house_number.eq(tokens[0]).fillna(False)]
        elif len(tokens) == 1 and re.fullmatch(r'\d{5}', q):
            candidates = candidates[candidates.PostalCode.astype(str).eq(q)]
        if len(tokens) > 1 and re.fullmatch(r'\d{5}', tokens[-1]):
            candidates = candidates[candidates.PostalCode.astype(str).eq(tokens[-1])]
        exact = pd.Series(True, index=candidates.index)
        for token in tokens:
            exact &= candidates.normalized.str.contains(r'(?<!\w)' + re.escape(token) + r'(?!\w)', regex=True)
        direct = candidates[exact].head(limit).assign(score=100., match_type='Exact tokens')
        if len(direct) == limit:
            return direct
        pool = candidates[~exact]
        matches = process.extract(q, pool.normalized.to_dict(), scorer=fuzz.WRatio,
                                  score_cutoff=cutoff, limit=limit-len(direct))
        if not matches:
            return direct
        fuzzy = pool.loc[[m[2] for m in matches]].copy()
        fuzzy['score'] = [m[1] for m in matches]
        fuzzy['match_type'] = 'Fuzzy'
        return pd.concat([direct, fuzzy])

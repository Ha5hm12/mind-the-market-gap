"""01_clean.py - cleaning pipeline for ISSP 2020 Environment IV (ZA7650 v2.0.0).
Usage: python 01_clean.py <path_to_ZA7650_v2-0-0.csv> <output_dir>
Raw ISSP data must NOT be committed to GitHub (GESIS terms of use)."""
import sys, json, numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
KEEP = ['c_alphan','v10','v15','v26','v27','v28','v30','v33','v52','v53',
        'SEX','AGE','EDULEVEL','TOPBOT','URBRURAL','DATEYR','MODE','WEIGHT']
raw = pd.read_csv(src, usecols=KEEP, low_memory=False, encoding='utf-8-sig')
log = {'raw_n': len(raw), 'raw_countries': raw.c_alphan.nunique()}

d = raw.copy()
# 1. ISSP missing codes (-1 not applicable/not asked, -4 no recycling facility, -8 can't choose, -9 no answer)
num = [c for c in KEEP if c not in ('c_alphan','WEIGHT')]
for c in num:
    d.loc[d[c] < 0, c] = np.nan
log['v52_no_facility'] = int((raw.v52 == -4).sum())

# 2. Recode so that higher = more of the construct
d['avoid']  = 5 - d['v53']            # 1 never ... 4 always
d['recycle']= 5 - d['v52']            # 1 never ... 4 always
d['concern']= d['v15']                # 1 not at all ... 5 very concerned
for c in ['v26','v27','v28']:
    d[c+'_r'] = 6 - d[c]              # 1 very unwilling ... 5 very willing
d['wts'] = d[['v26_r','v27_r','v28_r']].mean(axis=1)
d.loc[d[['v26_r','v27_r','v28_r']].notna().sum(axis=1) < 2, 'wts'] = np.nan
d['ineff1'] = 6 - d['v30']            # 5 = strongly agree 'too difficult for someone like me'
d['ineff2'] = 6 - d['v33']            # 5 = strongly agree 'no point unless others do the same'
d['inefficacy'] = d[['ineff1','ineff2']].mean(axis=1)
d.loc[d[['ineff1','ineff2']].notna().sum(axis=1) < 2, 'inefficacy'] = np.nan
d['female'] = (d['SEX'] == 2).astype(float); d.loc[d.SEX.isna(),'female'] = np.nan
d['edu3'] = pd.cut(d['EDULEVEL'], [-1,2,4,8], labels=['low','medium','high'])
d['trust'] = d['v10']

# 3. Reliability
def alpha(df):
    df = df.dropna(); k = df.shape[1]
    return k/(k-1)*(1 - df.var(ddof=1).sum()/df.sum(axis=1).var(ddof=1)), len(df)
log['alpha_wts'], log['alpha_wts_n'] = alpha(d[['v26_r','v27_r','v28_r']])
r = d[['ineff1','ineff2']].dropna().corr().iloc[0,1]
log['ineff_r'] = r; log['ineff_spearman_brown'] = 2*r/(1+r)

# 4. Sample flow (listwise deletion, step by step)
steps = [('Main outcome (v53)',['avoid']),('Concern (v15)',['concern']),
         ('Perceived inefficacy (v30, v33)',['inefficacy']),
         ('Sex and age',['female','AGE']),('Education',['edu3']),('Social position (TOPBOT)',['TOPBOT'])]
flow=[]; cur=d.copy()
flow.append(('Full ISSP 2020 file',len(cur),cur.c_alphan.nunique()))
for name,cols in steps:
    cur = cur.dropna(subset=cols)
    flow.append(('After removing missing: '+name,len(cur),cur.c_alphan.nunique()))
an = cur.copy()
alt = an.dropna(subset=['URBRURAL'])
log['flow'] = flow
log['analytic_n'] = len(an); log['analytic_countries'] = an.c_alphan.nunique()
log['with_urbrural_n'] = len(alt); log['with_urbrural_countries'] = alt.c_alphan.nunique()
log['dropped_pct'] = 100*(1-len(an)/len(d))
log['analytic_min_country'] = an.c_alphan.value_counts().idxmin(), int(an.c_alphan.value_counts().min())
log['analytic_max_country'] = an.c_alphan.value_counts().idxmax(), int(an.c_alphan.value_counts().max())
log['countries_unweighted'] = sorted(raw.groupby('c_alphan').WEIGHT.std().loc[lambda s: s==0].index)
log['zero_weights'] = int((raw.WEIGHT<=1e-5).sum())
log['countries_trust_missing'] = sorted(d.groupby('c_alphan').trust.apply(lambda s: s.isna().all()).loc[lambda s:s].index)
log['topbot_missing_top'] = d[d.TOPBOT.isna()].c_alphan.value_counts().head(3).to_dict()

# 5. Centring for multilevel models (Enders and Tofighi, 2007)
an['concern_cm'] = an.groupby('c_alphan').concern.transform('mean')
an['concern_cwc'] = an['concern'] - an['concern_cm']
an['ineff_cwc'] = an['inefficacy'] - an.groupby('c_alphan').inefficacy.transform('mean')
an['age10'] = (an['AGE'] - an['AGE'].mean())/10
an['topbot_c'] = an['TOPBOT'] - an['TOPBOT'].mean()

# 6. Per-country table
ct = an.groupby('c_alphan').agg(n=('avoid','size'), year=('DATEYR', lambda s: '/'.join(str(int(y)) for y in sorted(s.dropna().unique()))))
ct['raw_n'] = raw.c_alphan.value_counts()
ct['weights'] = np.where(raw.groupby('c_alphan').WEIGHT.std()==0, 'No','Yes')
ct.to_csv(out+'/country_table.csv')
an.to_pickle(out+'/analytic.pkl')
desc = an[['avoid','concern','inefficacy','wts','recycle','AGE','female','TOPBOT']].describe().T
desc.to_csv(out+'/descriptives.csv')
json.dump(log, open(out+'/cleaning_log.json','w'), indent=1, default=str)
print(json.dumps(log, indent=1, default=str)); print(desc.round(2)); print(ct.to_string())

"""05_models.py - main multilevel models (M1-M3), robustness checks, clustering inputs.
Usage: python 05_models.py <output_dir> <path_to_ZA7650_csv>"""
import sys, json, warnings, numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats
warnings.simplefilter('ignore')
out, src = sys.argv[1], sys.argv[2]
an = pd.read_pickle(out+'/analytic.pkl')
R = {}

# ---- country-level data: World Bank WDI NY.GDP.PCAP.PP.KD (constant 2021 int $), accessed Dec 2026
wb = {'AU':{2019:58296,2020:57518,2021:58566,2022:60263,2023:60859},'AT':{2019:64609,2020:60276,2021:62969,2022:65771,2023:64680},
'CH':{2019:81695,2020:79271,2021:83525,2022:85762,2023:85383},'CN':{2019:18821,2020:19215,2021:20843,2022:21499,2023:22687},
'DE':{2019:63378,2020:60774,2021:63154,2022:64346,2023:63613},'DK':{2019:66759,2020:65379,2021:69328,2022:69089,2023:69352},
'ES':{2019:46896,2020:41553,2021:44252,2022:46733,2023:47276},'FI':{2019:56922,2020:55425,2021:56790,2022:56962,2023:55988},
'FR':{2019:53449,2020:49311,2021:52465,2022:53611,2023:54257},'HR':{2019:35277,2020:32522,2021:37196,2022:40177,2023:41678},
'HU':{2019:37663,2020:36120,2021:38887,2022:40445,2023:40333},'IN':{2019:7702,2020:7187,2021:7819,2022:8366,2023:8900},
'IS':{2019:65995,2020:60617,2021:62721,2022:66581,2023:69383},'IT':{2019:49379,2020:45292,2021:49722,2022:52266,2023:52816},
'JP':{2019:46055,2020:44213,2021:45999,2022:46819,2023:47387},'KR':{2019:49792,2020:49375,2021:51760,2022:53366,2023:54115},
'LT':{2019:43304,2020:43527,2021:45910,2022:46091,2023:46788},'NO':{2019:90773,2020:89012,2021:92206,2022:95110,2023:94365},
'NZ':{2019:47392,2020:46326,2021:48202,2022:49843,2023:49593},'PH':{2019:9452,2020:8455,2021:8858,2022:9457,2023:9899},
'RU':{2019:37319,2020:36376,2021:38638,2022:38215,2023:39881},'SK':{2019:37194,2020:36201,2021:38330,2022:38649,2023:39502},
'SI':{2019:44578,2020:42472,2021:45923,2022:47040,2023:48085},'SE':{2019:61071,2020:59458,2021:62191,2022:62545,2023:62123},
'TH':{2019:21280,2020:19950,2021:20237,2022:20768,2023:21245},'US':{2019:69121,2020:67407,2021:71441,2022:72829,2023:74352},
'ZA':{2019:15116,2020:13864,2021:14271,2022:14380,2023:14276}}
# Taiwan: IMF WEO PPPPC (current int $) bridged to WDI base via Korea's WDI/IMF ratio in the same year
imf_tw = {2019:52630.627,2020:57995.999,2021:64701.984,2022:71521.42,2023:74509.039}
imf_kr = {2019:46511.218,2020:47881.49,2021:51922.571,2022:57356.007,2023:60341.844}
wb['TW'] = {y: imf_tw[y]*wb['KR'][y]/imf_kr[y] for y in imf_tw}
main_year = an.groupby('c_alphan').DATEYR.agg(lambda s: int(s.mode().iloc[0]))
cty = pd.DataFrame({'year': main_year})
cty['gdp'] = [wb[c][y] for c, y in cty.year.items()]
cty['lngdp'] = np.log(cty.gdp); cty['lngdp_c'] = cty.lngdp - cty.lngdp.mean()
raw = pd.read_csv(src, usecols=['c_alphan','v10','WEIGHT'], encoding='utf-8-sig')
raw.loc[raw.v10 < 0, 'v10'] = np.nan
cty['trust_raw'] = raw.groupby('c_alphan').v10.mean()
an = an.merge(cty[['gdp','lngdp_c','trust_raw']], left_on='c_alphan', right_index=True)

fx = 'female + age10 + C(edu3) + topbot_c'
def fit(f, data, slope=True, reml=True):
    kw = {'re_formula': '~concern_cwc'} if slope else {}
    best = None
    for meth in (['nm','bfgs'], 'powell', 'lbfgs'):
        try:
            m = smf.mixedlm(f, data, groups=data['c_alphan'], **kw).fit(reml=reml, method=meth, maxiter=5000)
            ok = np.isfinite(m.llf) and np.all(np.isfinite(m.bse_fe)) and float(m.cov_re.iloc[0,0]) > 1e-8
            if ok and (best is None or m.llf > best.llf + 1e-6): best = m
        except Exception: pass
    return best
def tab(m, J, q):
    df = pd.DataFrame({'b': m.fe_params, 'se': m.bse_fe})
    df['p'] = 2*stats.norm.sf(abs(df.b/df.se))
    lvl2 = [i for i in df.index if 'lngdp' in i or 'trust' in i or i == 'concern_cm']
    df.loc[lvl2, 'p'] = 2*stats.t.sf(abs(df.loc[lvl2,'b']/df.loc[lvl2,'se']), J-q-1)
    return df

# ---- M0
m0 = fit('avoid ~ 1', an, slope=False)
R['M0'] = dict(intercept=m0.fe_params.iloc[0], tau00=float(m0.cov_re.iloc[0,0]), sigma2=m0.scale, llf=m0.llf)
R['M0']['icc'] = R['M0']['tau00']/(R['M0']['tau00']+R['M0']['sigma2'])
# ---- M1 random intercept
f1 = f'avoid ~ concern_cwc + concern_cm + ineff_cwc + {fx}'
m1 = fit(f1, an, slope=False)
# ---- M2 random slope
m2 = fit(f1, an, slope=True)
lr = 2*(m2.llf - m1.llf)
R['LR_M1_M2'] = dict(lr=lr, p_mixture=0.5*stats.chi2.sf(lr,1)+0.5*stats.chi2.sf(lr,2))
# ---- M3 cross-level
f3 = f'avoid ~ concern_cwc*ineff_cwc + concern_cwc*lngdp_c + concern_cm + {fx}'
m3 = fit(f3, an, slope=True)
J = an.c_alphan.nunique()
T = {'M1': tab(m1,J,1), 'M2': tab(m2,J,1), 'M3': tab(m3,J,2)}
for k, m in {'M1':m1,'M2':m2,'M3':m3}.items():
    cr = m.cov_re
    R[k] = dict(llf=m.llf, sigma2=m.scale, tau00=float(cr.iloc[0,0]),
                tau11=float(cr.iloc[1,1]) if cr.shape[0]>1 else None,
                tau01=float(cr.iloc[0,1]) if cr.shape[0]>1 else None, converged=m.converged)
# ML fits for AIC comparison
for k, f, s in [('M1',f1,False),('M2',f1,True),('M3',f3,True)]:
    mm = fit(f, an, slope=s, reml=False); R[k]['aic_ml'] = -2*mm.llf + 2*(len(mm.fe_params)+ (1 if not s else 3) + 1)
# proportion of slope variance explained by GDP (M2 vs M3, both include random slope)
R['slope_var_explained_by_M3'] = 1 - R['M3']['tau11']/R['M2']['tau11']
# country slopes (BLUP) from M2
re = pd.DataFrame(m2.random_effects).T
cty['slope'] = m2.fe_params['concern_cwc'] + re['concern_cwc']
cty['intercept_dev'] = re['Group']
# per-country OLS slopes with CI for the caterpillar plot
rows=[]
for c, g in an.groupby('c_alphan'):
    o = smf.ols(f'avoid ~ concern + inefficacy + {fx}', g).fit()
    ci = o.conf_int().loc['concern']; rows.append((c, o.params['concern'], ci[0], ci[1]))
ols = pd.DataFrame(rows, columns=['c','b','lo','hi']).set_index('c'); cty = cty.join(ols.add_prefix('ols_'))
R['ols_slope_range'] = (ols.b.idxmin(), ols.b.min(), ols.b.idxmax(), ols.b.max())
R['n_ols_sig'] = int((ols.lo > 0).sum())
# simple slopes for H3 at +/-1 SD inefficacy
sd_i = an.ineff_cwc.std(); b = m3.fe_params
R['H3_simple'] = dict(sd_ineff=sd_i, low=b['concern_cwc'] - b['concern_cwc:ineff_cwc']*sd_i, high=b['concern_cwc'] + b['concern_cwc:ineff_cwc']*sd_i)
sd_g = cty.lngdp_c.std()
R['H4_simple'] = dict(sd_lngdp=sd_g, low=b['concern_cwc'] - b['concern_cwc:lngdp_c']*sd_g, high=b['concern_cwc'] + b['concern_cwc:lngdp_c']*sd_g)
R['corr_slope_lngdp'] = cty[['slope','lngdp']].corr().iloc[0,1]

# ---- Robustness
rob = {}
key = ['concern_cwc','concern_cwc:ineff_cwc','concern_cwc:lngdp_c']
def grab(m, names, J=28, q=2):
    t = tab(m, J, q); return {n: (t.loc[n,'b'], t.loc[n,'p']) for n in names if n in t.index}
rob['main_M3'] = grab(m3, key)
# (a) ordinal logit, country fixed effects
an['concern_x_ineff'] = an.concern_cwc*an.ineff_cwc; an['concern_x_gdp'] = an.concern_cwc*an.lngdp_c
X = pd.get_dummies(an[['c_alphan','edu3']], drop_first=True, dtype=float)
X = pd.concat([an[['concern_cwc','ineff_cwc','concern_x_ineff','concern_x_gdp','female','age10','topbot_c']], X], axis=1)
om = OrderedModel(an['avoid'].astype(int), X, distr='logit').fit(method='bfgs', disp=False, maxiter=2000)
rob['ordinal_FE'] = {n:(om.params[n], om.pvalues[n]) for n in ['concern_cwc','concern_x_ineff','concern_x_gdp']}
rob['ordinal_FE_OR_concern'] = float(np.exp(om.params['concern_cwc']))
# (b) weighted logit, country dummies, cluster-robust SE
w = an[an.WEIGHT > 0].copy() if 'WEIGHT' in an else None
if w is None:
    wt = pd.read_csv(src, usecols=['WEIGHT'], encoding='utf-8-sig'); an['WEIGHT'] = wt.loc[an.index,'WEIGHT']; w = an[an.WEIGHT > 0].copy()
w['avoid_bin'] = (w.avoid >= 3).astype(int)
w['wn'] = w.WEIGHT / w.groupby('c_alphan').WEIGHT.transform('mean')
gl = smf.glm(f'avoid_bin ~ concern_cwc + ineff_cwc + concern_x_ineff + concern_x_gdp + C(c_alphan) + {fx}', w,
             family=sm.families.Binomial(), freq_weights=w.wn).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(w.c_alphan)[0]})
rob['weighted_logit'] = {n:(gl.params[n], gl.pvalues[n]) for n in ['concern_cwc','concern_x_ineff','concern_x_gdp']}
rob['weighted_logit_n'] = int(len(w))
# (c) leave-one-country-out
loco = []
for c in sorted(an.c_alphan.unique()):
    d = an[an.c_alphan != c]
    d = d.assign(lngdp_c = d.lngdp_c - cty.drop(c).lngdp.mean() + cty.lngdp.mean())
    mm = fit(f3, d, slope=True); t = tab(mm, 27, 2)
    loco.append((c,)+tuple(t.loc[n,'b'] for n in key)+tuple(t.loc[n,'p'] for n in key))
loco = pd.DataFrame(loco, columns=['dropped','b_concern','b_h3','b_h4','p_concern','p_h3','p_h4']); loco.to_csv(out+'/loco.csv', index=False)
rob['loco'] = {'concern_range': (loco.b_concern.min(), loco.b_concern.max()), 'h3_range': (loco.b_h3.min(), loco.b_h3.max()),
               'h3_all_sig': bool((loco.p_h3 < .05).all()), 'h4_range': (loco.b_h4.min(), loco.b_h4.max()),
               'h4_n_sig': int((loco.p_h4 < .05).sum()), 'h4_max_p': loco.p_h4.max(), 'h4_min_p': loco.p_h4.min(),
               'h4_drop_when_sig': loco.loc[loco.p_h4<.05,'dropped'].tolist(), 'h4_drop_when_ns': loco.loc[loco.p_h4>=.05,'dropped'].tolist()}
# (d) 27 countries, + urban/rural and mode
d = an.dropna(subset=['URBRURAL']).copy()
mm = fit(f3 + ' + C(URBRURAL) + C(MODE)', d, slope=True); rob['urb_mode_27'] = grab(mm, key, 27, 2)
# (e) trust instead of GDP (China not asked)
d = an.dropna(subset=['trust_raw']).copy(); tc = d.groupby('c_alphan').trust_raw.first()
d['trust_c'] = d.trust_raw - tc.mean(); d['trust_c'] = d['trust_c']/tc.std()
mm = fit(f'avoid ~ concern_cwc*ineff_cwc + concern_cwc*trust_c + concern_cm + {fx}', d, slope=True)
rob['trust_27'] = grab(mm, ['concern_cwc','concern_cwc:ineff_cwc','concern_cwc:trust_c'], 27, 2)
# (f) inefficacy items separately
for it in ['ineff1','ineff2']:
    d = an.copy(); d[it+'_cwc'] = d[it] - d.groupby('c_alphan')[it].transform('mean')
    mm = fit(f'avoid ~ concern_cwc*{it}_cwc + concern_cwc*lngdp_c + concern_cm + {fx}', d, slope=True)
    rob[it] = grab(mm, ['concern_cwc', f'concern_cwc:{it}_cwc', 'concern_cwc:lngdp_c'])
# (g) secondary outcomes (M2)
for y in ['recycle','wts']:
    d = an.dropna(subset=[y]); f = f'{y} ~ concern_cwc + concern_cm + ineff_cwc + {fx}'
    a = fit(f, d, slope=False); bb = fit(f, d, slope=True); l = 2*(bb.llf-a.llf)
    rob['sec_'+y] = dict(n=len(d), b=bb.fe_params['concern_cwc'], se=bb.bse_fe['concern_cwc'], tau11=float(bb.cov_re.iloc[1,1]),
                         lr=l, p=0.5*stats.chi2.sf(l,1)+0.5*stats.chi2.sf(l,2))
R['rob'] = rob

# ---- descriptives: weighted country means for clustering
an['wd'] = an.WEIGHT.where(an.WEIGHT > 0)
def wmean(g, v):
    gg = g.dropna(subset=[v]); ww = gg.wd.fillna(1.0); return np.average(gg[v], weights=ww)
for v in ['concern','avoid','wts','inefficacy']:
    cty['m_'+v] = an.groupby('c_alphan').apply(lambda g: wmean(g, v))
cty.to_csv(out+'/country_level.csv')
for k, t in T.items(): t.to_csv(out+f'/table_{k}.csv')
json.dump(R, open(out+'/models.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float)); print(T['M3'].round(4)); print(cty.round(3).to_string())

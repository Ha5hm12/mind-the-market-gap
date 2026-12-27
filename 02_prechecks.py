"""02_prechecks.py - pre-modelling checks: ICC from null model, random-slope convergence."""
import sys, warnings, json, pandas as pd, numpy as np
import statsmodels.formula.api as smf
an = pd.read_pickle(sys.argv[1]+'/analytic.pkl')
res={}
rho = an.groupby('c_alphan')[['concern','avoid']].apply(lambda g: g.corr('spearman').iloc[0,1]).sort_values()
res['rho_overall']=an[['concern','avoid']].corr('spearman').iloc[0,1]
res['rho_min']=(rho.index[0], rho.iloc[0]); res['rho_max']=(rho.index[-1], rho.iloc[-1])
for y in ['avoid','recycle','wts']:
    dd=an.dropna(subset=[y])
    m=smf.mixedlm(f'{y} ~ 1', dd, groups=dd['c_alphan']).fit(reml=True)
    tau=float(m.cov_re.iloc[0,0]); s2=m.scale; res[f'icc_{y}']=tau/(tau+s2)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    f='avoid ~ concern_cwc + concern_cm + ineff_cwc + female + age10 + C(edu3) + topbot_c'
    m1=smf.mixedlm(f, an, groups=an['c_alphan']).fit(reml=True)
    m2=smf.mixedlm(f, an, groups=an['c_alphan'], re_formula='~concern_cwc').fit(reml=True)
    res['warnings']=[str(x.message)[:120] for x in w]
res['m1_converged']=m1.converged; res['m2_converged']=m2.converged
res['lr_slope']=2*(m2.llf-m1.llf)
print(json.dumps(res, indent=1, default=str)); print(rho.round(2).to_string())
json.dump(res, open(sys.argv[1]+'/prechecks.json','w'), indent=1, default=str)

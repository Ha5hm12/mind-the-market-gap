import sys, warnings, pandas as pd, statsmodels.formula.api as smf
an = pd.read_pickle(sys.argv[1]+'/analytic.pkl')
f='avoid ~ concern_cwc + concern_cm + ineff_cwc + female + age10 + C(edu3) + topbot_c'
for name,kw in [('m1',{}),('m2',{'re_formula':'~concern_cwc'})]:
  for meth in ['lbfgs','powell']:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        m=smf.mixedlm(f, an, groups=an['c_alphan'], **kw).fit(reml=True, method=meth)
    print(name, meth, round(m.llf,2), m.cov_re.round(4).values.tolist(), [str(x.message)[:60] for x in w])

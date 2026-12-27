"""07_figures_ch4.py - Chapter 4 figures."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.edgecolor':'#c2c2c2','axes.labelcolor':'#333','xtick.color':'#444','ytick.color':'#444'})
BLUE='#257de0'; GREY='#b8b8b8'; INK='#222'
names={'AT':'Austria','AU':'Australia','CH':'Switzerland','CN':'China','DE':'Germany','DK':'Denmark','ES':'Spain','FI':'Finland','FR':'France','HR':'Croatia','HU':'Hungary','IN':'India','IS':'Iceland','IT':'Italy','JP':'Japan','KR':'South Korea','LT':'Lithuania','NO':'Norway','NZ':'New Zealand','PH':'Philippines','RU':'Russia','SE':'Sweden','SI':'Slovenia','SK':'Slovakia','TH':'Thailand','TW':'Taiwan','US':'United States','ZA':'South Africa'}
c = pd.read_csv(out+'/country_clusters.csv', index_col=0)
def clean(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(color='#e7e7e7', lw=0.6); ax.set_axisbelow(True)
# Fig 4.1 caterpillar
d = c.sort_values('ols_b')
fig, ax = plt.subplots(figsize=(7.5, 7.8)); y = np.arange(len(d))
ax.hlines(y, d.ols_lo, d.ols_hi, color=GREY, lw=2)
ax.plot(d.ols_b, y, 'o', color=BLUE, ms=7, label='Country estimate with 95% CI')
ax.axvline(0.180, color=INK, ls='--', lw=1); ax.text(0.183, len(d)-0.6, 'Average slope (M2) = 0.18', fontsize=9, color=INK)
ax.axvline(0, color='#c2c2c2', lw=1)
ax.set_yticks(y); ax.set_yticklabels([names[i] for i in d.index], fontsize=9)
ax.set_xlabel('Change in avoiding products (1–4) per one-point rise in concern'); clean(ax)
fig.savefig(out+'/fig4_1.png', dpi=300, bbox_inches='tight'); plt.close()
# Fig 4.2 slope vs log GDP
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(c.gdp, c.slope, s=60, color=BLUE, edgecolor='white', lw=1.5, zorder=3)
x = np.log(c.gdp); b = np.polyfit(x, c.slope, 1); xs = np.linspace(x.min(), x.max(), 50)
ax.plot(np.exp(xs), b[0]*xs+b[1], color=INK, lw=1.2, ls='--')
ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks([10000,20000,40000,80000]); ax.set_xticklabels(['$10k','$20k','$40k','$80k'])
off = {'HU':(5,-10),'SK':(5,4),'PH':(5,4),'IN':(5,-10),'ZA':(5,4),'TH':(5,4),'KR':(5,-10),'JP':(5,-10),'FR':(5,4),'ES':(5,4),'NZ':(-62,4),'AU':(5,4),'CN':(5,4),'NO':(-10,6)}
for i, r in c.iterrows():
    if i in off: ax.annotate(names[i], (r.gdp, r.slope), xytext=off[i], textcoords='offset points', fontsize=8.5, color=INK)
ax.set_xlabel('GDP per capita, PPP (constant 2021 international $, log scale)'); ax.set_ylabel('Country concern slope (M2)')
ax.text(0.02, 0.95, 'r = %.2f' % np.corrcoef(x, c.slope)[0,1], transform=ax.transAxes, fontsize=10, color=INK); clean(ax)
fig.savefig(out+'/fig4_2.png', dpi=300, bbox_inches='tight'); plt.close()
# Fig 4.3 cluster small multiples (k=5)
order = {}  # map raw label -> named segment by membership
seg = {'FR':'S1 Ready markets','CH':'S2 Committed markets','SE':'S3 Mainstream converters','HU':'S4 Latent markets','ZA':'S5 Low-readiness markets'}
for k, v in seg.items(): order[c.loc[k,'cl5']] = v
c['segment'] = c.cl5.map(order)
c[['segment']].to_csv(out+'/segments.csv')
fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True)
for ax, s in zip(axes.flat, sorted(set(order.values()))):
    m = c.segment == s
    ax.scatter(c.m_concern[~m], c.slope[~m], s=22, color='#d4d4d4', zorder=2)
    ax.scatter(c.m_concern[m], c.slope[m], s=55, color=BLUE, edgecolor='white', lw=1.5, zorder=3)
    for i, r in c[m].iterrows():
        dx, dy = {'NO':(-14,5),'US':(3,5),'DK':(4,3),'IS':(4,-9),'TW':(5,-2),'FI':(-14,-10),'SE':(3,-10),'AT':(4,2),'CN':(-14,3),'KR':(4,3),'DE':(-14,4),'CH':(4,-8),'NZ':(4,3),'AU':(-15,-9)}.get(i,(4,3))
        ax.annotate(i, (r.m_concern, r.slope), xytext=(dx,dy), textcoords='offset points', fontsize=8, color=INK)
    ax.set_title(s, fontsize=10, color=INK, loc='left'); clean(ax)
axes.flat[-1].axis('off')
for ax in axes[1]: ax.set_xlabel('Mean concern (1–5)')
for ax in axes[:,0]: ax.set_ylabel('Concern slope')
fig.subplots_adjust(wspace=0.15, hspace=0.3); fig.savefig(out+'/fig4_3.png', dpi=300, bbox_inches='tight'); plt.close()

import sys, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
out=sys.argv[1]
plt.rcParams['font.family']='DejaVu Serif'
NAVY='#1f3a5f'; GREY='#6b7280'; LIGHT='#e8eef5'
def box(ax,x,y,w,h,txt,fc=LIGHT,ec=NAVY,fs=11,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.03',fc=fc,ec=ec,lw=1.4))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal',color='#111')
def arrow(ax,a,b,style='-|>',ls='-',c=NAVY):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=16,lw=1.6,color=c,linestyle=ls))
# Figure 2.1 conceptual model
fig,ax=plt.subplots(figsize=(9,5.2)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
ax.add_patch(FancyBboxPatch((0.15,0.15),9.7,3.95,boxstyle='round,pad=0.02',fc='white',ec=GREY,lw=1,ls='--'))
ax.text(0.35,3.85,'Individual level (respondents, N = 38,857)',fontsize=10,color=GREY,style='italic')
box(ax,0.5,1.6,2.6,1.1,'Environmental\nconcern',bold=True)
box(ax,6.7,1.5,3.0,1.3,'Sustainable\nconsumption\n(avoiding products for\nenvironmental reasons)',bold=True,fs=9.5)
arrow(ax,(3.1,2.15),(6.7,2.15)); ax.text(3.9,2.3,'H1 (+)',ha='center',fontsize=11,weight='bold',color=NAVY)
box(ax,3.75,0.35,2.5,0.85,'Perceived inefficacy',fs=10)
arrow(ax,(5.0,1.2),(5.0,2.1)); ax.text(5.15,1.45,'H3 (–)',fontsize=10,weight='bold',color=NAVY)
ax.text(8.2,0.75,'Controls: sex, age, education,\nsocial position',ha='center',fontsize=9,color=GREY)
ax.text(0.35,5.7,'Country level (28 countries)',fontsize=10,color=GREY,style='italic')
box(ax,3.4,4.5,3.2,1.0,'National context\nGDP per capita (PPP)',fs=10)
arrow(ax,(5.0,4.5),(5.0,2.2)); ax.text(5.15,3.3,'H4 (+)',fontsize=10,weight='bold',color=NAVY)
ax.text(5.0,2.55,'H2: slope varies across countries',ha='center',fontsize=9.5,style='italic',color=NAVY)
fig.savefig(out+'/fig2_1.png',dpi=300,bbox_inches='tight'); plt.close()
# Figure 3.1 pipeline
fig,ax=plt.subplots(figsize=(10,3.2)); ax.set_xlim(0,10.4); ax.set_ylim(0,3.2); ax.axis('off')
st=[('1. Data\npreparation','Recoding, reliability,\nlistwise deletion,\ncentring'),
    ('2. Descriptive\nanalysis','Weighted country\nmeans, correlations'),
    ('3. Multilevel\nmodels','M0 null (ICC)\nM1 random intercept\nM2 random slope\nM3 cross-level'),
    ('4. Robustness\nchecks','Ordinal logit, leave-\none-country-out,\nweighted logit'),
    ('5. Market\nsegmentation','Ward clustering\nof 28 countries,\nsilhouette scores')]
for i,(t,s) in enumerate(st):
    x=0.1+i*2.08
    box(ax,x,1.9,1.75,1.0,t,fc=NAVY,ec=NAVY,fs=10,bold=True); ax.texts[-1].set_color('white')
    ax.text(x+0.875,1.15,s,ha='center',va='center',fontsize=8.5,color='#111')
    if i<4: arrow(ax,(x+1.78,2.4),(x+2.06,2.4))
ax.text(0.1,0.2,'Python 3.13: pandas, statsmodels (MixedLM, OrderedModel, GLM), scikit-learn, matplotlib  |  code on GitHub',fontsize=8.5,color=GREY)
fig.savefig(out+'/fig3_1.png',dpi=300,bbox_inches='tight'); plt.close()
# Figure 3.2 sample by country
ct=pd.read_csv(out+'/country_table.csv',index_col=0)
names={'AT':'Austria','AU':'Australia','CH':'Switzerland','CN':'China','DE':'Germany','DK':'Denmark','ES':'Spain','FI':'Finland','FR':'France','HR':'Croatia','HU':'Hungary','IN':'India','IS':'Iceland','IT':'Italy','JP':'Japan','KR':'South Korea','LT':'Lithuania','NO':'Norway','NZ':'New Zealand','PH':'Philippines','RU':'Russia','SE':'Sweden','SI':'Slovenia','SK':'Slovakia','TH':'Thailand','TW':'Taiwan','US':'United States','ZA':'South Africa'}
ct.index=[names[i] for i in ct.index]; ct=ct.sort_values('n')
fig,ax=plt.subplots(figsize=(8,7.5))
ax.barh(ct.index,ct.raw_n,color='#cbd5e1',label='Original ISSP sample')
ax.barh(ct.index,ct.n,color=NAVY,label='Analytic sample')
ax.set_xlabel('Respondents'); ax.legend(frameon=False,loc='lower right')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.tick_params(labelsize=9)
fig.savefig(out+'/fig3_2.png',dpi=300,bbox_inches='tight'); plt.close()

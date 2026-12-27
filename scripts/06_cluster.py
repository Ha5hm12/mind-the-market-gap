"""06_cluster.py - Ward clustering of 28 countries on green-market indicators."""
import sys, json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
out = sys.argv[1]
c = pd.read_csv(out+'/country_level.csv', index_col=0)
ind = ['m_concern','m_avoid','m_wts','slope']
Z = StandardScaler().fit_transform(c[ind])
R = {'silhouette': {}}
labs = {}
for k in range(2, 6):
    l = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(Z)
    labs[k] = l; R['silhouette'][k] = float(silhouette_score(Z, l))
kbest = max(R['silhouette'], key=R['silhouette'].get); R['k_best'] = kbest
for k in labs: R[f'sizes_k{k}'] = sorted(np.bincount(labs[k]).tolist(), reverse=True)
# stability: drop one country, re-cluster, compare with full solution
for k in (2, 5):
    aris = []
    for i in range(len(c)):
        keep = np.arange(len(c)) != i
        Zi = StandardScaler().fit_transform(c[ind].values[keep])
        li = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(Zi)
        aris.append(adjusted_rand_score(labs[k][keep], li))
    R[f'ari_k{k}'] = dict(mean=float(np.mean(aris)), min=float(np.min(aris)))
for k in (2, 3, 4, 5):
    c[f'cl{k}'] = labs[k]
c.to_csv(out+'/country_clusters.csv')
for k in (kbest, 3, 4):
    print('k=',k); print(c.groupby(f'cl{k}')[ind+['gdp','m_inefficacy']].mean().round(3)); print(c.groupby(f'cl{k}').apply(lambda g: ', '.join(g.index)).to_string())
json.dump(R, open(out+'/clusters.json','w'), indent=1); print(json.dumps(R, indent=1))

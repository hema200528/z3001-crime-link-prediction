"""Reachability and truncated Katz on the offender graph + space-time edges (Section 4.1, Table 2, Figure 2).
For each 2020 test pair (true / random / hard), BFS distance (<= 4 hops) from the new crime, and
Katz_4(v,u) = sum_{l=1..4} beta^l (A^l)_{vu},  beta = 0.5 / lambda_max(A)."""
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.metrics import roc_auc_score, average_precision_score
from data import load, split, make_pairs
from models import st_edges

crimes, E, edges = load(); n = len(crimes)
o20, n20 = split(crimes, 2020)
te = make_pairs(crimes, edges, o20, n20)              # 1 true : 5 random
th = make_pairs(crimes, edges, o20, n20, hard=True)   # 1 true : 5 from the 50 nearest older crimes
off = edges[o20[edges[:, 0]] & o20[edges[:, 1]]]      # offender edges known before 2020 only

def adj(k):
    e = off if k == 0 else np.vstack([off, st_edges(crimes, k=k)])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    return A

def bfs_dist(A, src, maxd=4):
    d = np.full(n, 99, np.int8); d[src] = 0; front = np.array([src])
    for step in range(1, maxd + 1):
        nb = np.unique(A[front].indices); nb = nb[d[nb] == 99]
        d[nb] = step; front = nb
        if len(front) == 0: break
    return d

rows, katz = [], []
for k in [0, 5, 10, 20]:
    A = adj(k)
    lam = eigsh(A, k=1, which='LA', return_eigenvectors=False)[0] if A.nnz else 1.0
    beta = 0.5 / lam
    for test, P in [('normal', te), ('hard', th)]:
        dist = np.empty(len(P), int); kz = np.zeros(len(P))
        for v, grp in P.groupby('new'):
            d = bfs_dist(A, v); idx = grp.index.values; dist[idx] = d[grp.old.values]
            x = np.zeros(n); x[v] = 1.0; acc = np.zeros(n)
            for l in range(1, 5):
                x = A @ x * beta; acc += x
            kz[idx] = acc[grp.old.values]
        for lab, m in [('real', P.label.values == 1), ('fake', P.label.values == 0)]:
            dd = dist[m]
            rows.append(dict(k=k, test=test, label=lab, le2=(dd <= 2).mean(), le4=(dd <= 4).mean()))
        katz.append(dict(k=k, test=test, AUC=roc_auc_score(P.label, kz), AP=average_precision_score(P.label, kz)))
    print('k =', k, 'done', flush=True)

R = pd.DataFrame(rows); K = pd.DataFrame(katz)
# reachability ceiling (Proposition 3), using the independence approximation
for t in ['normal', 'hard']:
    for k in [0, 5, 10, 20]:
        rp = R[(R.k == k) & (R.test == t) & (R.label == 'real')].le4.iloc[0]
        rm = R[(R.k == k) & (R.test == t) & (R.label == 'fake')].le4.iloc[0]
        K.loc[(K.k == k) & (K.test == t), 'ceiling'] = rp + 0.5 * (1 - rp) * (1 - rm)
R.to_csv('reach_dist.csv', index=False); K.to_csv('reach_katz.csv', index=False)
print(R.round(3).to_string()); print(K.round(3).to_string())

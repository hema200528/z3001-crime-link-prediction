"""Full search for the ST-GNN and the offender-only GNN exactly as in the pair test (models_v2.py), 3 seeds."""
"""Full search for DEAL and the (ST-)GNN, same protocol as our final model:
each 2020 crime with >=1 true link is ranked against ALL crimes before 2020.
Training exactly as in the pair test (DEAL: offender links before 2020; GNN: 2019 pairs, random fakes).
Mean over seeds 0, 1, 2."""
import pickle, time, sys
import numpy as np, pandas as pd, torch
from data import load, split, make_pairs
from features import pair_features
from models_v2 import node_features, st_edges, graph_for, train_stgnn, stgnn_scores
from sklearn.metrics import roc_auc_score, average_precision_score
torch.set_num_threads(2)
t0 = time.time()
crimes, E, edges = load()
n = len(crimes)
o19, n19 = split(crimes, 2019); o20, n20 = split(crimes, 2020)
tr = make_pairs(crimes, edges, o19, n19)
for k, v in pair_features(crimes, E, edges, o19, tr).items(): tr[k] = v

old = np.where(o20)[0]; N = len(old); pos = -np.ones(n, int); pos[old] = np.arange(N)
nbr = [[] for _ in range(n)]
for a, b in edges: nbr[a].append(b); nbr[b].append(a)
Q = [v for v in np.where(n20)[0] if any(o20[u] for u in nbr[v])]
truth = {v: np.array([pos[u] for u in nbr[v] if o20[u]]) for v in Q}
print('queries', len(Q), 'candidates', N, f'{time.time()-t0:.0f}s', flush=True)

XY = crimes[['x', 'y']].values; T = crimes.t.values
def ranks_from(score_fn, bs=64):
    """score_fn(batch of query ids) -> (B, N) scores. Returns first-true rank and all true ranks per query."""
    out = []
    for s in range(0, len(Q), bs):
        b = Q[s:s + bs]; S = score_fn(np.array(b))
        for i, v in enumerate(b):
            t = truth[v]; out.append((S[i][None, :] > S[i][t][:, None]).sum(1) + 1)
    return out

K = [1, 5, 10, 20, 50, 100]
def summarize(rows):
    first = np.array([r.min() for r in rows]); allr = np.concatenate(rows)
    d = {f'Hits@{k}': (first <= k).mean() for k in K}
    d.update({'Recall@10': (allr <= 10).mean(), 'Recall@50': (allr <= 50).mean(),
              'MRR': (1 / first).mean(), 'median rank': float(np.median(first))})
    return d


te = make_pairs(crimes, edges, o20, n20)
for k, v in pair_features(crimes, E, edges, o20, te).items(): te[k] = v
TYv = np.asarray(crimes.type.astype(str).values, dtype=object)
TXT = ["case_summary", "stolen_items_description", "victim_testimony"]
EO = {k: E[k][old] for k in TXT}
results = {}
X = node_features(crimes, E, place_time=True)
stE = st_edges(crimes, k=10); none = np.zeros((0, 2), dtype=int)
for name, S in [('ST-GNN (offender + space-time edges)', stE), ('GNN, offender edges only', none)]:
    A_tr, A_te = graph_for(n, edges, o19, S), graph_for(n, edges, o20, S)
    per_seed = []
    for sd in [0, 1, 2]:
        m = train_stgnn(X, *A_tr, tr, seed=sd); m.eval()
        ps = stgnn_scores(m, X, *A_te, te)
        with torch.no_grad(): H = m.encode(X, *A_te); Ho = H[old]
        def fn(b, H=H, Ho=Ho, m=m):
            with torch.no_grad():
                hv = H[b]
                d = np.linalg.norm(XY[b][:, None, :] - XY[old][None, :, :], axis=2)
                da = np.abs(T[b][:, None] - T[old][None, :])
                cs = [E[k][b] @ EO[k].T for k in TXT]
                pf = np.stack([np.log1p(d * 100), np.log1p(da / 30), (TYv[b][:, None] == TYv[old][None, :]).astype(float)] + cs, -1)
                pf = torch.tensor(pf, dtype=torch.float32)
                return m.dec(torch.cat([hv[:, None, :] * Ho[None], (hv[:, None, :] - Ho[None]).abs(), pf], -1)).squeeze(-1).numpy()
        r = summarize(ranks_from(fn, bs=8)); r['pair_AUC'] = roc_auc_score(te.label, ps); r['pair_AP'] = average_precision_score(te.label, ps)
        per_seed.append(r)
        print(name, sd, {k: round(v, 3) for k, v in r.items()}, f'{time.time()-t0:.0f}s', flush=True)
    results[name] = pd.DataFrame(per_seed).mean()
R = pd.DataFrame(results).T; R.to_csv('fullsearch_gnn_v2.csv'); print(R.round(3).to_string())

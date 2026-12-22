"""Full search for DEAL (text only, and with place and time), same protocol as our final model:
each 2020 crime with >=1 true link is ranked against ALL crimes before 2020.
Trained exactly as in the pair test (offender links before 2020).
Mean over seeds 0, 1, 2."""
import pickle, time, sys
import numpy as np, pandas as pd, torch
from data import load, split, make_pairs
from features import pair_features
from models import node_features, train_deal
torch.set_num_threads(2)
t0 = time.time()
crimes, E, edges = load()
n = len(crimes)
o19, n19 = split(crimes, 2019); o20, n20 = split(crimes, 2020)
tr = make_pairs(crimes, edges, o19, n19)
for k, v in pair_features(crimes, E, edges, o19, tr).items(): tr[k] = v
pickle.dump(dict(crimes=crimes, E=E, edges=edges, tr=tr), open('prep.pkl', 'wb'))   # used by fs2.py / fs3.py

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

results = {}
# ---------------- DEAL ----------------
train_edges = edges[o20[edges[:, 0]] & o20[edges[:, 1]]]
for pt, name in [(False, 'DEAL, text only (authors\' approach)'), (True, 'DEAL + place & time')]:
    X = node_features(crimes, E, place_time=pt)
    per_seed = []
    for sd in [0, 1, 2]:
        m = train_deal(X, train_edges, old, n, seed=sd)
        with torch.no_grad():
            A = torch.nn.functional.normalize(m.att(X), dim=1)
            S_old = torch.nn.functional.normalize(m.struct.weight[old], dim=1)
            A_old = A[old]
        def fn(b, A=A, A_old=A_old, S_old=S_old):
            av = A[b]
            return (0.5 * av @ A_old.T + 0.5 * av @ S_old.T).numpy()
        per_seed.append(summarize(ranks_from(fn)))
        print(name, sd, {k: round(v, 3) for k, v in per_seed[-1].items()}, f'{time.time()-t0:.0f}s', flush=True)
    results[name] = pd.DataFrame(per_seed).mean()

R = pd.DataFrame(results).T
R.to_csv('fullsearch_deal.csv'); print(R.round(3).to_string()); print('done', f'{time.time()-t0:.0f}s')

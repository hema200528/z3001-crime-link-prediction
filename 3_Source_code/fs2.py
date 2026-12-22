"""Full-search ranking models. Train on year Y-2 queries, validate on Y-1, test on 2020.
Each query = a new crime of year Y with >=1 true link to an older crime; candidates = ALL older crimes."""
import json, ast, pickle, time, warnings, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from features import TIME_SCALE_DAYS
warnings.filterwarnings('ignore')

P = pickle.load(open('prep.pkl', 'rb'))
crimes, E, edges = P['crimes'], P['E'], P['edges']
n = len(crimes)
XY = crimes[['x', 'y']].values.astype(np.float64); T = crimes.t.values
TY = np.asarray(crimes.type.astype(str).values, dtype=object)
YR = crimes.date.dt.year.values
ST = np.c_[XY, T / TIME_SCALE_DAYS]
TXT = ["case_summary", "stolen_items_description", "victim_testimony"]
A_all = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr(); A_all = A_all + A_all.T

FEATS = ["cos_case", "cos_items", "cos_victim", "same_type", "distance", "days_apart", "st_hits", "tx_hits",
         "logrank_st", "logrank_case", "logrank_items", "logrank_victim", "log_degree"]
BASE = FEATS[:8]          # the features of our earlier pair model

class Year:
    """Everything needed to score queries of one year against all older crimes."""
    def __init__(self, y):
        self.old = np.where(YR < y)[0]; N = self.N = len(self.old)
        pos = -np.ones(n, int); pos[self.old] = np.arange(N)
        m = (YR[edges[:, 0]] < y) & (YR[edges[:, 1]] < y); eo = edges[m]
        A = sp.coo_matrix((np.ones(len(eo)), (pos[eo[:, 0]], pos[eo[:, 1]])), shape=(N, N)).tocsr(); A = A + A.T
        self.deg = np.log1p(np.asarray(A.sum(1)).ravel()).astype(np.float32)
        self.A1 = ((A + sp.identity(N, format='csr')) > 0).astype(np.float32)
        self.q = [v for v in np.where(YR == y)[0] if (YR[A_all[v].indices] < y).any()]
        self.truth = {v: pos[[u for u in A_all[v].indices if YR[u] < y]] for v in self.q}
        self.nn_st = NearestNeighbors(n_neighbors=10).fit(ST[self.old])
        self.nn_tx = NearestNeighbors(n_neighbors=10).fit(E['case_summary'][self.old])
        self.EO = {k: E[k][self.old] for k in TXT}
    def features(self, b):
        b = np.asarray(b); B = len(b); N = self.N; o = self.old
        F = np.empty((B, N, len(FEATS)), np.float32)
        for j, k in enumerate(TXT): F[:, :, j] = E[k][b] @ self.EO[k].T
        F[:, :, 3] = TY[b][:, None] == TY[o][None, :]
        F[:, :, 4] = np.sqrt(((XY[b][:, None, :] - XY[o][None, :, :]) ** 2).sum(-1))
        F[:, :, 5] = np.abs(T[b][:, None] - T[o][None, :])
        for j, nnm, X in [(6, self.nn_st, ST), (7, self.nn_tx, E['case_summary'])]:
            W = nnm.kneighbors(X[b], return_distance=False)
            S = sp.csr_matrix((np.ones(W.size), (np.repeat(np.arange(B), W.shape[1]), W.ravel())), shape=(B, N))
            F[:, :, j] = (S @ self.A1).toarray()
        std = np.sqrt(((ST[b][:, None, :] - ST[o][None, :, :]) ** 2).sum(-1))
        for j, key in [(8, -std), (9, F[:, :, 0]), (10, F[:, :, 1]), (11, F[:, :, 2])]:
            r = np.empty((B, N), np.float32)
            idx = np.argsort(-key, axis=1)
            np.put_along_axis(r, idx, np.arange(1, N + 1, dtype=np.float32)[None, :].repeat(B, 0), axis=1)
            F[:, :, j] = np.log(r)
        F[:, :, 12] = self.deg[None, :]
        return F

def training_set(Y, n_rand=30, n_st=30, n_tx=15, pool=300, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for s in range(0, len(Y.q), 16):
        b = Y.q[s:s + 16]; F = Y.features(b)
        for i, v in enumerate(b):
            t = set(Y.truth[v]); negs = set()
            negs |= set(rng.choice(Y.N, n_rand, replace=False))
            near = np.argsort(F[i, :, 8])[:pool]; negs |= set(rng.choice(near, n_st, replace=False))
            neart = np.argsort(F[i, :, 9])[:pool]; negs |= set(rng.choice(neart, n_tx, replace=False))
            negs -= t
            for u in t: rows.append(np.r_[F[i, u], 1, v])
            for u in negs: rows.append(np.r_[F[i, u], 0, v])
    D = pd.DataFrame(np.array(rows), columns=FEATS + ['label', 'q'])
    return D

def evaluate(Y, scorers, keep_top=None):
    """scorers: name -> function(F) returning (B,N) scores. Returns ranks per query and top lists."""
    out = {k: [] for k in scorers}; tops = {}
    for s in range(0, len(Y.q), 16):
        b = Y.q[s:s + 16]; F = Y.features(b)
        for name, f in scorers.items():
            Sc = f(F)
            for i, v in enumerate(b):
                sc = Sc[i]; t = Y.truth[v]
                out[name].append((v, (sc[None, :] > sc[t][:, None]).sum(1) + 1))
                if name == keep_top:
                    o = np.argsort(-sc)[:10]; tops[v] = (o, sc[o])
    return out, tops

K = [1, 5, 10, 20, 50, 100]
def summarize(rows):
    first = np.array([r.min() for _, r in rows]); allr = np.concatenate([r for _, r in rows])
    d = {f'Hits@{k}': (first <= k).mean() for k in K}
    d.update({'Recall@10': (allr <= 10).mean(), 'Recall@50': (allr <= 50).mean(), 'MRR': (1 / first).mean(), 'median rank': float(np.median(first))})
    return d

def hgb(D, cols, it=400):
    return HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(D[cols], D.label)

def as_scorer(m, cols):
    ci = [FEATS.index(c) for c in cols]
    return lambda F: m.predict_proba(F[:, :, ci].reshape(-1, len(ci)))[:, 1].reshape(F.shape[0], F.shape[1])

if __name__ == '__main__':
    t0 = time.time()
    Y18, Y19, Y20 = Year(2018), Year(2019), Year(2020)
    print('queries', len(Y18.q), len(Y19.q), len(Y20.q), f'{time.time()-t0:.0f}s', flush=True)
    D18 = training_set(Y18); D19 = training_set(Y19)
    print('train rows', len(D18), len(D19), f'{time.time()-t0:.0f}s', flush=True)
    pickle.dump(dict(D18=D18, D19=D19), open('fs2_train.pkl', 'wb'))

    # --- validation: train on 2018 queries, rank 2019 queries ---
    cand = {"A: earlier pair features": BASE,
            "B: + rank features": BASE + FEATS[8:12],
            "C: + rank + offender activity": FEATS}
    vm = {k: hgb(D18, c) for k, c in cand.items()}
    val, _ = evaluate(Y19, {k: as_scorer(vm[k], cand[k]) for k in cand})
    vres = pd.DataFrame({k: summarize(v) for k, v in val.items()}).T
    vres.to_csv('fs2_validation.csv'); print('VALIDATION (2019)\n', vres.round(3).to_string(), flush=True)
    best = vres['MRR'].idxmax(); print('chosen:', best, flush=True)

    # confidence calibration on validation: P(top-1 correct | top-1 score)
    _, vtops = evaluate(Y19, {best: as_scorer(vm[best], cand[best])}, keep_top=best)
    vs = np.array([vtops[v][1][0] for v in Y19.q]); vc = np.array([vtops[v][0][0] in set(Y19.truth[v]) for v in Y19.q])
    iso = IsotonicRegression(out_of_bounds='clip').fit(vs, vc)

    # --- test: train on 2018+2019 queries, rank 2020 queries ---
    Dtr = pd.concat([D18, D19], ignore_index=True)
    final = hgb(Dtr, cand[best])
    others = {k: hgb(Dtr, c) for k, c in cand.items() if k != best}
    scorers = {best: as_scorer(final, cand[best]), **{k: as_scorer(m, cand[k]) for k, m in others.items()},
               "Nearest in place & time": lambda F: -F[:, :, 8], "Most similar report text": lambda F: F[:, :, 0]}
    test, tops = evaluate(Y20, scorers, keep_top=best)
    tres = pd.DataFrame({k: summarize(v) for k, v in test.items()}).T
    m_true = np.array([len(Y20.truth[v]) for v in Y20.q]); N = Y20.N
    rnd = {f'Hits@{k}': np.mean(1 - (1 - m_true / N) ** k) for k in K}
    rnd.update({'Recall@10': 10 / N, 'Recall@50': 50 / N, 'MRR': float(np.sum(1 / np.arange(1, N + 1)) / N), 'median rank': N / 2})
    tres.loc['Random guess'] = pd.Series(rnd)
    tres.to_csv('fs2_test.csv'); print('TEST (2020)\n', tres.round(3).to_string(), flush=True)

    # confidence on test
    ts = np.array([tops[v][1][0] for v in Y20.q]); tc = np.array([tops[v][0][0] in set(Y20.truth[v]) for v in Y20.q])
    conf = iso.predict(ts)
    cb = pd.DataFrame({'conf': conf, 'correct': tc})
    cb['bucket'] = pd.cut(cb.conf, [0, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
    ctab = cb.groupby('bucket', observed=True).agg(queries=('correct', 'size'), predicted=('conf', 'mean'), actual=('correct', 'mean'))
    ctab.to_csv('fs2_confidence.csv'); print(ctab, flush=True)

    # per crime type
    fr = dict(test[best])
    ty = pd.DataFrame([(TY[v], fr[v].min()) for v in Y20.q], columns=['type', 'first'])
    bt = ty.groupby('type').agg(queries=('first', 'size'), **{f'Hits@{k}': ('first', lambda x, k=k: (x <= k).mean()) for k in [1, 5, 10, 50]})
    bt.to_csv('fs2_bytype.csv'); print(bt, flush=True)

    # suspects
    d = json.load(open('repo/datasets/preprocessed/israel_lea_inp_burglary_v2_crime_id_network.json'))
    oid = [set(ast.literal_eval(x['list_oid']) if isinstance(x['list_oid'], str) else x['list_oid']) for x in d['nodes']]
    known = set().union(*[oid[i] for i in Y20.old]); rows = []
    for v in Y20.q:
        tgt = oid[v] & known
        if not tgt: continue
        o, _ = tops[v]; r = {}
        for k in [1, 5, 10]:
            sus = set().union(*[oid[Y20.old[j]] for j in o[:k]])
            r[f'suspect_hit@{k}'] = bool(sus & tgt); r[f'n_suspects@{k}'] = len(sus)
        rows.append(r)
    su = pd.DataFrame(rows).mean(); su['queries'] = len(rows); su.to_csv('fs2_suspects.csv'); print(su, flush=True)

    imp = pd.Series(dict(zip(cand[best], [0] * len(cand[best]))))
    pickle.dump(dict(test=test, tops=tops, truth=Y20.truth, q=Y20.q, old=Y20.old, best=best, cols=cand[best],
                     conf=conf, correct=tc), open('fs2_results.pkl', 'wb'))
    pickle.dump(dict(model=final, cols=cand[best], iso=iso), open('fs2_final_model.pkl', 'wb'))
    print('done', f'{time.time()-t0:.0f}s')

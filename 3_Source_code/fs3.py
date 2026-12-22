"""Full search v3: offender-group features (aggregate over the 1-hop offender neighbourhood of each old crime),
random vs mined hard negatives, HGB classifier vs LightGBM LambdaRank. Validate 2018->2019, test (2018+2019)->2020."""
import json, ast, pickle, time, warnings, sys
import numpy as np, pandas as pd, scipy.sparse as sp
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
import fs2
from fs2 import Year, E, ST, XY, T, TY, TXT, summarize, K
warnings.filterwarnings('ignore')

GF = ["g_min_dist", "g_min_days", "g_min_st", "g_max_case", "g_max_items", "g_size", "logrank_gst"]
FEATS = fs2.FEATS + GF
BASE = fs2.BASE

class Year3(Year):
    def __init__(self, y):
        super().__init__(y)
        A1 = self.A1.tocsr(); A1.sort_indices()
        self.ip, self.ix = A1.indptr, A1.indices
        self.gsize = np.log(np.diff(self.ip)).astype(np.float32)
    def gmin(self, M):   # M: (B,N) -> min over N1(u) for each u
        return np.minimum.reduceat(M[:, self.ix], self.ip[:-1], axis=1)
    def features(self, b):
        F0 = super().features(b); B, N, _ = F0.shape; b = np.asarray(b); o = self.old
        G = np.empty((B, N, len(GF)), np.float32)
        D = F0[:, :, 4]; Dd = F0[:, :, 5]
        Dst = np.sqrt(((ST[b][:, None, :] - ST[o][None, :, :]) ** 2).sum(-1)).astype(np.float32)
        G[:, :, 0] = self.gmin(D); G[:, :, 1] = self.gmin(Dd); G[:, :, 2] = self.gmin(Dst)
        G[:, :, 3] = -self.gmin(-F0[:, :, 0]); G[:, :, 4] = -self.gmin(-F0[:, :, 1])
        G[:, :, 5] = self.gsize[None, :]
        r = np.empty((B, N), np.float32); idx = np.argsort(G[:, :, 2], axis=1)
        np.put_along_axis(r, idx, np.arange(1, N + 1, dtype=np.float32)[None, :].repeat(B, 0), axis=1)
        G[:, :, 6] = np.log(r)
        return np.concatenate([F0, G], axis=2)

def sample(Y, n_rand=100, n_near=0, model=None, cols=None, n_hard=0, seed=0):
    rng = np.random.default_rng(seed); X, yv, qid = [], [], []
    for s in range(0, len(Y.q), 16):
        b = Y.q[s:s + 16]; F = Y.features(b)
        if model is not None:
            ci = [FEATS.index(c) for c in cols]; Sc = predict(model, F[:, :, ci].reshape(-1, len(ci))).reshape(len(b), Y.N)
        for i, v in enumerate(b):
            t = set(Y.truth[v]); negs = set(rng.choice(Y.N, n_rand, replace=False))
            if n_near: negs |= set(rng.choice(np.argsort(F[i, :, FEATS.index('g_min_st')])[:300], n_near, replace=False))
            if model is not None:
                top = [u for u in np.argsort(-Sc[i])[:n_hard + len(t)] if u not in t][:n_hard]; negs |= set(top)
            negs -= t; us = list(t) + list(negs)
            X.append(F[i, us]); yv += [1] * len(t) + [0] * len(negs); qid += [v] * len(us)
    return np.concatenate(X), np.array(yv), np.array(qid)

def predict(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, 'predict_proba') else m.predict(X)

def fit(kind, X, y, q, cols):
    ci = [FEATS.index(c) for c in cols]; Xs = X[:, ci]
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(Xs, y)
    _, cnt = np.unique(q, return_counts=True)            # q is already grouped contiguously
    order = np.unique(q, return_index=True)[1]; grp = cnt[np.argsort(order)]
    return lgb.LGBMRanker(objective='lambdarank', n_estimators=500, learning_rate=0.05, num_leaves=31,
                          min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          lambdarank_truncation_level=50, random_state=0, verbose=-1).fit(Xs, y, group=grp)

def scorer(m, cols):
    ci = [FEATS.index(c) for c in cols]
    return lambda F: predict(m, F[:, :, ci].reshape(-1, len(ci))).reshape(F.shape[0], F.shape[1])

def evaluate(Y, scorers, keep_top=None):
    out = {k: [] for k in scorers}; tops = {}
    for s in range(0, len(Y.q), 16):
        b = Y.q[s:s + 16]; F = Y.features(b)
        for name, f in scorers.items():
            Sc = f(F)
            for i, v in enumerate(b):
                sc = Sc[i]; t = Y.truth[v]
                out[name].append((v, (sc[None, :] > sc[t][:, None]).sum(1) + 1))
                if name == keep_top: o = np.argsort(-sc)[:10]; tops[v] = (o, sc[o])
    return out, tops

if __name__ == '__main__':
    t0 = time.time(); stage = sys.argv[1] if len(sys.argv) > 1 else 'val'
    Y18, Y19 = Year3(2018), Year3(2019)
    if stage == 'val':
        X, y, q = sample(Y18, n_rand=100)
        Xn, yn, qn = sample(Y18, n_rand=100, n_near=50)
        print('sampled', X.shape, Xn.shape, f'{time.time()-t0:.0f}s', flush=True)
        cfg = {
            "R1 hgb random, pair feats": ('hgb', X, y, q, BASE),
            "R2 hgb random, all feats": ('hgb', X, y, q, FEATS),
            "R3 hgb random, pair+group": ('hgb', X, y, q, BASE + GF),
            "R4 lambdarank random, all": ('rank', X, y, q, FEATS),
            "R5 lambdarank random+near, all": ('rank', Xn, yn, qn, FEATS),
        }
        M = {k: fit(*v) for k, v in cfg.items()}
        print('fitted', f'{time.time()-t0:.0f}s', flush=True)
        # hard-negative mining round on top of R4
        Xh, yh, qh = sample(Y18, n_rand=100, model=M["R4 lambdarank random, all"], cols=FEATS, n_hard=50)
        M["R6 lambdarank + mined hard negs"] = fit('rank', Xh, yh, qh, FEATS); cfg["R6 lambdarank + mined hard negs"] = (None, None, None, None, FEATS)
        print('mined', f'{time.time()-t0:.0f}s', flush=True)
        sc = {k: scorer(M[k], cfg[k][4]) for k in M}
        sc["Nearest in place & time"] = lambda F: -F[:, :, FEATS.index('logrank_st')]
        sc["Nearest offender group in place & time"] = lambda F: -F[:, :, FEATS.index('g_min_st')]
        res, _ = evaluate(Y19, sc)
        R = pd.DataFrame({k: summarize(v) for k, v in res.items()}).T
        R.to_csv('fs3_validation.csv'); print(R.round(3).to_string()); print('done', f'{time.time()-t0:.0f}s')

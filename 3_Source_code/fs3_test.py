"""Final test: chosen config (LambdaRank, random negatives, all features) trained on 2018+2019 queries, ranked on 2020.
Also: ablations, baselines, confidence calibrated on 2019 validation, per type, suspects, feature importance."""
import json, ast, pickle, time, warnings
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from fs3 import Year3, sample, fit, scorer, evaluate, FEATS, BASE, GF, summarize, K, TY
import fs2
warnings.filterwarnings('ignore')
t0 = time.time()
Y18, Y19, Y20 = Year3(2018), Year3(2019), Year3(2020)
RANKF = fs2.FEATS[8:12]
CFG = {"Final: LambdaRank, all features": FEATS,
       "  - without offender-group features": BASE + RANKF + ['log_degree'],
       "  - without rank features": BASE + GF + ['log_degree'],
       "  - pair features only": BASE}

# 1) confidence calibration on validation (train 2018 -> 2019)
X, y, q = sample(Y18, n_rand=100)
mv = fit('rank', X, y, q, FEATS)
_, vt = evaluate(Y19, {'v': scorer(mv, FEATS)}, keep_top='v')
vs = np.array([vt[v][1][0] for v in Y19.q]); vc = np.array([vt[v][0][0] in set(Y19.truth[v]) for v in Y19.q])
iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(vs, vc)
v5 = np.array([vt[v][1][0] - vt[v][1][4] for v in Y19.q])
print('calibration fitted', f'{time.time()-t0:.0f}s', flush=True)

# 2) final training on 2018+2019, test on 2020
X19, y19, q19 = sample(Y19, n_rand=100)
Xa, ya, qa = np.concatenate([X, X19]), np.concatenate([y, y19]), np.concatenate([q, q19 + 10**6])
M = {k: fit('rank', Xa, ya, qa, c) for k, c in CFG.items()}
M["Earlier model: trees, pair features"] = fit('hgb', Xa, ya, qa, BASE); CFG["Earlier model: trees, pair features"] = BASE
sc = {k: scorer(M[k], CFG[k]) for k in M}
sc["Nearest in place & time"] = lambda F: -F[:, :, FEATS.index('logrank_st')]
sc["Most similar report text"] = lambda F: F[:, :, FEATS.index('cos_case')]
best = "Final: LambdaRank, all features"
res, tops = evaluate(Y20, sc, keep_top=best)
R = pd.DataFrame({k: summarize(v) for k, v in res.items()}).T
m_true = np.array([len(Y20.truth[v]) for v in Y20.q]); N = Y20.N
rnd = {f'Hits@{k}': np.mean(1 - (1 - m_true / N) ** k) for k in K}
rnd.update({'Recall@10': 10 / N, 'Recall@50': 50 / N, 'MRR': float(np.sum(1 / np.arange(1, N + 1)) / N), 'median rank': N / 2})
R.loc['Random guess'] = pd.Series(rnd)
R.to_csv('final_fullsearch_test.csv'); print(R.round(3).to_string(), flush=True)

# 3) confidence on test (calibrated with 2019)
ts = np.array([tops[v][1][0] for v in Y20.q]); tc = np.array([tops[v][0][0] in set(Y20.truth[v]) for v in Y20.q])
t5 = np.array([any(u in set(Y20.truth[v]) for u in tops[v][0][:5]) for v in Y20.q])
conf = iso.predict(ts)
qs = np.quantile(conf, [0, .5, .8, .9, .95, 1.0])
cb = pd.DataFrame({'conf': conf, 'top1': tc, 'top5': t5, 'score': ts})
cb['band'] = pd.qcut(cb.score, [0, .5, .8, .9, .95, 1.0], labels=['bottom 50%', '50–80%', '80–90%', '90–95%', 'top 5%'])
C = cb.groupby('band', observed=True).agg(queries=('top1', 'size'), predicted_conf=('conf', 'mean'), top1_correct=('top1', 'mean'), top5_correct=('top5', 'mean'))
C.to_csv('final_confidence.csv'); print(C, flush=True)
print('Brier', np.mean((conf - tc) ** 2), 'mean conf', conf.mean(), 'actual', tc.mean(), flush=True)

# 4) per crime type
fr = dict(res[best])
ty = pd.DataFrame([(TY[v], fr[v].min()) for v in Y20.q], columns=['type', 'first'])
BT = ty.groupby('type').agg(queries=('first', 'size'), **{f'Hits@{k}': ('first', lambda x, k=k: (x <= k).mean()) for k in [1, 5, 10, 50]})
BT.to_csv('final_bytype.csv'); print(BT, flush=True)

# 5) suspects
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
S = pd.DataFrame(rows).mean(); S['queries'] = len(rows); S.to_csv('final_suspects.csv'); print(S, flush=True)

# 6) importance
imp = pd.Series(M[best].booster_.feature_importance('gain'), index=CFG[best]).sort_values(ascending=False)
(imp / imp.sum()).to_csv('final_importance.csv'); print((imp / imp.sum()).round(3), flush=True)
pickle.dump(dict(res=res, tops=tops, truth=Y20.truth, q=Y20.q, old=Y20.old, conf=conf, top1=tc), open('final_results.pkl', 'wb'))
M[best].booster_.save_model('final_lambdarank.txt'); pickle.dump(iso, open('final_calibrator.pkl', 'wb'))
print('done', f'{time.time()-t0:.0f}s')

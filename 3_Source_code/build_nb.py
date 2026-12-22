import nbformat as nbf, re, sys
nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
strip_doc = lambda s: re.sub(r'^"""[\s\S]*?"""\n', "", s)
data_src = strip_doc(open("data.py").read())
feat_src = open("features.py").read().replace("from data import adjacency\n", "")
models_src = strip_doc(open("models.py").read())
# make ST-GNN v2 the clean default: richer pair inputs + deeper decoder
models_src = models_src.replace(
"""        self.dec = nn.Sequential(nn.Linear(2 * h + 2, 64), nn.ReLU(), nn.Linear(64, 1))""",
"""        self.dec = nn.Sequential(nn.Linear(2 * h + 6, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))""")
models_src = models_src.replace(
"""    pf = np.c_[pairs.distance.values * 10, pairs.days_apart.values / 1000.0]""",
"""    pf = np.c_[np.log1p(pairs.distance.values * 100), np.log1p(pairs.days_apart.values / 30), pairs.same_type.values,
               pairs.cos_case_summary.values, pairs.cos_stolen_items_description.values, pairs.cos_victim_testimony.values]""")
models_src = models_src.replace("def train_stgnn(X, A_off, A_st, train_pairs, epochs=150,", "def train_stgnn(X, A_off, A_st, train_pairs, epochs=400,")
models_src = models_src.replace("Decoder: MLP on [h_v * h_u, |h_v - h_u|, distance, days apart].",
                                "Decoder: MLP on [h_v * h_u, |h_v - h_u|, log distance, log days, same type, 3 text cosines].")

md("""
# Z3001 project: place and time in criminal link prediction (final experiments)

**Task (inductive):** link a *new* crime, which has no offender links yet, to the older crimes committed by the same offender.
**Data:** authors' Israeli burglary crime network (Ahmadi et al., 2023): 23,385 crimes, 42,607 shared-offender edges.
**Split:** train on 2019 crimes vs older crimes; test on 2020 crimes vs older crimes. Each real link gets 5 fake candidates (random), or, in the **hard test**, 5 fake candidates from the 50 nearest older crimes.

Models compared on exactly the same pairs:
1. **Gradient-boosted trees** on pair clues (ours)
2. **DEAL**, the authors' inductive model (re-implemented from Hao et al., 2020; the authors' repository does not include its code)
3. **ST-GNN**, a spatio-temporal graph model (new): a crime graph with offender edges **and space-time edges**, plus a GraphSAGE encoder

Each model is run with text only and with place and time added. Runtime in Colab: about 20–40 min on CPU (DEAL and the GNN take the longest).
""")
code("""
!git clone -q --depth 1 https://github.com/erichoang/criminal-network-visualization repo
SEEDS = [0, 1, 2]          # DEAL and GNN are averaged over these seeds
""")
code("""
import json, ast, time, pickle
import numpy as np, pandas as pd, matplotlib.pyplot as plt, networkx as nx
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
""")
md("## 1. Data and split")
code(data_src)
code("""
crimes, E, edges = load()
o19, n19 = split(crimes, 2019); o20, n20 = split(crimes, 2020)
tr  = make_pairs(crimes, edges, o19, n19)              # train, random fakes
trh = make_pairs(crimes, edges, o19, n19, hard=True)   # train, hard fakes (for the hard test)
te  = make_pairs(crimes, edges, o20, n20)              # test
th  = make_pairs(crimes, edges, o20, n20, hard=True)   # hard test
print(len(crimes), "crimes,", len(edges), "edges")
for name, p in [("train", tr), ("test", te)]:
    print(f"{name}: {len(p)} pairs, {p.label.sum()} real links, {p[p.label==1].new.nunique()} new crimes")
""")
md("## 2. Pair clues (for the trees)")
code(feat_src)
code("""
for df, o in [(tr, o19), (trh, o19), (te, o20), (th, o20)]:
    for k, v in pair_features(crimes, E, edges, o, df).items():
        df[k] = v
def evaluate(model, sn, sh):
    return dict(model=model, AUC=roc_auc_score(te.label, sn), AP=average_precision_score(te.label, sn),
                hard_AUC=roc_auc_score(th.label, sh), hard_AP=average_precision_score(th.label, sh))
results = []
""")
md("## 3. Gradient-boosted trees (ours)")
code("""
TEXT = ["cos_case_summary", "cos_stolen_items_description", "cos_victim_testimony", "same_type"]
tree_sets = {"Trees (text)": TEXT,
             "Trees + place & time": TEXT + ["distance", "days_apart"],
             "Trees + place & time + shortcuts": TEXT + ["distance", "days_apart", "st_shortcut_hits", "text_shortcut_hits"]}
for name, cols in tree_sets.items():
    fit = lambda d: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(d[cols], d.label)
    m, mh = fit(tr), fit(trh)
    r = evaluate(name, m.predict_proba(te[cols])[:, 1], mh.predict_proba(th[cols])[:, 1])
    results.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
""")
md("""
## 4. DEAL and the spatio-temporal graph model

**DEAL** (Hao et al., 2020) learns two vectors per crime: an *attribute* vector from its features (works for new crimes) and a *structure* vector from the graph (only for known crimes). Ranking losses train both views and align them. A new crime is scored against an old crime with `lam * cos(a_v, a_u) + (1 - lam) * cos(a_v, s_u)`. DEAL is trained on the shared-offender edges among crimes before 2020.

**ST-GNN** puts every crime in one graph with two edge types. **Offender edges** join crimes that share an offender (known crimes only). **Space-time edges** join each crime to its 10 nearest earlier crimes in (x, y, t). A new crime therefore has neighbours even before any offender is known.
""")
code(models_src)
md("### 4a. DEAL (text only, and with place and time)")
code("""
known = np.where(o20)[0]
train_edges = edges[o20[edges[:, 0]] & o20[edges[:, 1]]]
for pt in [False, True]:
    X = node_features(crimes, E, place_time=pt)
    for sd in SEEDS:
        m = train_deal(X, train_edges, known, len(crimes), seed=sd)
        r = evaluate("DEAL + place & time" if pt else "DEAL (text)", deal_scores(m, X, te), deal_scores(m, X, th))
        r["seed"] = sd; results.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
""")
md("### 4b. ST-GNN, and the same GNN without space-time edges (ablation)")
code("""
n = len(crimes)
X = node_features(crimes, E, place_time=True)
stE = st_edges(crimes, k=10)
none = np.zeros((0, 2), dtype=int)
for name, S in [("ST-GNN (offender + space-time edges)", stE), ("GNN, offender edges only", none)]:
    A_tr, A_te = graph_for(n, edges, o19, S), graph_for(n, edges, o20, S)   # known offender links: before 2019 / before 2020
    for sd in SEEDS:
        m  = train_stgnn(X, *A_tr, tr,  seed=sd)
        mh = train_stgnn(X, *A_tr, trh, seed=sd)
        r = evaluate(name, stgnn_scores(m, X, *A_te, te), stgnn_scores(mh, X, *A_te, th))
        r["seed"] = sd; results.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
""")
md("## 5. Final comparison (mean over seeds)")
code("""
res = pd.DataFrame(results)
final = res.groupby("model", sort=False)[["AUC", "AP", "hard_AUC", "hard_AP"]].mean().round(3)
print(final.to_string()); final.to_csv("final_comparison.csv")

ax = final[["AUC", "AP", "hard_AUC", "hard_AP"]].plot.barh(figsize=(9, 6), color=["#A8674C", "#D9BBA6", "#5A4135", "#C9AC9A"])
ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_xlabel("score (random guess: AUC 0.5, AP 0.17)")
ax.set_title("Linking a new crime to older crimes, 2020 test"); plt.tight_layout(); plt.savefig("comparison.png", dpi=150); plt.show()
""")
md("## 6. Other crime types (A, B, C) with the trees")
code("""
cols = tree_sets["Trees + place & time"]
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
m_text = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[TEXT], tr.label)
m.fit(tr[cols], tr.label)
te["new_type"] = crimes.type.values[te.new.values]
rows = []
for t, g in te.groupby("new_type"):
    st, sp = m_text.predict_proba(g[TEXT])[:, 1], m.predict_proba(g[cols])[:, 1]
    rows.append(dict(type=t, real_links=int(g.label.sum()), AUC_text=roc_auc_score(g.label, st), AUC_place_time=roc_auc_score(g.label, sp),
                     AP_text=average_precision_score(g.label, st), AP_place_time=average_precision_score(g.label, sp)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
""")
md("## 7. A second crime network: St. Louis (Moreno), no place or time available")
code("""
B = nx.Graph(); people = set()
for line in open("repo/datasets/preprocessed/moreno_crime.json"):
    if not line.startswith("{"): continue
    o = json.loads(line)
    if o["type"] == "node":
        B.add_node(o["id"])
        if o["properties"]["type"] == "person": people.add(o["id"])
    else:
        B.add_edge(o["source"], o["target"])
G = nx.bipartite.projected_graph(B, list(people)); G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
print(G.number_of_nodes(), "people,", G.number_of_edges(), "edges")
scores = {}
for seed in range(5):
    rng = np.random.default_rng(seed); Ed = list(G.edges()); rng.shuffle(Ed); k = len(Ed) // 10
    hid = Ed[:k]; Gt = G.copy(); Gt.remove_edges_from(hid); nodes = list(G); neg = set()
    while len(neg) < k:
        a, b = rng.choice(len(nodes), 2, replace=False)
        if not G.has_edge(nodes[a], nodes[b]): neg.add((nodes[a], nodes[b]))
    for name, f in [("Jaccard", nx.jaccard_coefficient), ("Adamic-Adar", nx.adamic_adar_index), ("Resource allocation", nx.resource_allocation_index)]:
        s = [x for _, _, x in f(Gt, hid + list(neg))]
        scores.setdefault(name, []).append(roc_auc_score([1] * k + [0] * k, s))
print({k: round(np.mean(v), 3) for k, v in scores.items()})
""")
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "Final_experiments_place_time_ST_GNN.ipynb")
print("cells", len(C))

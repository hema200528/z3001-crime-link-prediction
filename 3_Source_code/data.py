"""Shared data pipeline: crimes, split, pairs (same protocol as our earlier Colab)."""
import json, ast
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

PATH = "repo/datasets/preprocessed/israel_lea_inp_burglary_v2_crime_id_network.json"

def as_obj(v):
    return ast.literal_eval(v) if isinstance(v, str) else v

def load():
    d = json.load(open(PATH))
    nodes = d["nodes"]
    ids = [n["id"] for n in nodes]
    idx = {c: i for i, c in enumerate(ids)}
    def emb(key):
        def vec(v):
            v = as_obj(v) if isinstance(v, str) and v.strip().startswith("[") else None
            return v if v is not None and len(v) == 64 else [0.0] * 64   # missing text -> zero vector
        E = np.array([vec(n[key]) for n in nodes], dtype=np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        return E
    crimes = pd.DataFrame({
        "id": ids,
        "x": [n["x_coordinate"] for n in nodes],
        "y": [n["y_coordinate"] for n in nodes],
        "date": pd.to_datetime([n["date"] for n in nodes]),
        "type": [n["crime_type"] for n in nodes],
    })
    crimes["t"] = (crimes.date - crimes.date.min()).dt.days.astype(float)
    E = {k: emb("emb_" + k) for k in ["case_summary", "stolen_items_description", "victim_testimony"]}
    edges = set()
    for l in d["links"]:
        a, b = idx[l["source"]], idx[l["target"]]
        if a != b:
            edges.add((min(a, b), max(a, b)))
    edges = np.array(sorted(edges))
    return crimes, E, edges

def split(crimes, year):
    is_new = (crimes.date.dt.year == year).values
    is_old = (crimes.date.dt.year < year).values
    return is_old, is_new

def adjacency(n, edges, mask=None):
    nbr = [set() for _ in range(n)]
    for a, b in edges:
        if mask is None or (mask[a] and mask[b]):
            nbr[a].add(b); nbr[b].add(a)
    return nbr

def make_pairs(crimes, edges, is_old, is_new, neg_per_pos=5, hard=False, pool=50, seed=0):
    """One group per real (new, old) link: the real pair + neg_per_pos fake old crimes."""
    rng = np.random.default_rng(seed)
    n = len(crimes)
    nbr = adjacency(n, edges)
    old_idx = np.where(is_old)[0]
    XY = crimes[["x", "y"]].values
    if hard:
        nn = NearestNeighbors(n_neighbors=pool).fit(XY[old_idx])
    rows = []
    for v in np.where(is_new)[0]:
        pos = [u for u in nbr[v] if is_old[u]]
        if not pos:
            continue
        cand = None
        if hard:
            cand = old_idx[nn.kneighbors(XY[v:v + 1], return_distance=False)[0]]
            cand = [u for u in cand if u not in nbr[v]]
        for u in pos:
            rows.append((v, u, 1))
            if hard:
                k = min(neg_per_pos, len(cand))
                negs = rng.choice(cand, size=k, replace=False) if k else []
            else:
                negs = []
                while len(negs) < neg_per_pos:
                    w = old_idx[rng.integers(len(old_idx))]
                    if w not in nbr[v] and w not in negs:
                        negs.append(w)
            rows += [(v, int(w), 0) for w in negs]
    return pd.DataFrame(rows, columns=["new", "old", "label"])

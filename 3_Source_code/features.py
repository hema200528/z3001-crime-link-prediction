import numpy as np
from sklearn.neighbors import NearestNeighbors
from data import adjacency

TIME_SCALE_DAYS = 20000.0

def pair_features(crimes, E, edges, is_old, pairs, k_short=10):
    v, u = pairs.new.values, pairs.old.values
    XY = crimes[["x", "y"]].values; T = crimes.t.values
    F = {}
    for name, M in E.items():
        F["cos_" + name] = np.einsum("ij,ij->i", M[v], M[u])
    F["same_type"] = (crimes.type.values[v] == crimes.type.values[u]).astype(float)
    nbr_old = adjacency(len(crimes), edges, mask=is_old)      # graph among old crimes only
    deg = np.array([len(s) for s in nbr_old])
    F["old_degree"] = deg[u]
    F["distance"] = np.linalg.norm(XY[v] - XY[u], axis=1)
    F["days_apart"] = np.abs(T[v] - T[u])
    # shortcut hits: virtual neighbours of the new crime (nearest old crimes) that touch the candidate
    old_idx = np.where(is_old)[0]
    ST = np.c_[XY, T / TIME_SCALE_DAYS]
    nn_st = NearestNeighbors(n_neighbors=k_short).fit(ST[old_idx])
    nn_tx = NearestNeighbors(n_neighbors=k_short).fit(E["case_summary"][old_idx])
    new_set = np.unique(v)
    vst = dict(zip(new_set, old_idx[nn_st.kneighbors(ST[new_set], return_distance=False)]))
    vtx = dict(zip(new_set, old_idx[nn_tx.kneighbors(E["case_summary"][new_set], return_distance=False)]))
    def hits(vmap):
        out = np.empty(len(v))
        for i, (a, b) in enumerate(zip(v, u)):
            s = nbr_old[b] | {b}
            out[i] = sum(1 for w in vmap[a] if w in s)
        return out
    F["st_shortcut_hits"] = hits(vst)
    F["text_shortcut_hits"] = hits(vtx)
    return F

TEXT = ["cos_case_summary", "cos_stolen_items_description", "cos_victim_testimony", "same_type", "old_degree"]
PLACE_TIME = TEXT + ["distance", "days_apart"]
SHORTCUTS = PLACE_TIME + ["st_shortcut_hits", "text_shortcut_hits"]
FEATURE_SETS = {"text only": TEXT, "+ place & time": PLACE_TIME, "+ shortcuts": SHORTCUTS}

"""ST-GNN as used in the pair-test notebook (build_nb.py): decoder sees log distance, log days,
same type and the three text cosines; deeper decoder; 400 epochs. Everything else as models.py."""
"""DEAL (re-implementation) and a spatio-temporal graph model (ST-GNN), same split and pairs as the trees."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors

torch.manual_seed(0); np.random.seed(0)
TIME_SCALE_DAYS = 20000.0

def node_features(crimes, E, place_time):
    """Text embeddings (3 x 64) + crime-type one-hot (+ scaled x, y, t)."""
    X = [E[k] for k in E]
    X.append(np.eye(crimes.type.nunique())[crimes.type.astype("category").cat.codes.values])
    if place_time:
        t = crimes.t.values / crimes.t.values.max()
        X.append(np.c_[crimes.x.values, crimes.y.values, t] * 3.0)   # scaled so they are not drowned by 192 text dims
    return torch.tensor(np.hstack(X), dtype=torch.float32)

# --------------------------------------------------------------------------------------------
# DEAL: Hao et al. (2020) "Inductive link prediction for nodes having only attribute information"
#   attribute encoder  a(v) = MLP(x_v)            -> works for brand-new nodes
#   structure encoder  s(v) = Embedding[v]        -> only for nodes seen in the training graph
#   losses: ranking loss on attribute pairs, on structure pairs, and on the cross pairs (a_v, s_u)
#           which aligns the two views; inference for a new node v and an old node u:
#           score = lam * cos(a_v, a_u) + (1 - lam) * cos(a_v, s_u)
# --------------------------------------------------------------------------------------------
class DEAL(nn.Module):
    def __init__(self, n, d_in, dim=64):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, dim))
        self.struct = nn.Embedding(n, dim)
        nn.init.normal_(self.struct.weight, std=0.1)

    def a(self, X, idx): return F.normalize(self.att(X[idx]), dim=1)
    def s(self, idx):    return F.normalize(self.struct(idx), dim=1)

def rank_loss(pos, neg, tau=0.2):
    return -F.logsigmoid((pos - neg) / tau).mean()

def train_deal(X, train_edges, known_idx, n, epochs=60, batch=2048, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = DEAL(n, X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    E = torch.tensor(np.r_[train_edges, train_edges[:, ::-1]], dtype=torch.long)
    known = torch.tensor(known_idx)
    for ep in range(epochs):
        perm = torch.randperm(len(E))
        for i in range(0, len(E), batch):
            b = E[perm[i:i + batch]]; v, u = b[:, 0], b[:, 1]
            w = known[torch.randint(len(known), (len(b),))]            # random negative
            av, au, aw = model.a(X, v), model.a(X, u), model.a(X, w)
            sv, su, sw = model.s(v), model.s(u), model.s(w)
            loss = (rank_loss((av * au).sum(1), (av * aw).sum(1)) +      # attribute view
                    rank_loss((sv * su).sum(1), (sv * sw).sum(1)) +      # structure view
                    rank_loss((av * su).sum(1), (av * sw).sum(1)) +      # alignment (cross view)
                    rank_loss((av * sv).sum(1), (av * sw).sum(1)))       # tight alignment of a node's own views
            opt.zero_grad(); loss.backward(); opt.step()
    return model

@torch.no_grad()
def deal_scores(model, X, pairs, lam=0.5):
    v = torch.tensor(pairs.new.values); u = torch.tensor(pairs.old.values)
    av, au, su = model.a(X, v), model.a(X, u), model.s(u)
    return (lam * (av * au).sum(1) + (1 - lam) * (av * su).sum(1)).numpy()

# --------------------------------------------------------------------------------------------
# Spatio-temporal graph model (ST-GNN)
#   graph on all crimes with two edge types:
#     offender edges : crimes sharing an offender, ONLY among crimes known before the cut-off year
#     space-time edges: each crime -> its k nearest EARLIER crimes in (x, y, t / 20000 days)
#   a brand-new crime has no offender edges, but it does have space-time edges, so a GNN can pass
#   information to it from nearby recent crimes and, through them, from their offender groups.
#   Encoder: 2-layer relational GraphSAGE (separate mean aggregation per edge type).
#   Decoder: MLP on [h_v * h_u, |h_v - h_u|, distance, days apart].
# --------------------------------------------------------------------------------------------
def st_edges(crimes, k=10):
    ST = np.c_[crimes.x.values, crimes.y.values, crimes.t.values / TIME_SCALE_DAYS]
    order = np.argsort(crimes.t.values, kind="stable")
    nn_ = NearestNeighbors(n_neighbors=k + 40).fit(ST)
    nb = nn_.kneighbors(ST, return_distance=False)
    t = crimes.t.values
    rows = []
    for i in range(len(crimes)):
        earlier = [j for j in nb[i] if j != i and t[j] < t[i]][:k]   # only edges to the past: no leakage
        rows += [(i, j) for j in earlier]
    return np.array(rows)

def mean_adj(n, edges, sym):
    e = np.r_[edges, edges[:, ::-1]] if sym else edges
    if len(e) == 0:
        return torch.sparse_coo_tensor(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), (n, n))
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float32)
    val = 1.0 / deg[e[:, 0]]
    return torch.sparse_coo_tensor(torch.tensor(e.T, dtype=torch.long), torch.tensor(val), (n, n)).coalesce()

class STGNN(nn.Module):
    def __init__(self, d_in, h=64):
        super().__init__()
        self.l1 = nn.ModuleList([nn.Linear(d_in, h) for _ in range(3)])   # self, offender, space-time
        self.l2 = nn.ModuleList([nn.Linear(h, h) for _ in range(3)])
        self.dec = nn.Sequential(nn.Linear(2 * h + 6, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.drop = nn.Dropout(0.2)

    def encode(self, X, A_off, A_st):
        h = F.relu(self.l1[0](X) + self.l1[1](torch.sparse.mm(A_off, X)) + self.l1[2](torch.sparse.mm(A_st, X)))
        h = self.drop(h)
        h = self.l2[0](h) + self.l2[1](torch.sparse.mm(A_off, h)) + self.l2[2](torch.sparse.mm(A_st, h))
        return h

    def score(self, H, v, u, pf):
        hv, hu = H[v], H[u]
        return self.dec(torch.cat([hv * hu, (hv - hu).abs(), pf], 1)).squeeze(1)

def pair_tensors(pairs):
    pf = np.c_[np.log1p(pairs.distance.values * 100), np.log1p(pairs.days_apart.values / 30), pairs.same_type.values,
               pairs.cos_case_summary.values, pairs.cos_stolen_items_description.values, pairs.cos_victim_testimony.values]
    return (torch.tensor(pairs.new.values), torch.tensor(pairs.old.values),
            torch.tensor(pf, dtype=torch.float32), torch.tensor(pairs.label.values, dtype=torch.float32))

def graph_for(n, off_edges, known_mask, stE):
    keep = known_mask[off_edges[:, 0]] & known_mask[off_edges[:, 1]]
    return mean_adj(n, off_edges[keep], sym=True), mean_adj(n, stE, sym=False)

def train_stgnn(X, A_off, A_st, train_pairs, epochs=400, lr=5e-3, seed=0, use_pf=True):
    torch.manual_seed(seed)
    model = STGNN(X.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    v, u, pf, y = pair_tensors(train_pairs)
    if not use_pf: pf = torch.zeros_like(pf)
    for ep in range(epochs):
        model.train()
        H = model.encode(X, A_off, A_st)
        loss = F.binary_cross_entropy_with_logits(model.score(H, v, u, pf), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

@torch.no_grad()
def stgnn_scores(model, X, A_off, A_st, pairs, use_pf=True):
    model.eval()
    v, u, pf, _ = pair_tensors(pairs)
    if not use_pf: pf = torch.zeros_like(pf)
    return torch.sigmoid(model.score(model.encode(X, A_off, A_st), v, u, pf)).numpy()

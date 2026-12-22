"""Temporal triadic closure in the offender network (Section 4.1, Figure 3).
Partnership = two offenders who appear in the same crime; dated by their first joint crime.
For each year Y: snapshot = partnerships first formed before Y; known offenders = offenders seen in any crime before Y.
New partnerships in Y between known offenders are grouped by their distance in the snapshot (2, 3, or >3/unreachable).
Lift_d = P(new partnership | distance d) / P(new partnership | distance > 3)."""
import json, ast, itertools
import numpy as np, pandas as pd
from collections import defaultdict, deque
from data import PATH

d = json.load(open(PATH))
crimes = []
for x in d['nodes']:
    o = x['list_oid']; o = ast.literal_eval(o) if isinstance(o, str) else o
    crimes.append((pd.Timestamp(x['date']) if 'date' in x else None, list(dict.fromkeys(o))))
# date field name in the json may differ: fall back to the parsed crimes table
if crimes[0][0] is None:
    from data import load
    c, _, _ = load(); crimes = [(c.date.iloc[i], crimes[i][1]) for i in range(len(crimes))]

first_seen, first_pair = {}, {}
for dt, offs in crimes:
    for o in offs: first_seen[o] = min(first_seen.get(o, dt), dt)
    for a, b in itertools.combinations(sorted(offs), 2):
        first_pair[(a, b)] = min(first_pair.get((a, b), dt), dt)
print('offenders', len(first_seen), 'partnerships', len(first_pair))

def dist_within(adj, src, maxd=3):
    dist = {src: 0}; q = deque([src])
    while q:
        u = q.popleft()
        if dist[u] == maxd: continue
        for w in adj[u]:
            if w not in dist: dist[w] = dist[u] + 1; q.append(w)
    return dist

rows = []
for Y in range(2016, 2021):
    cut = pd.Timestamp(f'{Y}-01-01'); end = pd.Timestamp(f'{Y+1}-01-01')
    adj = defaultdict(set)
    for (a, b), t in first_pair.items():
        if t < cut: adj[a].add(b); adj[b].add(a)
    known = [o for o, t in first_seen.items() if t < cut]; K = len(known)
    new_all = [(a, b) for (a, b), t in first_pair.items() if cut <= t < end]
    new_known = [(a, b) for a, b in new_all if first_seen[a] < cut and first_seen[b] < cut]
    # number of known-offender pairs at distance 2 and 3 in the snapshot
    n2 = n3 = 0
    for o in known:
        if o in adj:
            dd = dist_within(adj, o, 3)
            n2 += sum(1 for v in dd.values() if v == 2); n3 += sum(1 for v in dd.values() if v == 3)
    n2 //= 2; n3 //= 2
    total_pairs = K * (K - 1) // 2
    n1 = sum(len(s) for s in adj.values()) // 2
    nfar = total_pairs - n1 - n2 - n3
    c2 = c3 = cfar = 0
    for a, b in new_known:
        dv = dist_within(adj, a, 3).get(b, 99) if a in adj else 99
        if dv == 2: c2 += 1
        elif dv == 3: c3 += 1
        elif dv > 3: cfar += 1
    pfar = cfar / nfar if cfar else np.nan
    rows.append(dict(year=Y, new_partnerships=len(new_all), new_between_known=len(new_known),
                     closed_triad=c2, dist3=c3, far=cfar,
                     lift_d2=(c2 / n2) / pfar if n2 and cfar else np.nan,
                     lift_d3=(c3 / n3) / pfar if n3 and cfar and c3 else np.nan))
T = pd.DataFrame(rows); T.to_csv('triad.csv', index=False); print(T.round(1).to_string())
print('pooled closure share', T.closed_triad.sum(), '/', T.new_between_known.sum())

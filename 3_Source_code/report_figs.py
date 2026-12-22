import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
R = pd.read_csv('final_fullsearch_test.csv', index_col=0); R.index = R.index.str.strip()
D = pd.read_csv('fullsearch_deal.csv', index_col=0)
G = pd.read_csv('fullsearch_gnn_v2.csv', index_col=0)
ks = [1, 5, 10, 20, 50, 100]
rows = [(R, 'Final: LambdaRank, all features', 'Final model (LambdaRank)', '#1f4e79', 'o-'),
        (R, 'Earlier model: trees, pair features', 'Trees, pair features', '#4f81bd', 's--'),
        (R, 'Nearest in place & time', 'Nearest earlier crime in space-time', '#7f7f7f', '^-'),
        (D, 'DEAL + place & time', 'DEAL + place & time', '#c0504d', 'D-.'),
        (G, 'ST-GNN (offender + space-time edges)', 'ST-GNN', '#e49b0f', 'v:'),
        (D, "DEAL, text only (authors' approach)", "DEAL, text only (base paper)", '#9b2d2a', 'x--'),
        (R, 'Random guess', 'Random guess', '#bfbfbf', '.:')]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
for T, key, lab, c, st in rows:
    ax.plot(ks, [T.loc[key, f'Hits@{k}'] * 100 for k in ks], st, color=c, label=lab, lw=1.8, ms=5)
ax.set_xscale('log'); ax.set_xticks(ks); ax.set_xticklabels(ks)
ax.set_xlabel('shortlist size $k$ (out of 21,024 earlier crimes)'); ax.set_ylabel('Hits@$k$ (%)')
ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc='upper left')
plt.tight_layout(); plt.savefig('report/figures/fullsearch_hits.pdf'); plt.close()

C = pd.read_csv('final_confidence.csv')
I = pd.read_csv('final_importance.csv', index_col=0).iloc[:, 0].sort_values()
names = {'cos_case': 'cos, case summary', 'cos_items': 'cos, stolen items', 'cos_victim': 'cos, victim testimony',
         'same_type': 'same crime type', 'distance': 'distance $d$', 'days_apart': 'days apart $\\Delta$',
         'st_hits': 'shortcut hits (space-time)', 'tx_hits': 'shortcut hits (text)', 'logrank_st': 'rank: space-time',
         'logrank_case': 'rank: case summary', 'logrank_items': 'rank: stolen items', 'logrank_victim': 'rank: testimony',
         'log_degree': 'candidate degree', 'g_min_dist': 'group distance $g_d$', 'g_min_days': 'group days $g_\\Delta$',
         'g_min_st': 'group space-time $g_z$', 'g_max_case': 'group cos, case $g_1$', 'g_max_items': 'group cos, items $g_2$',
         'g_size': 'group size', 'logrank_gst': 'rank: group space-time'}
fig, ax = plt.subplots(1, 2, figsize=(8.6, 4.0), gridspec_kw={'width_ratios': [1, 1.1]})
x = np.arange(len(C)); w = .38
ax[0].bar(x - w / 2, C.predicted_conf * 100, w, color='#a6c4e5', label='predicted (calibrated)')
ax[0].bar(x + w / 2, C.top1_correct * 100, w, color='#1f4e79', label='observed top-1 accuracy')
for i, a in enumerate(C.top1_correct): ax[0].text(i + w / 2, a * 100 + .7, f'{a*100:.1f}', ha='center', fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels(['lower\n50%', '50-80%', '80-90%', '90-95%', 'top\n5%'], fontsize=8.5)
ax[0].set_xlabel('top-1 score band'); ax[0].set_ylabel('%'); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title('(a) Calibration', fontsize=10)
ax[1].barh([names.get(i, i) for i in I.index], I.values * 100, color='#1f4e79')
ax[1].set_xlabel('share of total gain (%)'); ax[1].tick_params(axis='y', labelsize=8)
ax[1].set_title('(b) Feature importance', fontsize=10)
plt.tight_layout(); plt.savefig('report/figures/confidence_importance.pdf'); plt.close(); print('figs ok')

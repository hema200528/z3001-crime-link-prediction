# Z3001 Introduction to Graph Theory: Final Project (Group 9)

**Place, Time and Offender Groups: Inductive Link Prediction for New Crimes in a Criminal Network**

Simeon Mudenda, Gokula Dharsan Masilamani, Hemamalini Kamaladhasan
Indian Institute of Technology Madras Zanzibar

## Folder contents

| Folder | What it contains |
|---|---|
| `1_Report/` | The final report (PDF, prescribed template). |
| `2_Report_LaTeX_source/` | LaTeX source of the report and all figures. Compiles with `pdflatex` (run twice). |
| `3_Source_code/` | All code used for the experiments and figures (see below). |
| `4_Results_and_supplementary/` | Result tables (CSV), run logs, and the trained final model with its confidence calibrator. |

## Data

Burglary crime network released by Ahmadi et al. (2023):
```
git clone --depth 1 https://github.com/erichoang/criminal-network-visualization repo
```
The scripts read `repo/datasets/preprocessed/israel_lea_inp_burglary_v2_crime_id_network.json`.
Put the `repo` folder next to the scripts.

## Requirements

Python 3.10+, with: numpy, pandas, scipy, scikit-learn, lightgbm, torch, matplotlib, nbformat
(`pip install -r 3_Source_code/requirements.txt`). Everything runs on a CPU.

## How to reproduce (run inside `3_Source_code/`)

| Step | Command | Produces (report section) | Time on 2 CPU cores |
|---|---|---|---|
| 1 | `python build_nb.py` then run the notebook | Pair test: trees, DEAL, ST-GNN, crime types (Table 3) | 20–40 min |
| 2 | `python fs_deal.py` | Full search for DEAL; also writes `prep.pkl` needed by steps 3–4 (Table 4) | ~5 min |
| 3 | `python fs3.py val` | Model selection on 2019 (Supplementary) | ~30 min |
| 4 | `python fs3_test.py` | Final LambdaRank model on 2020: Hits@k, MRR, confidence, crime types, suspects, feature importance (Tables 4–5, Fig. 4–5) | ~25 min |
| 5 | `python fs_gnn_v2.py` | Full search for ST-GNN and offender-only GNN (Table 4) | ~8 min |
| 6 | `python reach.py` | Reachability, truncated Katz, reachability ceiling (Table 2, Fig. 2) | ~2 min |
| 7 | `python triad.py` | Temporal triadic closure (Fig. 3) | ~1 min |
| 8 | `python report_figs.py` | Figures 4 and 5 (needs a `report/figures/` folder) | seconds |

## Source files

- `data.py`: loads the crime network; temporal split; true/fake pairs (random and hard).
- `features.py`: pair features (text cosines, same type, distance, days apart, shortcut hits).
- `models.py`: DEAL re-implementation, space-time edges, relational GraphSAGE (ST-GNN).
- `models_v2.py`: the ST-GNN exactly as used in the pair test (richer decoder inputs).
- `fs2.py`, `fs3.py`: full-search machinery, offender-group and rank features, LambdaRank.
- `fs3_test.py`: final evaluation on 2020. `fs_deal.py`, `fs_gnn_v2.py`: full search for the baselines.
- `reach.py`, `triad.py`: graph-theoretic analyses. `report_figs.py`: report figures.

## Note on reproducibility

All splits are by year and all seeds are fixed. Re-running with other library versions
(LightGBM, PyTorch) can change individual numbers by about one percentage point;
the conclusions do not change.

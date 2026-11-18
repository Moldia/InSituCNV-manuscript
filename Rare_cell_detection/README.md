# Rare cell detection – normal duct cells within breast tumour, patient 1 baseline (Fig 3 a–c, Supp Fig 2, 5 a–d)

Truth cells: epithelial cells inside the pathologist's "Normal breast" regions (`data/*_pathology_regions.csv`).

## Run order (env `insitucnv_env` unless stated)

| Step | Output |
|---|---|
| `01_run_k_sweep.py` | InSituCNV, k = 1 (no smoothing), 10, 20, 50, 100, 200 → `results/k_sweep_fixed/k<k>/` |
| `02a_export_inputs.py` | input files for the R methods → `results/methods/input/` |
| `02b_run_highspaclone.R` (env `highspaclone`), `02c_run_slidecna.R` (env `slidecna`) | `results/methods/<method>/` |
| `03_truth_and_blind_heatmaps.ipynb` | truth labels; per-cluster CNV heatmaps for blind labelling |
| *manual* | blind labels in `annotation/<run>_clusters.csv` |
| `04_evaluate_methods.ipynb` | per-cell calls of all methods vs the truth cells |
| `05_run_window_sweep.py` | InSituCNV (k = 20), windows 5–300 → `results/window_sweep_fixed/w<w>/` |
| `06_supp_fig2_sweeps_vs_wes.ipynb` | k and window sweeps scored against WES (Supp Fig 2) |

CopyKAT, SCEVAN and infercnvpy profiles come from `../Testing_iCNV_methods`. Fig 3 and Supp Fig 5 are drawn in
`../Figure3_rare_cells/`. Helpers: `rare_cells_utils.py`, `he_background.py` (H&E aligned to Xenium coordinates; the
image is not in the repo).

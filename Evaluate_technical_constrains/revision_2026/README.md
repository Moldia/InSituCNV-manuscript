# Simulation with real iST gene panels (Supp Fig 7, 8)

Uses the template datasets from `../02_Generate_template_datasets/`. Settings (panels, windows, count fractions,
seeds): `config_revision.yaml`; shared paths: `_common.py`. Env `insitucnv_env`; paths relative to
`Evaluate_technical_constrains/`.

| Step | Output |
|---|---|
| `00_panel_gene_lists.py` | `revision_2026/panels/*.txt`, `panel_overlap.csv` (in the repo; rebuilding needs the 10x and CosMx panel files, paths in the script) |
| `01_make_runs.py` | `manifests/runs_rev2.csv`, `data/runs_rev2/<run_id>.h5ad` (downsampled counts + truth) |
| `02_run_insitucnv.py [--n-jobs 4]` | `data/runs_rev2/<run_id>_<arm>_CNVinf.h5ad`; log `results/revision_2026/rev2/run_status.csv` (resumable) |
| `03_run_heatmap_examples.py` | `data/runs_rev2_heatmaps/` (5 example conditions) |
| `04_metrics_and_plots.ipynb` | `results/revision_2026/rev2/metrics_rev2.csv` + overview plots |
| `05_supp_figures.ipynb` | `results/revision_2026/rev2/plots/supp_heatmaps.{pdf,png}` (Supp Fig 7), `supp_performance.{pdf,png}` (Supp Fig 8) |

# Rare cell detection – tumour-like cells in normal kidney (Fig 3 d–f, Supp Fig 5 e–g)

Patient 1 of the kidney Xenium 5K data: normal section p1n1 and matched tumour section p1t1, each run through
InSituCNV on its own. Data: see the root README. Set `PROJECT_DIR` in `utils.py` to the folder with the SpatialData
objects (`SpatialDatas/<sample>/…zarr`) and the infercnvpy `maynard2020_3k` gene table.

## Run order (env `insitucnv_env`)

| Step | Output |
|---|---|
| `01_qc_annotation.ipynb` | QC, joint clustering, cell types from `annotation/p1_cluster_annotation.csv` → `results/p1_annotated.h5ad` |
| `02_insitucnv_per_section.ipynb` | InSituCNV per section → `results/section_<sample>.h5ad`, cluster summaries, heatmaps (~1 h per section) |
| `k_sweep/` | smoothing-k sweep on p1n1 (see `k_sweep/README.md`) |

Finished steps are skipped (cached `.h5ad`); delete the file to rerun. The figure panels are drawn in
`../Figure3_rare_cells/`.

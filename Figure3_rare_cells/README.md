# Fig 3 and Supp Fig 5 – rare cell detection (breast + kidney)

Run `../Rare_cell_detection/` and `../Rare_cell_detection_kidney/k_sweep/` first. Env `insitucnv_env`.

| File | Output |
|---|---|
| `fig3_figures.ipynb` | `figures/fig3_main.{pdf,png,svg}` (Fig 3), `figures/figS_rare_cells.{pdf,png,svg}` (Supp Fig 5) |
| `fig3_common.py` | loaders and drawing helpers |

`results/` caches per-cell scores and CNV matrices; delete a file to rebuild it.

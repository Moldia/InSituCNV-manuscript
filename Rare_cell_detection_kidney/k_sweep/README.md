# k sweep – tumour-like cells in normal kidney (p1n1)

Smoothing k = 1 (infercnvpy, no smoothing), 5, 10, 20, 50, 100, 200 on p1n1. Input from
`../results/p1_annotated.h5ad`; the 16 candidate cells from `../results/xenium_explorer_p1n1_16cells.csv`. All
outputs go to `new_annotation/`.

## Run order (env `insitucnv_env`)

| Step | Output |
|---|---|
| `00_prepare_input_new.py` | `new_annotation/results/input/p1n1.h5ad` |
| `01_run_k_sweep.py` | `new_annotation/results/k<k>/` (~30–40 min per k) |
| `02_label_heatmaps.ipynb` | CNV clusters per k and cluster-mean heatmaps for blind labelling |
| *manual* | blind labels in `new_annotation/annotation/k<k>_clusters.csv` |
| `03_evaluate_k_sweep.ipynb` | labels vs the 16 cells, correlation with the p1t1 tumour profile, neighbour composition |

Shared code and the cached data for the Fig 3 kidney panels: `sweep_common.py`.

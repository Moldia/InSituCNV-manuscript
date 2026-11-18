# CNV method benchmark on breast cancer patient 1 baseline (Fig 2, Supp Fig 4, Supp Tables A, B)

InSituCNV, infercnvpy, CopyKAT-Python, CopyKAT-R, SCEVAN, STmut-hires (default and `manual_cutoff=200`),
SpatialInferCNV, highSpaClone and SlideCNA run on the same Xenium 5K section and are scored against matched WES.
Per-method inputs and adaptations: `METHODS_AND_PARAMETERS.md`, `BENCHMARK_APPROACH.md`; settings and pinned
method revisions: `config_1105BL.yaml`.

Input: `../Breast_cancer_Xenium5K/01_InSituCNV/data/1105_BL.h5ad` (not edited; each run makes its own copy).
Epithelial cells are scored, all other cell types are the reference for methods that take one.

## Environments

| Methods | Conda env |
|---|---|
| runner, InSituCNV, infercnvpy, adapters | `insitucnv_env` |
| CopyKAT-R, SCEVAN | `cnv-r-methods` |
| CopyKAT-Python | `copykat-py` |
| STmut-hires | `stmut-hires` |
| SpatialInferCNV | `SpatialInferCNV` |
| highSpaClone | `highspaclone` |
| SlideCNA | `slidecna` |

Interpreter paths per method are set in `config_1105BL.yaml`.

## Run

```bash
python run_benchmark.py --config config_1105BL.yaml --preflight-only   # dependency check only
python run_benchmark.py --config config_1105BL.yaml --phase phase1      # all methods except SpatialInferCNV
python run_benchmark.py --config config_1105BL.yaml --phase spatial     # SpatialInferCNV
python run_benchmark.py --config config_1105BL.yaml --resume-run <run-id>
```

Each run writes to its own folder `results/1105BL/runs/<run-id>/` (logs, per-method `gene_profile.tsv`, run time
and memory in `summary/`); the latest run id is in `results/1105BL/latest_run.txt`. A failing method does not stop
the others; resume repeats only failed or unfinished steps.

## Analysis

| Step | Output |
|---|---|
| `scripts/export_cell_coverage.py --config config_1105BL.yaml` | `analysis/data/cell_coverage.tsv.gz` (cells profiled per method) |
| `analysis/quantitative_comparison_cnv_methods_vs_WES.ipynb` | scores every method against WES (per gene, 20 Mb bins) → `analysis/results/` |
| `analysis/figures_and_tables.ipynb` | Fig 2, Supp Fig 4 (`analysis/figures/panels/`), Supp Tables A, B (`analysis/results/supp_table_*.csv`) |

The notebook reads copies of each method's profile and the run's `computational_resources.tsv` from
`analysis/data/`. `analysis/data/` and `analysis/results/` are not in the repo (patient-derived). Shared scoring
code and method colours: `analysis/_wes_scoring.py`.

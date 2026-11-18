# InSituCNV

Code to reproduce the analyses in ***In Situ* Inference of Copy Number Variations in Image-Based Spatial
Transcriptomics**, Jensen et al., bioRxiv (2025), https://doi.org/10.1101/2025.07.02.662761. Methods and parameters
are described in the manuscript.

## Folders

| Folder | Manuscript |
|---|---|
| `Breast_cancer_Xenium5K/` | Fig 1, Fig 5; Supp Fig 1, 3, 10, 11 |
| `Testing_iCNV_methods/` | Fig 2; Supp Fig 4; Supp Tables A, B |
| `Rare_cell_detection/` (breast), `Rare_cell_detection_kidney/` (kidney), `Figure3_rare_cells/` (assembly) | Fig 3; Supp Fig 2, 5 |
| `Colorectal_cancer_CosMxWTx/`, `Ovarian_cancer_Xenium5K/` | Fig 4; Supp Fig 3 |
| `Evaluate_technical_constrains/` | Supp Fig 7, 8 |
| `insitucnv/` | helper code used by the WES comparisons |

## Data availability

- **HER2-positive breast cancer (Xenium 5K, WES):** Swedish National Data Service (https://snd.gu.se/en);
  see the manuscript's data availability statement for access.
- **Kidney (Xenium 5K):** GEO, accession to be added (`GSE…`).
- **Colorectal cancer (CosMx WTx, snPATHO-seq):** Crowell et al., bioRxiv (2025),
  https://doi.org/10.1101/2025.06.23.660674.
- **High-grade serous ovarian cancer (Xenium Prime 5K):** 10x Genomics,
  https://www.10xgenomics.com/datasets/xenium-prime-fresh-frozen-human-ovary.
- **Lung organoid scRNA-seq (simulation):**
  https://cellxgene.cziscience.com/collections/e9cf4e8d-05ed-4d95-b550-af35ca219390.

## Environment

```bash
git clone https://github.com/Moldia/InSituCNV-manuscript.git
cd InSituCNV-manuscript
conda env create --file=insitucnv_env.yml
conda activate insitucnv_env
```

The InSituCNV package itself: https://github.com/MolDia/InSituCNV.

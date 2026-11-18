# Evaluate technical constraints (Supp Fig 6, 7)

Simulated CNV subclones in the lung organoid scRNA-seq data (see root README), with reduced read depth and real iST
gene panels.

## Run order (env `insitucnv_env`)

1. `00_Load_base_dataset/` – base organoid AnnData.
2. `01_Define_CNV_templates/` – CNV templates T01–T10 → `data/templates/`, `manifests/`.
3. `02_Generate_template_datasets/` – one simulated AnnData per template.
4. `revision_2026/` – depth and panel constraints, InSituCNV runs, metrics, Supp figures (see its README).

`config/technical_grid.yaml` holds the count fractions and seed reused by `revision_2026/config_revision.yaml`.

"""Write real iST panel gene lists as Ensembl IDs of the organoid base dataset.

Xenium panels are matched by Ensembl ID (gene_panel.json), CosMx WTx by gene symbol
(organoid var 'feature_name'). Panel genes absent from the organoid data are dropped and
reported in panels/panel_overlap.csv.
"""

import json
from pathlib import Path

import anndata as ad
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
TEMPLATE = HERE.parent / "data/intermediate/template_adatas/T01_fullgenes_simulated.h5ad"
XENIUM_5K = WORKSPACE / "Load_datasets/Prostate_Adenocarcinoma/Xenium_Prime_Human_Prostate_FFPE_outs/gene_panel.json"
XENIUM_V1 = WORKSPACE / "Load_datasets/Kidney/healthy/Xenium_V1_hKidney_nondiseased_section_outs/gene_panel.json"
COSMX_WTX = WORKSPACE / "data/WTx-CosMx_TVA/round2/221/adata_221_raw.h5ad"
OUT = HERE / "panels"


def xenium_ids(path):
    targets = json.loads(Path(path).read_text())["payload"]["targets"]
    return [t["type"]["data"]["id"] for t in targets if t["type"]["descriptor"] == "gene"]


def main():
    OUT.mkdir(exist_ok=True)
    var = ad.read_h5ad(TEMPLATE, backed="r").var
    symbol_to_id = pd.Series(var.index, index=var["feature_name"].astype(str))

    wtx_symbols = list(ad.read_h5ad(COSMX_WTX, backed="r").var_names)
    panels = {
        "xenium_prime_5k": (xenium_ids(XENIUM_5K), lambda ids: [g for g in ids if g in var.index]),
        "xenium_v1_377": (xenium_ids(XENIUM_V1), lambda ids: [g for g in ids if g in var.index]),
        "cosmx_wtx": (wtx_symbols, lambda s: symbol_to_id.reindex(s).dropna().tolist()),
    }

    rows = []
    for name, (genes, to_organoid_ids) in panels.items():
        kept = sorted(set(to_organoid_ids(genes)))
        (OUT / f"{name}.txt").write_text("\n".join(kept) + "\n")
        with_position = int(var.loc[kept, "chromosome"].notna().sum())
        rows.append({"panel": name, "n_panel_genes": len(set(genes)), "n_in_organoid": len(kept),
                     "n_with_genomic_position": with_position})
    rows.append({"panel": "full", "n_panel_genes": var.shape[0], "n_in_organoid": var.shape[0],
                 "n_with_genomic_position": int(var["chromosome"].notna().sum())})
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "panel_overlap.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

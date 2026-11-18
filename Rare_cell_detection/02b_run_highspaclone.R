#!/usr/bin/env Rscript
# highSpaClone on 1105 BL: per-cell tumour/normal call with spatial regularisation.
#
# Follows the package tutorial (Intro vignette, Visium HD workflow) on raw counts.
# The package's Xenium tutorials first impute the transcriptome with Tangram from a
# matched scRNA-seq reference; no matched scRNA-seq exists for 1105, so the native
# 5K panel is used. Package defaults are kept (window 101, step 50, FindTumor K = 2,
# lambda = 1/1000); the reference is the same non-epithelial cell types used for
# InSituCNV.
#
# Input: results/methods/input/ (from 02a_export_inputs.py)
# Output: results/methods/highspaclone/cell_calls.tsv (cell_id, cnv_call), object .rds
#
# Run with env highspaclone:  Rscript 02b_run_highspaclone.R
#   other data: Rscript 02b_run_highspaclone.R --input=DIR --outdir=DIR --reference=Immune,Stromal --project=NAME

suppressPackageStartupMessages({
  library(highSpaClone)
  library(Matrix)
})

# Optional arguments --input=DIR --outdir=DIR --reference=a,b,c (defaults: the 1105 BL run).
opt <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), commandArgs(trailingOnly = TRUE), value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[1]) else default
}

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
input <- opt("input", file.path(here, "results/methods/input"))
outdir <- opt("outdir", file.path(here, "results/methods/highspaclone"))
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

reference <- strsplit(opt("reference", "T_cells,B_cells,Myeloid,Plasma,Fibroblast,Endothelial,Adipocytes,PVLs"),
                      ",")[[1]]
project <- opt("project", "1105BL")
cat("input:", input, "\noutdir:", outdir, "\nreference:", paste(reference, collapse = ", "), "\n")

counts <- as(readMM(file.path(input, "counts.mtx")), "CsparseMatrix")
rownames(counts) <- readLines(file.path(input, "genes.txt"))
colnames(counts) <- readLines(file.path(input, "cells.txt"))
location <- read.csv(file.path(input, "location.csv"), check.names = FALSE)
location$cell.id <- as.character(location$cell.id)
rownames(location) <- location$cell.id
annotation <- read.csv(file.path(input, "annotation.csv"), check.names = FALSE)
annotation$cell.id <- as.character(annotation$cell.id)

obj <- createObject(counts = counts, location = location, annotations_file = annotation,
                    gene_order_file = NULL, min_avg_expression = 0.01,
                    min_gene_counts = 100, project = project)
smooth_obj <- smooth_expr(obj = obj, window_size = 101, step = 50,
                          use_chunk = TRUE, chunk_size = 5000, parallel = FALSE)
tumor_obj <- FindTumor(smooth_obj, ref = reference)
saveRDS(tumor_obj, file.path(outdir, "highspaclone_findtumor.rds"))

# Per-cell call; cells removed by highSpaClone's QC are absent and scored as "not returned".
calls <- tumor_obj@cluster
write.table(calls, file.path(outdir, "cluster_raw.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("highSpaClone done:", nrow(calls), "cells returned\n")
print(head(calls))

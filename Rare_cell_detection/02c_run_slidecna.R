#!/usr/bin/env Rscript
# SlideCNA on 1105 BL: CNA calling on spatio-molecular bins of cells.
#
# SlideCNA requires each cell to be pre-labelled Normal / Malignant and bins cells
# within each label by position and expression. As for the other methods, the prior
# is cell type only: Epithelial = Malignant, all other types = Normal (reference).
# Package defaults from the README: spatial = TRUE, roll_mean_window = 101,
# avg_bead_per_bin = 12, pos = TRUE (spatial + expression binning), pos_k = 55, ex_k = 1.
#
# Input: results/methods/input/ (from 02a_export_inputs.py)
# Output: results/methods/slidecna/ (SlideCNA outputs incl. md.txt with each cell's bin
#         and cluster_labels_malig.txt with each bin's CNA cluster)
#
# Run with env slidecna:  Rscript 02c_run_slidecna.R
#   other data: Rscript 02c_run_slidecna.R --input=DIR --outdir=DIR

suppressPackageStartupMessages({
  library(SlideCNA)
  library(Matrix)
  library(data.table)
})

# SlideCNA reads so@assays$RNA@counts (Seurat v3/v4 Assay); Seurat v5 creates Assay5 objects
# without that slot unless told to build the older assay type.
options(Seurat.object.assay.version = "v3")

# Optional arguments --input=DIR --outdir=DIR --reference=a,b,c (defaults: the 1105 BL run).
opt <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), commandArgs(trailingOnly = TRUE), value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[1]) else default
}

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
input <- opt("input", file.path(here, "results/methods/input"))
outdir <- opt("outdir", file.path(here, "results/methods/slidecna"))
cat("input:", input, "\noutdir:", outdir, "\n")
plotdir <- file.path(outdir, "plots")
dir.create(plotdir, recursive = TRUE, showWarnings = FALSE)

counts <- as(readMM(file.path(input, "counts.mtx")), "CsparseMatrix")
rownames(counts) <- readLines(file.path(input, "genes.txt"))
colnames(counts) <- readLines(file.path(input, "cells.txt"))
counts <- as.data.frame(as.matrix(counts))  # SlideCNA expects a data.frame (genes x cells)

# Seurat::AddMetaData (inside SlideCNA) matches metadata by row names, so beads_df must be a
# data.frame with the cell ids as row names (a data.table has none -> all bc become NA).
beads_df <- as.data.frame(fread(file.path(input, "beads.csv"), colClasses = c(bc = "character")))
rownames(beads_df) <- beads_df$bc
gene_pos <- fread(file.path(input, "gene_pos.csv"))
counts <- counts[rownames(counts) %in% gene_pos$GENE, , drop = FALSE]

run_slide_cna(counts, beads_df, gene_pos,
              output_directory = paste0(outdir, "/"),
              plot_directory = paste0(plotdir, "/"),
              spatial = TRUE, roll_mean_window = 101, avg_bead_per_bin = 12,
              pos = TRUE, pos_k = 55, ex_k = 1)
cat("SlideCNA done\n")

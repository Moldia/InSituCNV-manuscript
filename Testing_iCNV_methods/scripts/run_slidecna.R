#!/usr/bin/env Rscript
# SlideCNA native inference on the files from prepare_spatial_r_input.py.
#
# Same call and parameters as Rare_cell_detection/04c_run_slidecna.R (README defaults:
# spatial = TRUE, roll_mean_window = 101, avg_bead_per_bin = 12, pos = TRUE, pos_k = 55,
# ex_k = 1). SlideCNA requires each cell pre-labelled Malignant / Normal; the label is
# the benchmark tumour status (cell type only), the same prior every method gets.
#
# SlideCNA can fail after the CNA scores are written (Seurat v5 in its optional
# clone/DEG steps). The stage succeeds when dat_bin_scaled.rds exists; any later
# error is recorded in native/slidecna_error.txt.
# Exports native/malignant_bins.tsv.gz (Malignant rows of dat_bin_scaled) for
# standardize_spatial_r_methods.py.

args <- commandArgs(trailingOnly = TRUE)
options(warn = 1)

get_arg <- function(name, default = NULL) {
  idx <- which(args == paste0("--", name))
  if (length(idx) == 0) return(default)
  args[idx + 1]
}

outdir <- get_arg("outdir")
if (is.null(outdir)) stop("Missing required argument: --outdir")

suppressPackageStartupMessages({
  library(SlideCNA)
  library(Matrix)
  library(data.table)
})

# SlideCNA reads so@assays$RNA@counts (Seurat v3/v4 Assay).
options(Seurat.object.assay.version = "v3")

input <- file.path(outdir, "input")
native <- file.path(outdir, "native")
plotdir <- file.path(native, "plots")
dir.create(plotdir, recursive = TRUE, showWarnings = FALSE)

counts <- as(readMM(file.path(input, "counts.mtx")), "CsparseMatrix")
rownames(counts) <- readLines(file.path(input, "genes.txt"))
colnames(counts) <- readLines(file.path(input, "cells.txt"))
counts <- as.data.frame(as.matrix(counts))  # SlideCNA expects a data.frame (genes x cells)

# Seurat::AddMetaData matches metadata by row names, so beads_df must be a data.frame.
beads_df <- as.data.frame(fread(file.path(input, "beads.csv"), colClasses = c(bc = "character")))
rownames(beads_df) <- beads_df$bc
gene_pos <- fread(file.path(input, "gene_pos.csv"))
counts <- counts[rownames(counts) %in% gene_pos$GENE, , drop = FALSE]

error_message <- NULL
tryCatch(
  run_slide_cna(counts, beads_df, gene_pos,
                output_directory = paste0(native, "/"),
                plot_directory = paste0(plotdir, "/"),
                spatial = TRUE,
                roll_mean_window = as.integer(get_arg("roll-mean-window", "101")),
                avg_bead_per_bin = as.integer(get_arg("avg-bead-per-bin", "12")),
                pos = TRUE,
                pos_k = as.numeric(get_arg("pos-k", "55")),
                ex_k = as.numeric(get_arg("ex-k", "1"))),
  error = function(e) error_message <<- conditionMessage(e)
)

dat_bin_path <- file.path(native, "dat_bin_scaled.rds")
if (!file.exists(dat_bin_path)) {
  stop("SlideCNA did not write dat_bin_scaled.rds: ", error_message)
}
if (!is.null(error_message)) {
  message("[slidecna] error after CNA scores were written (recorded): ", error_message)
  writeLines(error_message, file.path(native, "slidecna_error.txt"))
}

dat_bin <- as.data.table(readRDS(dat_bin_path))
malignant <- dat_bin[cluster_type == "Malignant",
                     .(bin = variable, GENE, chr, start, end, N_bin, value)]
fwrite(malignant, file.path(native, "malignant_bins.tsv.gz"), sep = "\t")
message("[slidecna] native inference done: ", uniqueN(malignant$bin), " malignant bins")

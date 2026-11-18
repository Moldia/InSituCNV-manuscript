#!/usr/bin/env Rscript
# highSpaClone native inference on the files from prepare_spatial_r_input.py.
#
# Same calls and parameters as Rare_cell_detection/02b_run_highspaclone.R (package
# defaults; built-in hg38 gene order; no Tangram imputation because no matched
# scRNA-seq exists). Exports the native matrices for standardize_spatial_r_methods.py:
#   native/highspaclone_findtumor.rds  full object
#   native/cna_data.tsv.gz             obj@cna.data, cells x bins (ratio to reference)
#   native/gene_order.tsv              genes in highSpaClone's order (chromosome, start, end)
#   native/cluster.tsv                 highSpaClone tumour call per retained cell

args <- commandArgs(trailingOnly = TRUE)
options(warn = 1)

get_arg <- function(name, default = NULL) {
  idx <- which(args == paste0("--", name))
  if (length(idx) == 0) return(default)
  args[idx + 1]
}

outdir <- get_arg("outdir")
reference <- trimws(strsplit(get_arg("reference-values", ""), ",", fixed = TRUE)[[1]])
window_size <- as.integer(get_arg("window-size", "101"))
step <- as.integer(get_arg("step", "50"))
k <- as.integer(get_arg("k", "2"))
lambda <- as.numeric(get_arg("lambda", "0.001"))
min_avg_expression <- as.numeric(get_arg("min-avg-expression", "0.01"))
min_gene_counts <- as.numeric(get_arg("min-gene-counts", "100"))
chunk_size <- as.integer(get_arg("chunk-size", "5000"))
if (is.null(outdir) || length(reference) == 0) stop("Missing required arguments: --outdir --reference-values")

suppressPackageStartupMessages({
  library(highSpaClone)
  library(Matrix)
})

input <- file.path(outdir, "input")
native <- file.path(outdir, "native")
dir.create(native, recursive = TRUE, showWarnings = FALSE)

counts <- as(readMM(file.path(input, "counts.mtx")), "CsparseMatrix")
rownames(counts) <- readLines(file.path(input, "genes.txt"))
colnames(counts) <- readLines(file.path(input, "cells.txt"))
location <- read.csv(file.path(input, "location.csv"), check.names = FALSE)
location$cell.id <- as.character(location$cell.id)
rownames(location) <- location$cell.id
annotation <- read.csv(file.path(input, "annotation.csv"), check.names = FALSE)
annotation$cell.id <- as.character(annotation$cell.id)

obj <- createObject(counts = counts, location = location, annotations_file = annotation,
                    gene_order_file = NULL, min_avg_expression = min_avg_expression,
                    min_gene_counts = min_gene_counts, project = get_arg("sample", ""))
smooth_obj <- smooth_expr(obj = obj, window_size = window_size, step = step,
                          use_chunk = TRUE, chunk_size = chunk_size, parallel = FALSE)
tumor_obj <- FindTumor(smooth_obj, ref = reference, K = k, lambda = lambda)
saveRDS(tumor_obj, file.path(native, "highspaclone_findtumor.rds"))

cna <- as.matrix(tumor_obj@cna.data)
cna_out <- data.frame(cell_id = rownames(cna), cna, check.names = FALSE)
gz <- gzfile(file.path(native, "cna_data.tsv.gz"), "w")
write.table(cna_out, gz, sep = "\t", quote = FALSE, row.names = FALSE)
close(gz)
gene_order <- tumor_obj@gene_order
write.table(data.frame(gene = gene_order$gene, chromosome = as.character(gene_order$chromosome),
                       start = gene_order$start, end = gene_order$end),
            file.path(native, "gene_order.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(tumor_obj@cluster, file.path(native, "cluster.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
message("[highspaclone] native inference done: ", nrow(cna), " cells x ", ncol(cna), " bins")

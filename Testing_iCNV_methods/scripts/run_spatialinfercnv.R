#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
options(warn = 1)

get_arg <- function(name, default = NULL) {
  idx <- which(args == paste0("--", name))
  if (length(idx) == 0) return(default)
  args[idx + 1]
}

csv_values <- function(x) {
  if (is.null(x) || !nzchar(x)) return(character())
  trimws(strsplit(x, ",", fixed = TRUE)[[1]])
}

counts_file <- get_arg("counts")
obs_file <- get_arg("obs")
var_file <- get_arg("var")
outdir <- get_arg("outdir")
sample_id <- get_arg("sample")
gene_order_file <- get_arg("gene-order-file")
n_threads <- as.integer(get_arg("n-threads", "4"))
profile_obs_column <- get_arg("profile-obs-column", "status")
profile_obs_values <- csv_values(get_arg("profile-obs-values", "tumor"))
source_revision <- get_arg("source-revision", "unknown")
reuse_native <- toupper(get_arg("reuse-native-output", "FALSE")) == "TRUE"
native_only <- toupper(get_arg("native-only", "FALSE")) == "TRUE"

if (any(vapply(
  list(counts_file, obs_file, var_file, outdir, sample_id, gene_order_file),
  is.null,
  logical(1)
))) {
  stop(
    "Missing required arguments: --counts --obs --var --outdir --sample --gene-order-file"
  )
}
if (!file.exists(gene_order_file)) stop("SpatialInferCNV gene-order file not found.")

native_dir <- file.path(outdir, "native")
input_dir <- file.path(outdir, "input")
dir.create(native_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(input_dir, recursive = TRUE, showWarnings = FALSE)

find_hmm_gene_outputs <- function() {
  candidates <- list.files(
    native_dir,
    pattern = "pred_cnv_genes\\.dat$",
    recursive = TRUE,
    full.names = TRUE
  )
  six_state <- candidates[grepl("HMMi6", basename(candidates), fixed = TRUE)]
  if (length(six_state) > 0) six_state else candidates
}
hmm_candidates <- find_hmm_gene_outputs()

obs <- read.delim(obs_file, check.names = FALSE, stringsAsFactors = FALSE)
if (!(profile_obs_column %in% colnames(obs))) {
  stop(paste0("Profile column is absent from obs: ", profile_obs_column))
}
obs_ids <- as.character(obs[[1]])

var <- read.delim(var_file, check.names = FALSE, stringsAsFactors = FALSE)
if (!("gene_ids" %in% colnames(var))) {
  stop("Shared var table must contain the Ensembl column 'gene_ids'.")
}
gene_symbols <- as.character(var[[1]])
ensembl_ids <- sub("\\..*$", "", as.character(var$gene_ids))
symbol_by_ensembl <- setNames(gene_symbols, ensembl_ids)

gene_order <- read.delim(
  gene_order_file,
  header = FALSE,
  stringsAsFactors = FALSE,
  col.names = c("gene_id", "chromosome", "start", "end")
)
gene_order$gene_id <- sub("\\..*$", "", as.character(gene_order$gene_id))
gene_order <- gene_order[!duplicated(gene_order$gene_id), ]

if (!reuse_native || length(hmm_candidates) == 0) {
  if (!requireNamespace("infercnv", quietly = TRUE)) {
    stop(
      "R package 'infercnv' is not installed. Create the official SpatialInferCNV " ,
      "environment before running this method."
    )
  }

  message("[spatialinfercnv] reading raw counts")
  counts <- read.delim(counts_file, check.names = FALSE, row.names = 1)

  # The method-authored Visium merge applies this QC to the complete count
  # matrix before inferCNV's gene-order overlap is selected.
  keep_cells <- colSums(counts) >= 500
  counts <- counts[, keep_cells, drop = FALSE]
  if (ncol(counts) == 0) stop("No cells pass SpatialInferCNV's documented >=500-count QC.")

  count_ids <- sub("\\..*$", "", ensembl_ids[match(rownames(counts), gene_symbols)])
  valid_genes <- !is.na(count_ids) & nzchar(count_ids) & count_ids %in% gene_order$gene_id
  counts <- counts[valid_genes, , drop = FALSE]
  rownames(counts) <- count_ids[valid_genes]
  counts <- counts[!duplicated(rownames(counts)), , drop = FALSE]
  if (nrow(counts) == 0) stop("No assay genes overlap SpatialInferCNV's gene-order file.")

  obs_index <- match(colnames(counts), obs_ids)
  if (any(is.na(obs_index))) stop("SpatialInferCNV cell identifiers do not match the obs table.")
  annotation <- data.frame(
    cell_id = colnames(counts),
    # The original-ST per-cell HMM example uses one shared label. Supplying a
    # cell-type label here would introduce supervision that example does not.
    annotation = rep(sample_id, ncol(counts)),
    stringsAsFactors = FALSE
  )
  annotation_path <- file.path(input_dir, "annotations.tsv")
  write.table(
    annotation,
    annotation_path,
    sep = "\t",
    quote = FALSE,
    row.names = FALSE,
    col.names = FALSE
  )
  write.table(
    counts,
    file.path(input_dir, "counts.tsv"),
    sep = "\t",
    quote = FALSE,
    col.names = NA
  )
  write.table(
    data.frame(cell_id = colnames(counts)),
    file.path(input_dir, "retained_cells.tsv"),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
  )

  message("[spatialinfercnv] creating native inferCNV object")
  infer_object <- infercnv::CreateInfercnvObject(
    raw_counts_matrix = as.matrix(counts),
    gene_order_file = gene_order_file,
    annotations_file = annotation_path,
    delim = "\t",
    ref_group_names = NULL,
    chr_exclude = c("chrM")
  )

  # These are the exact inferCNV settings in SpatialInferCNV's user guide.
  message("[spatialinfercnv] running documented native settings")
  infer_result <- tryCatch(
    infercnv::run(
      infer_object,
      cutoff = 0.1,
      out_dir = native_dir,
      cluster_by_groups = TRUE,
      denoise = TRUE,
      HMM = TRUE,
      analysis_mode = "cells",
      HMM_report_by = "cell",
      num_threads = n_threads
    ),
    error = function(e) {
      # inferCNV's optional post-hoc Bayesian-network CNV filter (step 18) can
      # OOM / fail on large inputs *after* the per-cell HMM prediction (step 17)
      # is already written. The HMM gene output is what standardization needs,
      # so tolerate a late failure if that file now exists.
      if (length(find_hmm_gene_outputs()) == 0) stop(e)
      message("[spatialinfercnv] WARNING: inferCNV errored after the HMM step (",
              conditionMessage(e), "); continuing from the completed HMM output.")
      NULL
    }
  )
  if (!is.null(infer_result)) {
    saveRDS(infer_result, file.path(outdir, "spatialinfercnv_result.rds"))
  }
  hmm_candidates <- find_hmm_gene_outputs()
}

if (length(hmm_candidates) == 0) {
  stop("SpatialInferCNV/inferCNV completed but no per-cell HMM gene output was found.")
}
hmm_path <- hmm_candidates[[1]]
if (native_only) {
  writeLines(hmm_path, file.path(outdir, "native_hmm_path.txt"))
  message("[spatialinfercnv] native output ready; standardization deferred to chunked reader")
  quit(save = "no", status = 0)
}
hmm <- read.delim(hmm_path, stringsAsFactors = FALSE)
required_hmm <- c("cell_group_name", "state", "gene")
if (length(setdiff(required_hmm, colnames(hmm))) > 0) {
  stop("SpatialInferCNV HMM output has an unexpected schema.")
}
hmm$gene_id <- sub("\\..*$", "", as.character(hmm$gene))
hmm$centered_state <- as.numeric(hmm$state) - 3

profile_ids <- obs_ids[as.character(obs[[profile_obs_column]]) %in% profile_obs_values]
retained_path <- file.path(input_dir, "retained_cells.tsv")
if (file.exists(retained_path)) {
  retained_cells <- as.character(read.delim(retained_path, stringsAsFactors = FALSE)[[1]])
} else {
  retained_cells <- unique(as.character(hmm$cell_group_name))
}
profile_cells <- intersect(profile_ids, retained_cells)
if (length(profile_cells) == 0) {
  stop("No shared evaluation tumor cells remain after SpatialInferCNV QC.")
}

profile_events <- hmm[hmm$cell_group_name %in% profile_cells, , drop = FALSE]
event_sums <- tapply(profile_events$centered_state, profile_events$gene_id, sum, na.rm = TRUE)
gene_order$CNV_value <- 0
matched_events <- match(gene_order$gene_id, names(event_sums))
has_event <- !is.na(matched_events)
gene_order$CNV_value[has_event] <- as.numeric(event_sums[matched_events[has_event]]) / length(profile_cells)
gene_order$gene <- unname(symbol_by_ensembl[gene_order$gene_id])
gene_order$gene[is.na(gene_order$gene) | !nzchar(gene_order$gene)] <- gene_order$gene_id[
  is.na(gene_order$gene) | !nzchar(gene_order$gene)
]
profile <- gene_order[
  gene_order$gene_id %in% ensembl_ids,
  c("gene", "chromosome", "start", "end", "CNV_value")
]
profile$n_profile_cells <- length(profile_cells)
write.table(profile, file.path(outdir, "gene_profile.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

event_counts <- table(as.character(hmm$cell_group_name))
scores <- data.frame(
  cell_id = retained_cells,
  n_altered_genes = as.integer(event_counts[retained_cells]),
  stringsAsFactors = FALSE
)
scores$n_altered_genes[is.na(scores$n_altered_genes)] <- 0L
scores$fraction_altered_genes <- scores$n_altered_genes / max(1, nrow(profile))
write.table(scores, file.path(outdir, "cell_scores.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

metadata <- data.frame(
  key = c(
    "method", "package_version", "source_revision", "parameter_policy",
    "supervision", "native_qc", "profile_selection", "n_retained_cells",
    "n_profile_cells", "n_profile_genes", "native_hmm_file"
  ),
  value = c(
    "spatialinfercnv",
    if (requireNamespace("infercnv", quietly = TRUE)) as.character(packageVersion("infercnv")) else "reused_native_output",
    source_revision,
    "SpatialInferCNV_userguide_settings",
    "native_no_reference_group_single_sample_annotation",
    "total_counts>=500",
    paste0(profile_obs_column, " in [", paste(profile_obs_values, collapse = ","), "]"),
    length(retained_cells), length(profile_cells), nrow(profile), hmm_path
  ),
  stringsAsFactors = FALSE
)
write.table(metadata, file.path(outdir, "method_metadata.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
message("[spatialinfercnv] done")

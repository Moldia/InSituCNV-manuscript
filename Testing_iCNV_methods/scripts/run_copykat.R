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
outdir <- get_arg("outdir")
sample_id <- get_arg("sample")
n_cores <- as.integer(get_arg("n-cores", "1"))
profile_obs_column <- get_arg("profile-obs-column", "status")
profile_obs_values <- csv_values(get_arg("profile-obs-values", "tumor"))
reuse_native <- toupper(get_arg("reuse-native-output", "FALSE")) == "TRUE"
native_only <- toupper(get_arg("native-only", "FALSE")) == "TRUE"
source_revision <- get_arg("source-revision", "unknown")

if (is.null(counts_file) || is.null(obs_file) || is.null(outdir) || is.null(sample_id)) {
  stop("Missing required arguments: --counts --obs --outdir --sample")
}

dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

find_one <- function(pattern) {
  hits <- list.files(outdir, pattern = pattern, full.names = TRUE)
  if (length(hits) == 0) return(NULL)
  hits[[1]]
}

pred_file <- find_one("copykat_prediction\\.txt$")
gene_cnv_file <- find_one("_raw_results_gene_by_cell\\.txt$")

if (!reuse_native || is.null(pred_file) || is.null(gene_cnv_file)) {
  if (!requireNamespace("copykat", quietly = TRUE)) {
    stop(
      "R package 'copykat' is not installed. Install the pinned official source ",
      "checkout before running, or set reuse_native_outputs=true when native outputs exist."
    )
  }
  if (!requireNamespace("stringr", quietly = TRUE)) {
    stop("R package 'stringr' is required by copykat.")
  }

  suppressPackageStartupMessages(library(copykat))
  suppressPackageStartupMessages(library(stringr))
  message("[copykat] reading raw counts")
  counts <- read.delim(counts_file, check.names = FALSE, row.names = 1)
  rawmat <- as.matrix(counts)

  old_wd <- getwd()
  setwd(outdir)
  on.exit(setwd(old_wd), add = TRUE)

  # Keep all biological/model parameters at CopyKAT 1.2.5 defaults. Only the
  # sample label and computational core count are supplied.
  message("[copykat] running native defaults")
  res <- copykat(rawmat = rawmat, sam.name = sample_id, n.cores = n_cores)
  saveRDS(res, file.path(outdir, "copykat_result.rds"))
  setwd(old_wd)

  pred_file <- find_one("copykat_prediction\\.txt$")
  gene_cnv_file <- find_one("_raw_results_gene_by_cell\\.txt$")
  if (is.null(pred_file) && !is.null(res$prediction)) {
    pred <- res$prediction
    pred_file <- file.path(outdir, paste0(sample_id, "_copykat_prediction.txt"))
    write.table(pred, pred_file, sep = "\t", quote = FALSE, row.names = FALSE)
  } else if (!is.null(pred_file)) {
    pred <- read.delim(pred_file, check.names = FALSE)
  } else {
    stop("CopyKAT completed but no prediction table was found.")
  }
} else {
  message("[copykat] reusing existing native outputs")
  pred <- read.delim(pred_file, check.names = FALSE)
}

if (native_only) {
  if (is.null(pred_file) || !file.exists(pred_file) ||
      is.null(gene_cnv_file) || !file.exists(gene_cnv_file)) {
    stop("CopyKAT native stage completed without reusable prediction/CNA outputs.")
  }
  message("[copykat] native inference done")
  quit(save = "no", status = 0)
}

if (is.null(gene_cnv_file) || !file.exists(gene_cnv_file)) {
  stop("CopyKAT gene-by-cell CNA output was not found; cannot build a WES profile.")
}

if ("cell.names" %in% colnames(pred)) {
  cell_id <- as.character(pred[["cell.names"]])
} else if ("cell" %in% colnames(pred)) {
  cell_id <- as.character(pred[["cell"]])
} else {
  cell_id <- rownames(pred)
}
if ("copykat.pred" %in% colnames(pred)) {
  native_call <- as.character(pred[["copykat.pred"]])
} else if ("prediction" %in% colnames(pred)) {
  native_call <- as.character(pred[["prediction"]])
} else {
  stop("CopyKAT prediction table has no recognized prediction column.")
}

native_lower <- tolower(native_call)
status_call <- ifelse(
  native_lower == "aneuploid", "tumor",
  ifelse(native_lower == "diploid", "normal", "unassigned")
)
std <- data.frame(
  cell_id = cell_id,
  cnv_call = status_call,
  status_call = status_call,
  native_call = native_call,
  stringsAsFactors = FALSE
)
std <- std[!is.na(std$cell_id) & nzchar(std$cell_id), ]
write.table(std, file.path(outdir, "cell_calls.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

obs <- read.delim(obs_file, check.names = FALSE, stringsAsFactors = FALSE)
if (!(profile_obs_column %in% colnames(obs))) {
  stop(paste0("Profile column is absent from obs: ", profile_obs_column))
}
obs_ids <- as.character(obs[[1]])
profile_ids <- obs_ids[as.character(obs[[profile_obs_column]]) %in% profile_obs_values]

message("[copykat] standardizing gene-level CNA output")
gene_cnv <- read.delim(gene_cnv_file, check.names = FALSE, stringsAsFactors = FALSE)
annotation_columns <- c(
  "abspos", "chromosome_name", "start_position", "end_position",
  "ensembl_gene_id", "hgnc_symbol", "band"
)
missing_annotation <- setdiff(annotation_columns, colnames(gene_cnv))
if (length(missing_annotation) > 0) {
  stop(paste("CopyKAT gene CNA table is missing:", paste(missing_annotation, collapse = ", ")))
}
profile_cell_columns <- intersect(profile_ids, colnames(gene_cnv))
if (length(profile_cell_columns) == 0) {
  stop("No shared evaluation tumor cells are present in CopyKAT's defined-cell CNA matrix.")
}
cnv_values <- rowMeans(
  as.matrix(gene_cnv[, profile_cell_columns, drop = FALSE]),
  na.rm = TRUE
)
profile <- data.frame(
  gene = as.character(gene_cnv$hgnc_symbol),
  chromosome = paste0("chr", as.character(gene_cnv$chromosome_name)),
  start = as.numeric(gene_cnv$start_position),
  end = as.numeric(gene_cnv$end_position),
  CNV_value = cnv_values,
  n_profile_cells = length(profile_cell_columns),
  stringsAsFactors = FALSE
)
profile <- profile[
  !is.na(profile$gene) & nzchar(profile$gene) &
    is.finite(profile$start) & is.finite(profile$end) & is.finite(profile$CNV_value),
]
write.table(profile, file.path(outdir, "gene_profile.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

metadata <- data.frame(
  key = c(
    "method", "package_version", "source_revision", "parameter_policy",
    "supervision", "profile_selection", "n_input_predictions",
    "n_defined_cna_cells", "n_profile_cells", "n_profile_genes"
  ),
  value = c(
    "copykat",
    if (requireNamespace("copykat", quietly = TRUE)) as.character(packageVersion("copykat")) else "not_loaded_reused_output",
    source_revision,
    "copykat_1.2.5_native_defaults",
    "native_unsupervised",
    paste0(profile_obs_column, " in [", paste(profile_obs_values, collapse = ","), "]"),
    nrow(std),
    length(setdiff(colnames(gene_cnv), annotation_columns)),
    length(profile_cell_columns),
    nrow(profile)
  ),
  stringsAsFactors = FALSE
)
write.table(metadata, file.path(outdir, "method_metadata.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
message("[copykat] done")

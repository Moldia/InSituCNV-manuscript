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
n_cores <- as.integer(get_arg("n-cores", "20"))
profile_obs_column <- get_arg("profile-obs-column", "status")
profile_obs_values <- csv_values(get_arg("profile-obs-values", "tumor"))
source_revision <- get_arg("source-revision", "unknown")
reuse_native <- toupper(get_arg("reuse-native-output", "FALSE")) == "TRUE"
native_only <- toupper(get_arg("native-only", "FALSE")) == "TRUE"

if (is.null(counts_file) || is.null(obs_file) || is.null(outdir) || is.null(sample_id)) {
  stop("Missing required arguments: --counts --obs --outdir --sample")
}
if (!requireNamespace("SCEVAN", quietly = TRUE)) {
  stop(
    "R package 'SCEVAN' is not installed. Install the pinned official source checkout ",
    "and its documented dependencies before running this method."
  )
}

suppressPackageStartupMessages(library(SCEVAN))
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
result_path <- file.path(outdir, "scevan_result.rds")
if (!reuse_native) {
  message("[scevan] reading raw counts")
  counts <- read.delim(counts_file, check.names = FALSE, row.names = 1)
  count_mtx <- as.matrix(counts)

  # Preserve all SCEVAN biological defaults. par_cores and output_dir are purely
  # computational/output settings; no supplied normal cells or WES information.
  message("[scevan] running pipelineCNA with native defaults")
  class_df <- pipelineCNA(
    count_mtx = count_mtx,
    sample = sample_id,
    par_cores = n_cores,
    output_dir = outdir
  )
  saveRDS(class_df, result_path)
  all_cells <- colnames(count_mtx)
} else {
  if (!file.exists(result_path)) {
    stop("SCEVAN native class result is missing: ", result_path)
  }
  message("[scevan] reusing existing native outputs")
  class_df <- readRDS(result_path)
  obs_for_cells <- read.delim(obs_file, check.names = FALSE, stringsAsFactors = FALSE)
  all_cells <- as.character(obs_for_cells[[1]])
}

cna_path <- file.path(outdir, paste0(sample_id, "_CNAmtx.RData"))
annot_path <- file.path(outdir, paste0(sample_id, "_count_mtx_annot.RData"))
if (native_only) {
  if (!file.exists(cna_path) || !file.exists(annot_path) || !file.exists(result_path)) {
    stop("SCEVAN native stage completed without its reusable CNA/class outputs.")
  }
  message("[scevan] native inference done")
  quit(save = "no", status = 0)
}

native_class <- rep("filtered", length(all_cells))
names(native_class) <- all_cells
matched <- intersect(rownames(class_df), all_cells)
native_class[matched] <- as.character(class_df[matched, "class"])
native_lower <- tolower(native_class)
status_call <- ifelse(
  native_lower == "tumor", "tumor",
  ifelse(native_lower == "normal", "normal", "unassigned")
)
calls <- data.frame(
  cell_id = all_cells,
  cnv_call = unname(status_call),
  status_call = unname(status_call),
  native_call = unname(native_class),
  stringsAsFactors = FALSE
)
if ("subclone" %in% colnames(class_df)) {
  clone_id <- rep(NA_character_, length(all_cells))
  names(clone_id) <- all_cells
  clone_id[matched] <- as.character(class_df[matched, "subclone"])
  calls$clone_id <- unname(clone_id)
}
write.table(calls, file.path(outdir, "cell_calls.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

if (!file.exists(cna_path) || !file.exists(annot_path)) {
  stop("SCEVAN completed but its CNA matrix or gene annotation output is missing.")
}
cna_env <- new.env(parent = emptyenv())
load(cna_path, envir = cna_env)
cna_object_candidates <- c("CNA_mtx", "CNA_mtx_relat")
cna_object_name <- cna_object_candidates[
  vapply(cna_object_candidates, exists, logical(1), envir = cna_env, inherits = FALSE)
][1]
if (length(cna_object_name) == 0 || is.na(cna_object_name)) {
  stop(
    "SCEVAN CNA RData contains neither CNA_mtx nor CNA_mtx_relat. Objects: ",
    paste(ls(cna_env), collapse = ", ")
  )
}
CNA_mtx <- get(cna_object_name, envir = cna_env)
message(
  "[scevan] standardizing native object ", cna_object_name,
  " with dimensions ", paste(dim(CNA_mtx), collapse = "x")
)
annot_env <- new.env(parent = emptyenv())
load(annot_path, envir = annot_env)
if (!exists("count_mtx_annot", envir = annot_env, inherits = FALSE)) {
  stop("SCEVAN annotation RData does not contain count_mtx_annot.")
}
count_mtx_annot <- get("count_mtx_annot", envir = annot_env)

obs <- read.delim(obs_file, check.names = FALSE, stringsAsFactors = FALSE)
if (!(profile_obs_column %in% colnames(obs))) {
  stop(paste0("Profile column is absent from obs: ", profile_obs_column))
}
profile_ids <- as.character(obs[[1]])[
  as.character(obs[[profile_obs_column]]) %in% profile_obs_values
]

write_profile <- function(cell_ids, output_file) {
  profile_cells <- intersect(cell_ids, colnames(CNA_mtx))
  if (length(profile_cells) == 0) return(NULL)
  values <- rowMeans(as.matrix(CNA_mtx[, profile_cells, drop = FALSE]), na.rm = TRUE)
  n <- min(length(values), nrow(count_mtx_annot))
  profile <- data.frame(
    gene = as.character(count_mtx_annot$gene_name[seq_len(n)]),
    chromosome = paste0("chr", as.character(count_mtx_annot$seqnames[seq_len(n)])),
    start = as.numeric(count_mtx_annot$start[seq_len(n)]),
    end = as.numeric(count_mtx_annot$end[seq_len(n)]),
    CNV_value = values[seq_len(n)],
    n_profile_cells = length(profile_cells),
    stringsAsFactors = FALSE
  )
  profile <- profile[
    !is.na(profile$gene) & nzchar(profile$gene) &
      is.finite(profile$start) & is.finite(profile$end) & is.finite(profile$CNV_value),
  ]
  write.table(profile, output_file, sep = "\t", quote = FALSE, row.names = FALSE)
  profile
}

profile <- write_profile(profile_ids, file.path(outdir, "gene_profile.tsv"))
if (is.null(profile)) {
  stop("No shared evaluation tumor cells remain in SCEVAN's CNA matrix.")
}
native_tumor <- rownames(class_df)[tolower(as.character(class_df$class)) == "tumor"]
write_profile(native_tumor, file.path(outdir, "gene_profile_native_tumor.tsv"))

metadata <- data.frame(
  key = c(
    "method", "package_version", "source_revision", "parameter_policy",
    "supervision", "profile_selection", "n_input_cells", "n_profile_cells",
    "n_profile_genes"
  ),
  value = c(
    "scevan", as.character(packageVersion("SCEVAN")), source_revision,
    "SCEVAN_1.0.3_native_defaults", "native_unsupervised",
    paste0(profile_obs_column, " in [", paste(profile_obs_values, collapse = ","), "]"),
    length(all_cells), unique(profile$n_profile_cells), nrow(profile)
  ),
  stringsAsFactors = FALSE
)
write.table(metadata, file.path(outdir, "method_metadata.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(cna_object_name, file.path(outdir, "scevan_cna_object_name.txt"))
message("[scevan] done")

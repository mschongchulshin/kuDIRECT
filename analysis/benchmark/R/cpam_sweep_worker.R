#!/usr/bin/env Rscript
# cpam with its threshold swept (Supplementary Fig. 2): the runs of sim_cascade_worker.R (tool cpam) and of
# values_runs_worker.R (tool cpam_lvl) with two changes only, estimate_changepoint(o, deg_threshold = 0.2) and
# results(o, p_threshold = 0.2, remove_null_targets = FALSE), so that every feature with an adjusted P (q_val_target,
# the p_gam value results() filters on) below 0.2 keeps its adjusted P, change point and shape. The calls at a threshold
# a <= 0.2 are then the features with p < a and a shape other than "null" (what results(p_threshold = a) returns).
#
# Rscript cpam_sweep_worker.R <mode> <data dir> <output file> [parts]
#   mode single  sim_cascade_worker.R cpam: round(2^X) without a constant (raw); parts cc,co (default) or cc
#   mode lag     sim_cascade_worker.R cpam on a lag data set: counts with the constant (shift); parts as single
#   mode lvl     values_runs_worker.R cpam_lvl: one case-control run per genotype (dose High against Low), shift counts,
#                results with add_lfc = TRUE
a <- commandArgs(trailingOnly = TRUE)
mode <- a[1]; dir <- a[2]; out <- a[3]
parts <- if (length(a) >= 4) strsplit(a[4], ",")[[1]] else c("cc", "co")
if (file.exists(out)) quit(save = "no")
DEG <- 0.2; PTH <- 0.2
X <- as.matrix(read.delim(file.path(dir, "X.tsv"), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
X <- X[, meta$sample]
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
none <- function(e) if (grepl("No targets selected", conditionMessage(e))) data.frame(target_id = character(0), p = numeric(0), cp = numeric(0), shape = character(0)) else stop(e)
shift_counts <- function(M) { Y <- if (min(M) < 2) M - min(M) + 2 else M; if (max(Y) > 30) Y <- Y - (max(Y) - 30)
                              x <- round(2^Y); storage.mode(x) <- "integer"; x }
raw_counts <- function(M) { x <- round(2^M); storage.mode(x) <- "integer"; x }
wd <- file.path(tempdir(), paste("cpamsweep", basename(dirname(dir)), basename(dir), mode, sep = "_")); dir.create(wd, showWarnings = FALSE); setwd(wd)
set.seed(1)
suppressMessages({library(cpam); library(dplyr)})
t0 <- proc.time()[["elapsed"]]

cc_run <- function(cnt, tms, cas, add_lfc) {
  ed <- data.frame(sample = colnames(cnt), time = tms, condition = ifelse(cas, "treatment", "control"))
  tryCatch({
    o <- quiet({o <- prepare_cpam(exp_design = ed, count_matrix = cnt, model_type = "case-control", condition_var = "condition",
                                  case_value = "treatment", bootstrap = FALSE, gene_level = TRUE, normalize = TRUE, num_cores = 1)
                o <- compute_p_values(o); o <- estimate_changepoint(o, deg_threshold = DEG); select_shape(o)})
    as.data.frame(quiet(cpam::results(o, p_threshold = PTH, add_lfc = add_lfc, add_counts = FALSE, remove_null_targets = FALSE)))
  }, error = none)
}
co_run <- function(cnt, tms) {
  ed <- data.frame(sample = colnames(cnt), time = tms)
  tryCatch({
    o2 <- quiet({o2 <- prepare_cpam(exp_design = ed, count_matrix = cnt, model_type = "case-only", bootstrap = FALSE,
                                    gene_level = TRUE, normalize = TRUE, num_cores = 1)
                 o2 <- compute_p_values(o2); o2 <- estimate_changepoint(o2, deg_threshold = DEG); select_shape(o2)})
    as.data.frame(quiet(cpam::results(o2, p_threshold = PTH, add_lfc = FALSE, add_counts = FALSE, remove_null_targets = FALSE)))
  }, error = none)
}
put <- function(df, r, pre) {
  m <- match(df$feature, r$target_id)
  df[[paste0(pre, "_q")]] <- as.numeric(r$p[m])
  df[[paste0(pre, "_cp")]] <- as.numeric(r$cp[m])
  df[[paste0(pre, "_shape")]] <- if ("shape" %in% names(r)) as.character(r$shape[m]) else NA_character_
  df
}

res <- try({
  if (mode %in% c("single", "lag")) {
    cnt <- if (mode == "single") raw_counts(X) else shift_counts(X)
    tms <- meta$time; cas <- meta$arm == "case"
    df <- data.frame(feature = rownames(X))
    if ("cc" %in% parts) df <- put(df, cc_run(cnt, tms, cas, FALSE), "cc")
    if ("co" %in% parts) df <- put(df, co_run(cnt[, cas, drop = FALSE], tms[cas]), "co")
    df
  } else if (mode == "lvl") {
    df <- data.frame(feature = rownames(X))
    for (g in c("WT", "KO")) {
      s <- meta$geno == g
      Xs <- X[, s, drop = FALSE]; tms <- meta$time[s]; cas <- meta$dose[s] == "High"
      cnt <- shift_counts(Xs)
      r <- cc_run(cnt, tms, cas, TRUE)
      p <- tolower(g)
      df <- put(df, r, p)
      m <- match(df$feature, r$target_id)
      lc <- grep("^lfc\\.", names(r), value = TRUE)
      for (c in lc) df[[paste0(p, "_lfc_", sub("^lfc\\.", "", c))]] <- as.numeric(r[[c]][m])
    }
    df
  } else stop("unknown mode ", mode)
}, silent = TRUE)

el <- proc.time()[["elapsed"]] - t0
if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out))
} else {
  num <- vapply(res, is.numeric, logical(1))
  res[num] <- lapply(res[num], function(v) ifelse(is.na(v), NA, sprintf("%.17g", v)))
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE, na = "NA"); file.rename(tmp, out)
  writeLines(sprintf("%.1f", el), sub("\\.tsv$", ".time", out))
}
unlink(wd, recursive = TRUE)

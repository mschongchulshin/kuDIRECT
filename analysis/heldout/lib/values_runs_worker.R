#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
none <- function(e) if (grepl("No targets selected", conditionMessage(e))) data.frame(target_id = character(0), cp = numeric(0), shape = character(0)) else stop(e)

if (a[1] != "heldout") stop("usage: Rscript values_runs_worker.R heldout <contrast> <draw> <half> <tool>")
{
  cid <- a[2]; draw <- as.integer(a[3]); half <- a[4]; tool <- a[5]
  D <- file.path(Sys.getenv("HELDOUT_ROOT"), cid)
  out <- file.path(D, sprintf("%s_d%d_%s.tsv", tool, draw, half))
  if (file.exists(out)) quit(save = "no")
  wd <- file.path(tempdir(), paste(cid, draw, half, tool, sep = "_")); dir.create(wd, showWarnings = FALSE); setwd(wd)
  set.seed(draw)
  # as methods_worker.R reads the data
  X <- as.matrix(read.delim(gzfile(file.path(D, "X.tsv.gz")), row.names = 1, check.names = FALSE))
  meta <- read.delim(file.path(D, "meta.tsv"), stringsAsFactors = FALSE)
  sp <- read.delim(file.path(D, "splits.tsv"), stringsAsFactors = FALSE)
  lo <- min(X); S <- max(1, floor(2147483647 / 2^(max(X) - lo)) / 4)
  ids <- sp$sample[sp$draw == draw & sp$half == half]
  meta <- meta[match(ids, meta$sample), ]
  meta <- meta[order(meta$group, meta$time), ]
  X <- X[, meta$sample, drop = FALSE]
  ctl <- meta$group == "control"; cas <- meta$group == "case"
  common <- sort(intersect(unique(meta$time[ctl]), unique(meta$time[cas])))
  keep <- meta$time %in% common
  meta <- meta[keep, ]; X <- X[, keep, drop = FALSE]; ctl <- ctl[keep]; cas <- cas[keep]
  tms <- meta$time
  to_counts <- function(m) { x <- round(2^(m - lo) * S); storage.mode(x) <- "integer"; x }
  res <- try({
    if (tool == "cpam_co") {
      suppressMessages({library(cpam); library(dplyr)})
      cnt <- to_counts(X)
      ed <- data.frame(sample = colnames(cnt), time = tms, condition = ifelse(cas, "treatment", "control"))
      ro <- tryCatch({
        o2 <- quiet({o2 <- prepare_cpam(exp_design = ed[cas, c("sample", "time")], count_matrix = cnt[, cas, drop = FALSE],
                                        model_type = "case-only", bootstrap = FALSE, gene_level = TRUE, normalize = TRUE, num_cores = 1)
                     o2 <- compute_p_values(o2); o2 <- estimate_changepoint(o2); select_shape(o2)})
        as.data.frame(quiet(cpam::results(o2, p_threshold = 0.05, add_lfc = FALSE, add_counts = FALSE)))
      }, error = none)
      df <- data.frame(feature = rownames(X), co_sig = rownames(X) %in% ro$target_id, co_cp = NA_real_, co_shape = NA_character_)
      m <- match(df$feature, ro$target_id); df$co_cp <- as.numeric(ro$cp[m])
      if ("shape" %in% names(ro)) df$co_shape <- as.character(ro$shape[m])
      df
    } else stop("unknown tool ", tool)
  }, silent = TRUE)
}

if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out))
} else {
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}
unlink(wd, recursive = TRUE)

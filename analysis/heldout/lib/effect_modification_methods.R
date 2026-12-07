#!/usr/bin/env Rscript
# edgeR, DESeq2 and cpam on the analysed half of a split of <out>/effect_modification, built as Fig. 2a builds them
# (the workers of the simulation benchmark; analysis/benchmark/R/values_runs_worker.R cpam_lvl) with the pseudo-count
# scale of methods_worker.R (to_counts: round(2^(m - lo) * S), lo and S from the whole contrast).
# Usage: Rscript effect_modification_methods.R <cid> <draw> <edger|deseq2|cpam>. Writes out/effect_modification/<cid>/<tool>_d<draw>.tsv
#   edger, deseq2: feature, iq_k (BH q of the per-time-point interaction), wt_k, ko_k (BH q of the intervention difference in the second control / second intervention group),
#                  lfc_wt_k, lfc_ko_k (logFC / log2FoldChange of that difference) -- the columns of limma_d<draw>.tsv
#   cpam: feature, wt_sig, wt_cp, wt_lfc_<t>_ctrl / _case, ko_... (cpam case-control per level, add_lfc = TRUE)
# The R library comes from R_LIBS (run_heldout.py --rlib).
a <- commandArgs(trailingOnly = TRUE); cid <- a[1]; d <- as.integer(a[2]); tool <- a[3]
dir <- file.path(Sys.getenv("EFFECT_MODIFICATION_ROOT"), cid)
out <- file.path(dir, sprintf("%s_d%d.tsv", tool, d))
if (file.exists(out)) quit(save = "no")
wd <- file.path(tempdir(), paste(cid, d, tool, sep = "_")); dir.create(wd, showWarnings = FALSE); setwd(wd)
set.seed(d)
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
X <- as.matrix(read.delim(gzfile(file.path(dir, "X.tsv.gz")), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
sp <- read.delim(file.path(dir, "splits.tsv"), stringsAsFactors = FALSE)
lo <- min(X); S <- max(1, floor(2147483647 / 2^(max(X) - lo)) / 4)
to_counts <- function(m) { x <- round(2^(m - lo) * S); storage.mode(x) <- "integer"; x }
ids <- sp$sample[sp$draw == d & sp$half == "analysed"]
meta <- meta[match(ids, meta$sample), ]; X <- X[, meta$sample]
days <- sort(unique(meta$time)); K <- length(days)
cnt <- to_counts(X)
cell <- factor(paste(meta$geno, meta$trt, match(meta$time, days), sep = "_"))
CI <- sprintf("(L2_trt_%d - L2_ctrl_%d) - (L1_trt_%d - L1_ctrl_%d)", 1:K, 1:K, 1:K, 1:K)
CG <- c(sprintf("L1_trt_%d - L1_ctrl_%d", 1:K, 1:K), sprintf("L2_trt_%d - L2_ctrl_%d", 1:K, 1:K))
none <- function(e) if (grepl("No targets selected", conditionMessage(e))) data.frame(target_id = character(0), cp = numeric(0), shape = character(0)) else stop(e)
res <- try({
  df <- data.frame(feature = rownames(X))
  if (tool == "edger") {
    suppressMessages(library(edgeR))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    fit <- glmQLFit(estimateDisp(normLibSizes(DGEList(cnt)), des), des)
    cmi <- makeContrasts(contrasts = CI, levels = des); cmg <- makeContrasts(contrasts = CG, levels = des)
    for (j in 1:K) df[[paste0("iq_", j)]] <- p.adjust(glmQLFTest(fit, contrast = cmi[, j])$table$PValue, "BH")
    for (j in 1:K) {
      tw <- glmQLFTest(fit, contrast = cmg[, j])$table; tk <- glmQLFTest(fit, contrast = cmg[, K + j])$table
      df[[paste0("wt_", j)]] <- p.adjust(tw$PValue, "BH"); df[[paste0("ko_", j)]] <- p.adjust(tk$PValue, "BH")
      df[[paste0("lfc_wt_", j)]] <- tw$logFC; df[[paste0("lfc_ko_", j)]] <- tk$logFC
    }
  } else if (tool == "deseq2") {
    suppressMessages(library(DESeq2))
    dds <- quiet(DESeq(quiet(DESeqDataSetFromMatrix(cnt, data.frame(cell = cell, row.names = colnames(X)), ~ 0 + cell))))
    lv <- paste0("cell", levels(cell))
    W <- function(pos, neg) { w <- setNames(rep(0, length(lv)), lv); w[paste0("cell", pos)] <- 1; w[paste0("cell", neg)] <- -1; unname(w) }
    for (j in 1:K) {
      q <- results(dds, contrast = W(c(paste0("L2_trt_", j), paste0("L1_ctrl_", j)), c(paste0("L2_ctrl_", j), paste0("L1_trt_", j))))$padj
      q[is.na(q)] <- 1; df[[paste0("iq_", j)]] <- q
    }
    for (j in 1:K) {
      rw <- results(dds, contrast = W(paste0("L1_trt_", j), paste0("L1_ctrl_", j)))
      rk <- results(dds, contrast = W(paste0("L2_trt_", j), paste0("L2_ctrl_", j)))
      qw <- rw$padj; qw[is.na(qw)] <- 1; qk <- rk$padj; qk[is.na(qk)] <- 1
      df[[paste0("wt_", j)]] <- qw; df[[paste0("ko_", j)]] <- qk
      df[[paste0("lfc_wt_", j)]] <- rw$log2FoldChange; df[[paste0("lfc_ko_", j)]] <- rk$log2FoldChange
    }
  } else if (tool == "cpam") {
    suppressMessages({library(cpam); library(dplyr)})
    for (g in c("L1", "L2")) {
      s <- meta$geno == g; p <- if (g == "L1") "wt" else "ko"
      cs <- cnt[, s, drop = FALSE]; tms <- meta$time[s]; cas <- meta$trt[s] == "trt"
      ed <- data.frame(sample = colnames(cs), time = tms, condition = ifelse(cas, "treatment", "control"))
      rc <- tryCatch({
        o <- quiet({o <- prepare_cpam(exp_design = ed, count_matrix = cs, model_type = "case-control", condition_var = "condition",
                                      case_value = "treatment", bootstrap = FALSE, gene_level = TRUE, normalize = TRUE, num_cores = 1)
                    o <- compute_p_values(o); o <- estimate_changepoint(o); select_shape(o)})
        as.data.frame(quiet(cpam::results(o, p_threshold = 0.05, add_lfc = TRUE, add_counts = FALSE)))
      }, error = none)
      m <- match(rownames(X), rc$target_id)
      df[[paste0(p, "_sig")]] <- rownames(X) %in% rc$target_id; df[[paste0(p, "_cp")]] <- as.numeric(rc$cp[m])
      for (cn in grep("^lfc[.]", names(rc), value = TRUE)) df[[paste0(p, "_lfc_", sub("^lfc[.]", "", cn))]] <- as.numeric(rc[[cn]][m])
    }
  } else stop("unknown tool ", tool)
  df
}, silent = TRUE)
if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("[.]tsv$", ".fail", out))
} else {
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "	", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}
unlink(wd, recursive = TRUE)

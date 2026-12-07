#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; tool <- a[2]
out <- file.path(dir, paste0(tool, "_gapdays_lfc.tsv"))
if (file.exists(out)) quit(save = "no")
X <- as.matrix(read.delim(file.path(dir, "X.tsv"), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
X <- X[, meta$sample]
cnt <- round(2^X); storage.mode(cnt) <- "integer"
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
days <- sort(unique(meta$time)); K <- length(days)
cell <- factor(paste(meta$geno, meta$dose, match(meta$time, days), sep = "_"))
CONS <- c(sprintf("WT_High_%d - WT_Low_%d", 1:K, 1:K), sprintf("KO_High_%d - KO_Low_%d", 1:K, 1:K))
NM <- c(sprintf("wt_%d", 1:K), sprintf("ko_%d", 1:K))
res <- try({
  df <- data.frame(feature = rownames(X))
  L <- list()
  if (tool == "limma") {
    suppressMessages(library(limma))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    f2 <- eBayes(contrasts.fit(lmFit(X, des), makeContrasts(contrasts = CONS, levels = des)))
    for (j in seq_along(CONS)) { df[[NM[j]]] <- p.adjust(f2$p.value[, j], "BH"); L[[NM[j]]] <- f2$coefficients[, j] }
  } else if (tool == "edger") {
    suppressMessages(library(edgeR))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    fit <- glmQLFit(estimateDisp(normLibSizes(DGEList(cnt)), des), des)
    cm <- makeContrasts(contrasts = CONS, levels = des)
    for (j in seq_along(CONS)) {
      tt <- glmQLFTest(fit, contrast = cm[, j])$table
      df[[NM[j]]] <- p.adjust(tt$PValue, "BH"); L[[NM[j]]] <- tt$logFC
    }
  } else if (tool == "deseq2") {
    suppressMessages(library(DESeq2))
    dds <- quiet(DESeq(quiet(DESeqDataSetFromMatrix(cnt, data.frame(cell = cell, row.names = colnames(X)), ~ 0 + cell))))
    lv <- paste0("cell", levels(cell))
    for (j in seq_along(CONS)) {
      g <- if (j <= K) "WT" else "KO"; t <- if (j <= K) j else j - K
      w <- setNames(rep(0, length(lv)), lv)
      w[paste0("cell", g, "_High_", t)] <- 1
      w[paste0("cell", g, "_Low_", t)] <- -1
      r <- results(dds, contrast = unname(w))
      q <- r$padj; q[is.na(q)] <- 1
      df[[NM[j]]] <- q; L[[NM[j]]] <- r$log2FoldChange
    }
  } else stop("unknown tool ", tool)
  for (j in seq_along(NM)) df[[paste0("lfc_", NM[j])]] <- as.numeric(L[[NM[j]]])
  df
}, silent = TRUE)
if (inherits(res, "try-error")) writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out)) else {
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}

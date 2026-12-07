#!/usr/bin/env Rscript
# limma on the analysed half, built as the simulation benchmark builds it: cell-means design, per-time-point
# interaction contrast
# (L2 trt - L2 ctrl) - (L1 trt - L1 ctrl), moderated t, BH across features within each time point; also the per-level
# intervention difference (q and logFC) that values.py reads for the timing and size constructions.
# Usage: Rscript effect_modification_limma.R <cid> <draw>. Writes out/effect_modification/<cid>/limma_d<draw>.tsv
# The R library comes from R_LIBS (run_heldout.py --rlib).
suppressMessages(library(limma))
a <- commandArgs(trailingOnly = TRUE); cid <- a[1]; d <- as.integer(a[2])
dir <- file.path(Sys.getenv("EFFECT_MODIFICATION_ROOT"), cid)
X <- as.matrix(read.delim(gzfile(file.path(dir, "X.tsv.gz")), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
sp <- read.delim(file.path(dir, "splits.tsv"), stringsAsFactors = FALSE)
ids <- sp$sample[sp$draw == d & sp$half == "analysed"]
meta <- meta[match(ids, meta$sample), ]; X <- X[, meta$sample]
days <- sort(unique(meta$time)); K <- length(days)
cell <- factor(paste(meta$geno, meta$trt, match(meta$time, days), sep = "_"))
des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
CI <- sprintf("(L2_trt_%d - L2_ctrl_%d) - (L1_trt_%d - L1_ctrl_%d)", 1:K, 1:K, 1:K, 1:K)
CG <- c(sprintf("L1_trt_%d - L1_ctrl_%d", 1:K, 1:K), sprintf("L2_trt_%d - L2_ctrl_%d", 1:K, 1:K))
fit <- lmFit(X, des)
fi <- eBayes(contrasts.fit(fit, makeContrasts(contrasts = CI, levels = des)))
fg <- eBayes(contrasts.fit(fit, makeContrasts(contrasts = CG, levels = des)))
df <- data.frame(feature = rownames(X))
for (j in 1:K) df[[paste0("iq_", j)]] <- p.adjust(fi$p.value[, j], "BH")
for (j in 1:K) { df[[paste0("wt_", j)]] <- p.adjust(fg$p.value[, j], "BH"); df[[paste0("ko_", j)]] <- p.adjust(fg$p.value[, K + j], "BH") }
for (j in 1:K) { df[[paste0("lfc_wt_", j)]] <- fg$coefficients[, j]; df[[paste0("lfc_ko_", j)]] <- fg$coefficients[, K + j] }
write.table(df, file.path(dir, sprintf("limma_d%d.tsv", d)), sep = "\t", quote = FALSE, row.names = FALSE)

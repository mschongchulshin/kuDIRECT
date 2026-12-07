# TMM normalization factors of the analysed RNA libraries (edgeR calcNormFactors, method "TMM", default settings, all
# genes), both genotypes of a layer together; writes inputs/tmm_factors_edgeR.tsv, which prepare_data.py reads.
# usage: python analysis/influenza/prepare_data.py --counts RAW --source SRC --write-counts DIR
#        Rscript analysis/influenza/prepare_tmm.R DIR OUT.tsv
suppressPackageStartupMessages(library(edgeR))
a <- commandArgs(trailingOnly = TRUE)
cat("edgeR", as.character(packageVersion("edgeR")), ";", R.version.string, "\n")
out <- list()
for (layer in c("lung_rna", "blood_rna", "mln_rna")) {
  C <- as.matrix(read.delim(file.path(a[1], paste0(layer, "_counts.tsv")), row.names = 1, check.names = FALSE))
  L <- read.delim(file.path(a[1], paste0(layer, "_libs.tsv")), row.names = 1, check.names = FALSE)
  stopifnot(identical(colnames(C), rownames(L)), all(colSums(C) == L$total_count))
  out[[length(out) + 1]] <- data.frame(layer = layer, sample_id = colnames(C),
                                       TMM = sprintf("%.17g", calcNormFactors(C, lib.size = L$total_count, method = "TMM")))
  cat(layer, ncol(C), "libraries\n")
}
write.table(do.call(rbind, out), a[2], sep = "\t", quote = FALSE, row.names = FALSE)

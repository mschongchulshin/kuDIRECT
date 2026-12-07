#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
prefix <- a[1]
PKG <- c("limma", "edgeR", "DESeq2", "maSigPro", "splineTimeR", "Biobase", "splines", "ImpulseDE2", "cpam", "dplyr",
         "Trendy", "DEtime", "gptk")
rows <- list()
for (p in PKG) {
  ok <- tryCatch({ suppressMessages(suppressWarnings(library(p, character.only = TRUE))); "" },
                 error = function(e) conditionMessage(e))
  d <- tryCatch(packageDescription(p), error = function(e) NULL)
  src <- ""
  if (!is.null(d) && !is.atomic(d)) {
    for (f in c("Repository", "RemoteType", "RemoteRepo", "RemoteSha", "biocViews")) {
      v <- d[[f]]
      if (!is.null(v) && f != "biocViews") src <- paste0(src, if (nchar(src)) "; " else "", f, "=", v)
      if (!is.null(v) && f == "biocViews" && !grepl("Repository", src)) src <- paste0(src, if (nchar(src)) "; " else "", "biocViews in DESCRIPTION")
    }
  }
  rows[[p]] <- data.frame(package = p, version = if (is.null(d) || is.atomic(d)) NA_character_ else d$Version,
                          library = if (is.null(d) || is.atomic(d)) NA_character_ else dirname(dirname(attr(d, "file"))),
                          source = src, load_error = ok)
}
tab <- do.call(rbind, rows)
write.table(tab, paste0(prefix, ".tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
sink(paste0(prefix, ".txt"))
cat(R.version.string, "\n\n.libPaths():\n")
cat(.libPaths(), sep = "\n")
cat("\n")
print(sessionInfo())
sink()
cat("written", paste0(prefix, ".txt"), paste0(prefix, ".tsv"), "\n")

#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; mode <- a[2]; tool <- a[3]
out <- file.path(dir, paste0(tool, ".tsv"))
if (file.exists(out)) quit(save = "no")
X <- as.matrix(read.delim(file.path(dir, "X.tsv"), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
X <- X[, meta$sample]
cnt <- round(2^X); storage.mode(cnt) <- "integer"
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
tms <- meta$time; common <- sort(unique(tms)); K <- length(common); tf <- factor(tms, levels = common)
wd <- file.path(tempdir(), basename(dir)); dir.create(wd, showWarnings = FALSE); setwd(wd)

res <- try({
  if (mode == "A") {
    cas <- meta$arm == "case"; ctl <- !cas
    grp <- factor(ifelse(cas, "case", "control"), levels = c("control", "case"))
    if (tool == "limmaF") {
      suppressMessages(library(limma))
      cell <- factor(paste0(ifelse(cas, "K", "C"), "_", match(tms, common)))
      des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
      cm <- makeContrasts(contrasts = sprintf("K_%d - C_%d", seq_len(K), seq_len(K)), levels = des)
      f2 <- eBayes(contrasts.fit(lmFit(X, des), cm))
      data.frame(feature = rownames(X), q = p.adjust(f2$F.p.value, "BH"))
    } else if (tool == "masigpro") {
      suppressMessages(library(maSigPro))
      ed <- data.frame(Time = tms, Replicate = as.integer(factor(paste(grp, tms))), control = as.integer(ctl),
                       case = as.integer(cas), row.names = colnames(X))
      d <- quiet(make.design.matrix(ed, degree = min(3, K - 1), time.col = 1, repl.col = 2, group.cols = 3:4))
      pv <- quiet(p.vector(X, d, Q = 0.05, MT.adjust = "BH", min.obs = 3))
      q <- rep(1, nrow(X)); names(q) <- rownames(X)
      if (pv$i > 0) {
        tfit <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))
        sg <- quiet(get.siggenes(tfit, rsq = 0.7, vars = "groups"))
        k <- grep("vscontrol", names(sg$sig.genes), ignore.case = TRUE)
        if (length(k)) { hit <- rownames(sg$sig.genes[[k[1]]]$sig.profiles); q[hit] <- 0 }
      }
      data.frame(feature = rownames(X), q = as.numeric(q))
    } else if (tool == "splinetimer") {
      suppressMessages({library(splineTimeR); library(Biobase)})
      pd <- data.frame(SampleName = colnames(X), Time = tms, Treatment = as.character(grp), row.names = colnames(X))
      es <- ExpressionSet(assayData = X, phenoData = AnnotatedDataFrame(pd))
      r <- quiet(splineDiffExprs(eSetObject = es, df = min(3, K - 1), cutoff.adj.pVal = 1, reference = "control",
                                 intercept = TRUE))
      data.frame(feature = rownames(X), q = as.numeric(r$adj.P.Val[match(rownames(X), rownames(r))]))
    } else if (tool == "edger") {
      suppressMessages(library(edgeR))
      y <- normLibSizes(DGEList(cnt)); des <- model.matrix(~ tf + grp + tf:grp)
      y <- estimateDisp(y, des); r <- glmQLFTest(glmQLFit(y, des), coef = grep("grp", colnames(des)))
      data.frame(feature = rownames(X), q = p.adjust(r$table$PValue, "BH"))
    } else if (tool == "deseq2") {
      suppressMessages(library(DESeq2))
      dds <- quiet(DESeqDataSetFromMatrix(cnt, data.frame(tf = tf, grp = grp, row.names = colnames(X)), ~ tf + grp + tf:grp))
      r <- results(quiet(DESeq(dds, test = "LRT", reduced = ~ tf)))
      q <- r$padj; q[is.na(q)] <- 1
      data.frame(feature = rownames(X), q = q)
    } else if (tool == "impulse") {
      suppressMessages(library(ImpulseDE2))
      ann <- data.frame(Sample = colnames(cnt), Condition = ifelse(cas, "case", "control"), Time = tms, row.names = colnames(cnt))
      o <- quiet(runImpulseDE2(matCountData = cnt, dfAnnotation = ann, boolCaseCtrl = TRUE, vecConfounders = NULL,
                               scaNProc = 1, boolIdentifyTransients = FALSE, boolVerbose = FALSE))
      r <- o$dfImpulseDE2Results
      data.frame(feature = rownames(X), q = as.numeric(r$padj[match(rownames(X), r$Gene)]))
    } else if (tool == "cpam") {
      suppressMessages({library(cpam); library(dplyr)})
      ed <- data.frame(sample = colnames(cnt), time = tms, condition = ifelse(cas, "treatment", "control"))
      rc <- tryCatch({
        o <- quiet({o <- prepare_cpam(exp_design = ed, count_matrix = cnt, model_type = "case-control",
                                      condition_var = "condition", case_value = "treatment", bootstrap = FALSE,
                                      gene_level = TRUE, normalize = TRUE, num_cores = 1)
                    o <- compute_p_values(o); o <- estimate_changepoint(o); select_shape(o)})
        as.data.frame(quiet(cpam::results(o, p_threshold = 0.05, add_lfc = FALSE, add_counts = FALSE)))
      }, error = function(e) if (grepl("No targets selected", conditionMessage(e))) data.frame(target_id = character(0)) else stop(e))
      data.frame(feature = rownames(X), q = ifelse(rownames(X) %in% rc$target_id, 0, 1))
    } else stop("unknown tool ", tool)
  } else {
    dose <- factor(meta$dose, levels = c("Low", "High")); geno <- factor(meta$geno, levels = c("WT", "KO"))
    if (tool == "limma3") {
      suppressMessages(library(limma))
      des <- model.matrix(~ tf * dose * geno)
      co <- grep("doseHigh:genoKO", colnames(des), fixed = TRUE)
      f2 <- eBayes(lmFit(X, des))
      data.frame(feature = rownames(X), q = p.adjust(topTable(f2, coef = co, number = Inf, sort.by = "none")$P.Value, "BH"))
    } else if (tool == "masigpro3") {
      suppressMessages(library(maSigPro))
      cell <- paste(geno, dose, tms)
      ed <- data.frame(Time = tms, Replicate = as.integer(factor(cell, levels = unique(cell))),
                       WT.Low = as.integer(geno == "WT" & dose == "Low"), dose = as.integer(dose == "High"),
                       geno = as.integer(geno == "KO"), genoXdose = as.integer(geno == "KO" & dose == "High"),
                       row.names = colnames(X))
      d <- quiet(make.design.matrix(ed, degree = min(4, K - 1), time.col = 1, repl.col = 2, group.cols = 3:6))
      pv <- quiet(p.vector(X, d, Q = 0.05, MT.adjust = "BH", min.obs = 6))
      q <- rep(1, nrow(X)); names(q) <- rownames(X)
      if (pv$i > 0) {
        tfit <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))
        sg <- quiet(get.siggenes(tfit, rsq = 0.7, vars = "groups"))
        k <- grep("genoXdose", names(sg$sig.genes))
        if (length(k)) { hit <- rownames(sg$sig.genes[[k[1]]]$sig.profiles); q[hit] <- 0 }
      }
      data.frame(feature = rownames(X), q = as.numeric(q))
    } else if (tool == "edger3") {
      suppressMessages(library(edgeR))
      des <- model.matrix(~ tf * dose * geno)
      y <- estimateDisp(normLibSizes(DGEList(cnt)), des)
      r <- glmQLFTest(glmQLFit(y, des), coef = grep("doseHigh:genoKO", colnames(des), fixed = TRUE))
      data.frame(feature = rownames(X), q = p.adjust(r$table$PValue, "BH"))
    } else if (tool == "deseq23") {
      suppressMessages(library(DESeq2))
      cd <- data.frame(tf = tf, dose = dose, geno = geno, row.names = colnames(X))
      dds <- quiet(DESeqDataSetFromMatrix(cnt, cd, ~ tf * dose * geno))
      r <- results(quiet(DESeq(dds, test = "LRT", reduced = ~ tf * dose + tf * geno)))
      q <- r$padj; q[is.na(q)] <- 1
      data.frame(feature = rownames(X), q = q)
    } else stop("unknown tool ", tool)
  }
}, silent = TRUE)

if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out))
} else {
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}
unlink(wd, recursive = TRUE)

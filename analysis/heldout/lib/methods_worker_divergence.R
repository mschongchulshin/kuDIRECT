#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
cid <- a[1]; draw <- as.integer(a[2]); half <- a[3]; tool <- a[4]
D <- file.path(Sys.getenv("HELDOUT_ROOT"), cid)
out <- file.path(D, sprintf("%s_d%d_%s.tsv", tool, draw, half))
if (file.exists(out)) quit(save = "no")
set.seed(draw)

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
tms <- meta$time; K <- length(common)
to_counts <- function(m) { x <- round(2^(m - lo) * S); storage.mode(x) <- "integer"; x }
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
grp <- factor(ifelse(cas, "case", "control"), levels = c("control", "case"))
tf <- factor(tms, levels = common)

res <- try({
  if (tool %in% c("limmadays", "edgerdays", "deseq2days")) {
    # per-day contrasts as a user builds them on a cell-means design: case minus control at each day (gap_k) and
    # case at each day minus case at the first day (onset_k); BH within each contrast
    cellf <- factor(paste0(ifelse(cas, "K", "C"), "_", match(tms, common)))
    kk <- seq_len(K)
    CONS <- c(sprintf("K_%d - C_%d", kk, kk), sprintf("K_%d - K_1", kk[-1]))
    NM <- c(sprintf("gap_%d", kk), sprintf("onset_%d", kk[-1]))
    df <- data.frame(feature = rownames(X))
    if (tool == "limmadays") {
      suppressMessages(library(limma))
      des <- model.matrix(~ 0 + cellf); colnames(des) <- levels(cellf)
      cm <- makeContrasts(contrasts = CONS, levels = des); colnames(cm) <- NM
      f2 <- eBayes(contrasts.fit(lmFit(X, des), cm))
      for (j in NM) df[[paste0(j, "_q")]] <- p.adjust(f2$p.value[, j], "BH")
    } else if (tool == "edgerdays") {
      suppressMessages(library(edgeR))
      cnt <- to_counts(X)
      des <- model.matrix(~ 0 + cellf); colnames(des) <- levels(cellf)
      fit <- glmQLFit(estimateDisp(normLibSizes(DGEList(cnt)), des), des)
      cm <- makeContrasts(contrasts = CONS, levels = des); colnames(cm) <- NM
      for (j in NM) df[[paste0(j, "_q")]] <- p.adjust(glmQLFTest(fit, contrast = cm[, j])$table$PValue, "BH")
    } else {
      suppressMessages(library(DESeq2))
      cnt <- to_counts(X)
      dds <- quiet(DESeq(quiet(DESeqDataSetFromMatrix(cnt, data.frame(cellf = cellf, row.names = colnames(X)), ~ 0 + cellf))))
      for (i in seq_along(NM)) {
        pr <- strsplit(CONS[i], " - ")[[1]]
        q <- results(dds, contrast = list(paste0("cellf", pr[1]), paste0("cellf", pr[2])))$padj
        q[is.na(q)] <- 1
        df[[paste0(NM[i], "_q")]] <- q
      }
    }
    df
  } else if (tool == "masigpro_pre") {
    # pre-existing difference as maSigPro reports it: the group term (casevscontrol) kept by the stepwise fit, with the
    # first sampled time as time 0 (the construction of the simulation benchmark)
    suppressMessages(library(maSigPro))
    ed <- data.frame(Time = tms - min(tms), Replicate = as.integer(factor(paste(grp, tms))), control = as.integer(ctl),
                     case = as.integer(cas), row.names = colnames(X))
    d <- quiet(make.design.matrix(ed, degree = min(3, K - 1), time.col = 1, repl.col = 2, group.cols = 3:4))
    pv <- quiet(p.vector(X, d, Q = 0.05, MT.adjust = "BH", min.obs = 3))
    p0 <- rep(NA_real_, nrow(X)); names(p0) <- rownames(X)
    if (pv$i > 0) {
      sol <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))$sol
      col <- grep("p.valor_casevscontrol", colnames(sol), value = TRUE)[1]
      if (!is.na(col)) p0[rownames(sol)] <- as.numeric(sol[, col])
    }
    data.frame(feature = rownames(X), pre_p = as.numeric(p0))
  } else if (tool == "splinetimer_pre") {
    # the group coefficient of splineTimeR's own model (natural splines are zero at the first time point)
    suppressMessages({library(limma); library(splines)})
    B <- ns(tms, df = min(3, K - 1))
    f <- eBayes(lmFit(X, model.matrix(~ grp * B)))
    data.frame(feature = rownames(X), pre_q = p.adjust(f$p.value[, "grpcase"], "BH"))
  } else if (tool == "limmaF") {
    # moderated F over the group differences at every time point
    suppressMessages(library(limma))
    cell <- factor(paste0(ifelse(cas, "K", "C"), "_", match(tms, common)))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    cm <- makeContrasts(contrasts = sprintf("K_%d - C_%d", seq_len(K), seq_len(K)), levels = des)
    f2 <- eBayes(contrasts.fit(lmFit(X, des), cm))
    data.frame(feature = rownames(X), q = p.adjust(f2$F.p.value, "BH"))
  } else if (tool == "masigprofull") {
    # as masigpro, plus the global-model adjusted P of every feature for ranking (rank = hits first, then by p_global)
    suppressMessages(library(maSigPro))
    ed <- data.frame(Time = tms, Replicate = as.integer(factor(paste(grp, tms))),
                     control = as.integer(ctl), case = as.integer(cas), row.names = colnames(X))
    d <- quiet(make.design.matrix(ed, degree = min(3, K - 1), time.col = 1, repl.col = 2, group.cols = 3:4))
    pv <- quiet(p.vector(X, d, Q = 0.05, MT.adjust = "BH", min.obs = 3))
    hit <- character(0)
    if (pv$i > 0) {
      tfit <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))
      sg <- quiet(get.siggenes(tfit, rsq = 0.7, vars = "groups"))
      k <- grep("vscontrol", names(sg$sig.genes), ignore.case = TRUE)
      if (length(k)) hit <- rownames(sg$sig.genes[[k[1]]]$sig.profiles)
    }
    pg <- as.numeric(pv$p.adjusted); names(pg) <- rownames(X)
    data.frame(feature = rownames(X), hit = rownames(X) %in% hit, p_global = pg[rownames(X)])
  } else if (tool == "masigpro") {
    # maSigPro default two-step regression; a feature diverges when its model is significant (Q = 0.05) and a term
    # involving the case group is retained by the backward step (alfa = 0.05) at the default R-squared 0.7
    suppressMessages(library(maSigPro))
    ed <- data.frame(Time = tms, Replicate = as.integer(factor(paste(grp, tms))),
                     control = as.integer(ctl), case = as.integer(cas), row.names = colnames(X))
    dg <- min(3, K - 1)
    d <- quiet(make.design.matrix(ed, degree = dg, time.col = 1, repl.col = 2, group.cols = 3:4))
    pv <- quiet(p.vector(X, d, Q = 0.05, MT.adjust = "BH", min.obs = 3))
    q <- rep(1, nrow(X)); names(q) <- rownames(X)
    if (pv$i > 0) {
      tfit <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))
      sg <- quiet(get.siggenes(tfit, rsq = 0.7, vars = "groups"))
      hit <- rownames(sg$sig.genes[[grep("vscontrol", names(sg$sig.genes), ignore.case = TRUE)[1]]]$sig.profiles)
      q[] <- 1; q[hit] <- pv$p.adjusted[match(hit, rownames(pv$SELEC))]
      q[hit][!is.finite(q[hit])] <- 0
    }
    data.frame(feature = rownames(X), q = as.numeric(q))
  } else if (tool == "splinetimer") {
    # splineTimeR natural cubic splines, moderated F on the group-by-spline terms
    suppressMessages({library(splineTimeR); library(Biobase)})
    pd <- data.frame(SampleName = colnames(X), Time = tms, Treatment = as.character(grp), row.names = colnames(X))
    es <- ExpressionSet(assayData = X, phenoData = AnnotatedDataFrame(pd))
    r <- quiet(splineDiffExprs(eSetObject = es, df = min(3, K - 1), cutoff.adj.pVal = 1, reference = "control",
                               intercept = TRUE))
    data.frame(feature = rownames(X), q = as.numeric(r$adj.P.Val[match(rownames(X), rownames(r))]))
  } else if (tool == "edger") {
    # quasi-likelihood F test of group and group-by-time terms against the time-only model
    suppressMessages(library(edgeR))
    y <- normLibSizes(DGEList(to_counts(X)))
    des <- model.matrix(~ tf + grp + tf:grp)
    y <- estimateDisp(y, des); fit <- glmQLFit(y, des)
    co <- grep("grp", colnames(des))
    r <- glmQLFTest(fit, coef = co)
    data.frame(feature = rownames(X), q = p.adjust(r$table$PValue, "BH"))
  } else if (tool == "deseq2") {
    # likelihood ratio test of ~ time + group + time:group against ~ time
    suppressMessages(library(DESeq2))
    cd <- data.frame(tf = tf, grp = grp, row.names = colnames(X))
    dds <- quiet(DESeqDataSetFromMatrix(to_counts(X), cd, ~ tf + grp + tf:grp))
    dds <- quiet(DESeq(dds, test = "LRT", reduced = ~ tf))
    r <- results(dds)
    q <- r$padj; q[is.na(q)] <- 1
    data.frame(feature = rownames(X), q = q)
  } else stop("unknown tool ", tool)
}, silent = TRUE)

if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out))
} else {
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}

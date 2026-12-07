#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; tool <- a[2]
counts <- if (length(a) >= 3) a[3] else "shift"
if (!counts %in% c("raw", "shift")) stop("count conversion must be raw or shift, not ", counts)
out <- file.path(dir, paste0(tool, ".tsv"))
if (file.exists(out)) quit(save = "no")
X <- as.matrix(read.delim(file.path(dir, "X.tsv"), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
X <- X[, meta$sample]
Y <- X
if (counts == "shift") {
  Y <- if (min(X) < 2) X - min(X) + 2 else X
  if (max(Y) > 30) Y <- Y - (max(Y) - 30)
}
cnt <- round(2^Y); storage.mode(cnt) <- "integer"
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
tms <- meta$time; common <- sort(unique(tms)); K <- length(common); tf <- factor(tms, levels = common)
cas <- meta$arm == "case"; ctl <- !cas
grp <- factor(ifelse(cas, "case", "control"), levels = c("control", "case"))
cell <- factor(paste0(ifelse(cas, "K", "C"), "_", match(tms, common)))
k <- seq_len(K)
CONS <- c(sprintf("K_%d - C_%d", k, k), sprintf("K_%d - K_1", k[-1]))
NM <- c(sprintf("gap_%d", k), sprintf("onset_%d", k[-1]))
wd <- file.path(tempdir(), paste(basename(dir), tool, sep = "_")); dir.create(wd, showWarnings = FALSE); setwd(wd)
set.seed(1)
# timing of the analysis alone (CASCADE_TIME=1): packages are loaded first and the data are already read, so the
# elapsed time covers the analysis call only; written to <tool>.ctime
PKG <- list(limma = "limma", edger = "edgeR", deseq2 = "DESeq2", masigpro = "maSigPro",
            splinetimer = c("limma", "splines", "splineTimeR", "Biobase"), impulse = "ImpulseDE2",
            cpam = c("cpam", "dplyr"), trendy = "Trendy", detime = "DEtime")
TIMING <- Sys.getenv("CASCADE_TIME") == "1"
if (TIMING) for (p in PKG[[tool]]) suppressMessages(library(p, character.only = TRUE))
t0 <- proc.time()[["elapsed"]]

res <- try({
  if (tool == "limma") {
    suppressMessages(library(limma))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    fit <- lmFit(X, des)
    cm <- makeContrasts(contrasts = CONS, levels = des); colnames(cm) <- NM
    f2 <- eBayes(contrasts.fit(fit, cm))
    df <- data.frame(feature = rownames(X), div_q = p.adjust(eBayes(contrasts.fit(fit, cm[, 1:K]))$F.p.value, "BH"))
    for (j in NM) df[[paste0(j, "_q")]] <- p.adjust(f2$p.value[, j], "BH")
    df
  } else if (tool == "edger") {
    suppressMessages(library(edgeR))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    y <- estimateDisp(normLibSizes(DGEList(cnt)), des); fit <- glmQLFit(y, des)
    cm <- makeContrasts(contrasts = CONS, levels = des); colnames(cm) <- NM
    df <- data.frame(feature = rownames(X), div_q = p.adjust(glmQLFTest(fit, contrast = cm[, 1:K])$table$PValue, "BH"))
    for (j in NM) df[[paste0(j, "_q")]] <- p.adjust(glmQLFTest(fit, contrast = cm[, j])$table$PValue, "BH")
    df
  } else if (tool == "deseq2") {
    suppressMessages(library(DESeq2))
    cd <- data.frame(cell = cell, tf = tf, grp = grp, row.names = colnames(X))
    dds <- quiet(DESeqDataSetFromMatrix(cnt, cd, ~ tf + grp + tf:grp))
    r0 <- results(quiet(DESeq(dds, test = "LRT", reduced = ~ tf)))
    dq <- r0$padj; dq[is.na(dq)] <- 1
    dds2 <- quiet(DESeq(quiet(DESeqDataSetFromMatrix(cnt, cd, ~ 0 + cell))))
    df <- data.frame(feature = rownames(X), div_q = dq)
    for (i in seq_along(NM)) {
      parts <- strsplit(CONS[i], " - ")[[1]]
      r <- results(dds2, contrast = list(paste0("cell", parts[1]), paste0("cell", parts[2])))
      q <- r$padj; q[is.na(q)] <- 1
      df[[paste0(NM[i], "_q")]] <- q
    }
    df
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
      kk <- grep("vscontrol", names(sg$sig.genes), ignore.case = TRUE)
      if (length(kk)) { hit <- rownames(sg$sig.genes[[kk[1]]]$sig.profiles); q[hit] <- 0 }
    }
    data.frame(feature = rownames(X), div_q = as.numeric(q))
  } else if (tool == "masigpro_pre") {
    # pre-existing difference as maSigPro reports it: the P value of the group term (casevscontrol) in the stepwise
    # model, with time shifted so that the first sampled day is time 0 (the intercept is then the first day)
    suppressMessages(library(maSigPro))
    ed <- data.frame(Time = tms - min(tms), Replicate = as.integer(factor(paste(grp, tms))), control = as.integer(ctl),
                     case = as.integer(cas), row.names = colnames(X))
    d <- quiet(make.design.matrix(ed, degree = min(3, K - 1), time.col = 1, repl.col = 2, group.cols = 3:4))
    pv <- quiet(p.vector(X, d, Q = 0.05, MT.adjust = "BH", min.obs = 3))
    p0 <- rep(NA_real_, nrow(X)); names(p0) <- rownames(X)
    if (pv$i > 0) {
      tfit <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))
      pc <- grep("^p.valor_casevscontrol$", colnames(tfit$sig.profiles), value = TRUE)
      if (!length(pc)) pc <- grep("casevscontrol", colnames(tfit$sol), value = TRUE)[1]
      sol <- tfit$sol
      col <- grep("p.valor_casevscontrol", colnames(sol), value = TRUE)[1]
      p0[rownames(sol)] <- as.numeric(sol[, col])
    }
    data.frame(feature = rownames(X), pre_p = as.numeric(p0))
  } else if (tool == "splinetimer_pre") {
    # pre-existing difference from splineTimeR's own model (limma on natural cubic splines with a group term): the
    # group coefficient, which is the difference at the first time point because the spline basis is zero there
    suppressMessages({library(limma); library(splines)})
    B <- ns(tms, df = min(3, K - 1))
    des <- model.matrix(~ grp * B)
    f <- eBayes(lmFit(X, des))
    data.frame(feature = rownames(X), pre_q = p.adjust(f$p.value[, "grpcase"], "BH"))
  } else if (tool == "splinetimer") {
    suppressMessages({library(splineTimeR); library(Biobase)})
    pd <- data.frame(SampleName = colnames(X), Time = tms, Treatment = as.character(grp), row.names = colnames(X))
    es <- ExpressionSet(assayData = X, phenoData = AnnotatedDataFrame(pd))
    r <- quiet(splineDiffExprs(eSetObject = es, df = min(3, K - 1), cutoff.adj.pVal = 1, reference = "control",
                               intercept = TRUE))
    data.frame(feature = rownames(X), div_q = as.numeric(r$adj.P.Val[match(rownames(X), rownames(r))]))
  } else if (tool == "impulse") {
    suppressMessages(library(ImpulseDE2))
    colnames(cnt) <- make.unique(colnames(cnt))
    ann <- data.frame(Sample = colnames(cnt), Condition = ifelse(cas, "case", "control"), Time = tms, row.names = colnames(cnt))
    o <- quiet(runImpulseDE2(matCountData = cnt, dfAnnotation = ann, boolCaseCtrl = TRUE, vecConfounders = NULL,
                             scaNProc = 1, boolIdentifyTransients = TRUE, boolVerbose = FALSE))
    r <- o$dfImpulseDE2Results
    fits <- get_lsModelFits(o)
    curve <- function(cond, g) {
      m <- fits[[cond]][[g]]
      if (is.null(m) || is.null(m$lsImpulseFit)) return(rep(NA_real_, K))
      log2(ImpulseDE2:::evalImpulse_comp(m$lsImpulseFit$vecImpulseParam, common))
    }
    F_case <- t(sapply(rownames(X), function(g) curve("case", g)))
    F_ctl <- t(sapply(rownames(X), function(g) curve("control", g)))
    df <- data.frame(feature = rownames(X), div_q = as.numeric(r$padj[match(rownames(X), r$Gene)]),
                     isTransient = as.logical(r$isTransient[match(rownames(X), r$Gene)]))
    for (j in k) { df[[paste0("fit_case_", j)]] <- F_case[, j]; df[[paste0("fit_ctl_", j)]] <- F_ctl[, j] }
    # onset time as ImpulseDE2 returns it: t1 of the case impulse fit (vecImpulseParam = beta, h0, h1, h2, t1, t2)
    df$t1_case <- sapply(rownames(X), function(g) {
      m <- fits[["case"]][[g]]
      if (is.null(m) || is.null(m$lsImpulseFit)) NA_real_ else as.numeric(m$lsImpulseFit$vecImpulseParam[5])
    })
    df
  } else if (tool == "cpam") {
    suppressMessages({library(cpam); library(dplyr)})
    ed <- data.frame(sample = colnames(cnt), time = tms, condition = ifelse(cas, "treatment", "control"))
    none <- function(e) if (grepl("No targets selected", conditionMessage(e))) data.frame(target_id = character(0), cp = numeric(0), shape = character(0)) else stop(e)
    rc <- tryCatch({
      o <- quiet({o <- prepare_cpam(exp_design = ed, count_matrix = cnt, model_type = "case-control", condition_var = "condition",
                                    case_value = "treatment", bootstrap = FALSE, gene_level = TRUE, normalize = TRUE, num_cores = 1)
                  o <- compute_p_values(o); o <- estimate_changepoint(o); select_shape(o)})
      as.data.frame(quiet(cpam::results(o, p_threshold = 0.05, add_lfc = FALSE, add_counts = FALSE)))
    }, error = none)
    ro <- tryCatch({
      o2 <- quiet({o2 <- prepare_cpam(exp_design = ed[cas, c("sample", "time")], count_matrix = cnt[, cas, drop = FALSE],
                                      model_type = "case-only", bootstrap = FALSE, gene_level = TRUE, normalize = TRUE, num_cores = 1)
                   o2 <- compute_p_values(o2); o2 <- estimate_changepoint(o2); select_shape(o2)})
      as.data.frame(quiet(cpam::results(o2, p_threshold = 0.05, add_lfc = FALSE, add_counts = FALSE)))
    }, error = none)
    df <- data.frame(feature = rownames(X), cc_sig = rownames(X) %in% rc$target_id, cc_cp = NA_real_, cc_shape = NA_character_,
                     co_sig = rownames(X) %in% ro$target_id, co_cp = NA_real_, co_shape = NA_character_)
    m <- match(df$feature, rc$target_id); df$cc_cp <- as.numeric(rc$cp[m]); if ("shape" %in% names(rc)) df$cc_shape <- as.character(rc$shape[m])
    m <- match(df$feature, ro$target_id); df$co_cp <- as.numeric(ro$cp[m]); if ("shape" %in% names(ro)) df$co_shape <- as.character(ro$shape[m])
    df
  } else if (tool == "trendy") {
    suppressMessages(library(Trendy))
    cm <- sapply(common, function(t) rowMeans(X[, ctl & tms == t, drop = FALSE]))
    Dif <- X[, cas, drop = FALSE] - cm[, match(tms[cas], common), drop = FALSE]
    run <- function(M, tv) {
      colnames(M) <- paste0("s", seq_len(ncol(M)))
      o <- quiet(trendy(Data = M + 100, tVectIn = tv, maxK = 2, minNumInSeg = 2, meanCut = 0, pvalCut = 0.1, NCores = 1))
      rr <- Trendy::results(o)
      t(sapply(rownames(M), function(g) {
        z <- rr[[g]]
        if (is.null(z)) return(c(NA, NA, NA, NA))
        oo <- order(tv); tr <- as.numeric(z$Trend)[oo]; tt <- tv[oo]
        nz <- which(tr != 0 & !is.na(tr))
        dep <- if (length(nz)) tt[nz[1]] else NA
        s1 <- if (length(nz)) tr[nz[1]] else 0; s2 <- if (length(nz)) tr[nz[length(nz)]] else 0
        c(as.numeric(z$AdjustedR2), dep, s1, s2)
      }))
    }
    A <- run(X[, cas, drop = FALSE], tms[cas]); B <- run(Dif, tms[cas])
    data.frame(feature = rownames(X), intervention_r2 = A[, 1], intervention_dep = A[, 2], intervention_first = A[, 3], intervention_last = A[, 4],
               dif_r2 = B[, 1], dif_dep = B[, 2], dif_first = B[, 3], dif_last = B[, 4])
  } else if (tool == "detime") {
    suppressMessages(library(DEtime))
    ut <- sort(unique(tms)); step <- min(diff(ut)); shift <- min(tms) - step; tt <- tms - shift
    df <- data.frame(feature = rownames(X), llr = NA_real_, MAP = NA_real_, ptl5 = NA_real_, ptl95 = NA_real_)
    grid <- seq(min(tt), max(tt), length.out = 41)
    for (i in seq_len(nrow(X))) {
      rk <- try(quiet(DEtime_rank(ControlTimes = tt[ctl], ControlData = X[i, ctl, drop = FALSE], PerturbedTimes = tt[cas],
                                  PerturbedData = X[i, cas, drop = FALSE], gene_ID = rownames(X)[i], savefile = FALSE)), silent = TRUE)
      if (inherits(rk, "try-error") || is.null(rk)) next
      df$llr[i] <- as.numeric(rk[1, 2])
      if (!is.finite(df$llr[i]) || df$llr[i] <= 1) next
      r <- try(quiet(DEtime_infer(ControlTimes = tt[ctl], ControlData = X[i, ctl, drop = FALSE], PerturbedTimes = tt[cas],
                                  PerturbedData = X[i, cas, drop = FALSE], TestTimes = grid, gene_ID = rownames(X)[i])), silent = TRUE)
      if (inherits(r, "try-error") || is.null(r)) next
      df$MAP[i] <- as.numeric(r$result$MAP[1]) + shift
      df$ptl5[i] <- as.numeric(r$result$ptl5[1]) + shift; df$ptl95[i] <- as.numeric(r$result$ptl95[1]) + shift
    }
    df
  } else stop("unknown tool ", tool)
}, silent = TRUE)

if (TIMING) writeLines(sprintf("%.3f", proc.time()[["elapsed"]] - t0), sub("\\.tsv$", ".ctime", out))
if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out))
} else {
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}
unlink(wd, recursive = TRUE)

#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
cid <- a[1]; draw <- as.integer(a[2]); half <- a[3]; tool <- a[4]
D <- file.path(Sys.getenv("HELDOUT_ROOT"), cid)
out <- file.path(D, sprintf("%s_d%d_%s.tsv", tool, draw, half))
if (file.exists(out)) quit(save = "no")
wd <- file.path(tempdir(), paste(cid, draw, half, tool, sep = "_")); dir.create(wd, showWarnings = FALSE); setwd(wd)
set.seed(draw)

X <- as.matrix(read.delim(gzfile(file.path(D, "X.tsv.gz")), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(D, "meta.tsv"), stringsAsFactors = FALSE)
sp <- read.delim(file.path(D, "splits.tsv"), stringsAsFactors = FALSE)
# pseudo-counts for the count-model tools, one scale per contrast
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
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }

res <- try({
  if (tool == "detime") {
    suppressMessages(library(DEtime))
    # translate time so DEtime's lengthscale lower bound (min time) is one sampling step; per-feature try
    ut <- sort(unique(tms)); step <- min(diff(ut)); shift <- min(tms) - step
    tt <- tms - shift
    df <- data.frame(feature = rownames(X), llr = NA_real_, MAP = NA_real_, ptl5 = NA_real_, ptl95 = NA_real_, err = FALSE)
    grid <- seq(min(tt), max(tt), length.out = 41)
    for (i in seq_len(nrow(X))) {
      rk <- try(quiet(DEtime_rank(ControlTimes = tt[ctl], ControlData = X[i, ctl, drop = FALSE], PerturbedTimes = tt[cas],
                                  PerturbedData = X[i, cas, drop = FALSE], gene_ID = rownames(X)[i], savefile = FALSE)), silent = TRUE)
      if (inherits(rk, "try-error") || is.null(rk)) { df$err[i] <- TRUE; next }
      df$llr[i] <- as.numeric(rk[1, 2])
      if (!is.finite(df$llr[i]) || df$llr[i] <= 1) next
      r <- try(quiet(DEtime_infer(ControlTimes = tt[ctl], ControlData = X[i, ctl, drop = FALSE], PerturbedTimes = tt[cas],
                                  PerturbedData = X[i, cas, drop = FALSE], TestTimes = grid, gene_ID = rownames(X)[i])), silent = TRUE)
      if (inherits(r, "try-error") || is.null(r)) { df$err[i] <- TRUE; next }
      df$MAP[i] <- as.numeric(r$result$MAP[1]) + shift
      df$ptl5[i] <- as.numeric(r$result$ptl5[1]) + shift; df$ptl95[i] <- as.numeric(r$result$ptl95[1]) + shift
    }
    df
  } else if (tool == "cpam") {
    suppressMessages({library(cpam); library(dplyr)})
    cnt <- to_counts(X)
    ed <- data.frame(sample = colnames(cnt), time = tms, condition = ifelse(cas, "treatment", "control"))
    # cpam's "No targets selected" means nothing is significant in that model -> zero significant, keep the other model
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
                   o2 <- compute_p_values(o2); estimate_changepoint(o2)})
      as.data.frame(quiet(cpam::results(o2, p_threshold = 0.05, add_lfc = FALSE, add_counts = FALSE)))
    }, error = none)
    df <- data.frame(feature = rownames(X), cc_sig = rownames(X) %in% rc$target_id, cc_cp = NA_real_, cc_shape = NA_character_,
                     co_sig = rownames(X) %in% ro$target_id, co_cp = NA_real_)
    m <- match(df$feature, rc$target_id); df$cc_cp <- as.numeric(rc$cp[m])
    if ("shape" %in% names(rc)) df$cc_shape <- as.character(rc$shape[m])
    m <- match(df$feature, ro$target_id); df$co_cp <- as.numeric(ro$cp[m])
    df
  } else if (tool %in% c("impulse", "impulse2")) {
    suppressMessages(library(ImpulseDE2))
    cnt <- to_counts(X); colnames(cnt) <- make.unique(colnames(cnt))
    ann <- data.frame(Sample = colnames(cnt), Condition = ifelse(cas, "case", "control"), Time = tms, row.names = colnames(cnt))
    o <- quiet(runImpulseDE2(matCountData = cnt, dfAnnotation = ann, boolCaseCtrl = TRUE, vecConfounders = NULL, scaNProc = 1,
                             boolIdentifyTransients = TRUE, boolVerbose = FALSE))
    r <- o$dfImpulseDE2Results
    df <- data.frame(feature = rownames(X), padj = as.numeric(r$padj[match(rownames(X), r$Gene)]),
                     isTransient = as.logical(r$isTransient[match(rownames(X), r$Gene)]),
                     isMonotonous = as.logical(r$isMonotonous[match(rownames(X), r$Gene)]))
    if (tool == "impulse2") {
      # onset time as ImpulseDE2 returns it: t1 of the case impulse fit (vecImpulseParam = beta, h0, h1, h2, t1, t2),
      # read as the worker of the simulation benchmark does
      fits <- get_lsModelFits(o)
      df$t1_case <- sapply(rownames(X), function(g) {
        m <- fits[["case"]][[g]]
        if (is.null(m) || is.null(m$lsImpulseFit)) NA_real_ else as.numeric(m$lsImpulseFit$vecImpulseParam[5])
      })
    }
    df
  } else if (tool %in% c("trendy", "trendy2")) {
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
        o <- order(tv); tr <- as.numeric(z$Trend)[o]; tt <- tv[o]
        nz <- which(tr != 0 & !is.na(tr))
        dep <- if (length(nz)) tt[nz[1]] else NA
        s1 <- if (length(nz)) tr[nz[1]] else 0; s2 <- if (length(nz)) tr[nz[length(nz)]] else 0
        c(as.numeric(z$AdjustedR2), dep, s1, s2)
      }))
    }
    A <- run(X[, cas, drop = FALSE], tms[cas]); B <- run(Dif, tms[cas])
    if (tool == "trendy2")       # the column set of the simulation benchmark
      data.frame(feature = rownames(X), intervention_r2 = A[, 1], intervention_dep = A[, 2], intervention_first = A[, 3], intervention_last = A[, 4],
                 dif_r2 = B[, 1], dif_dep = B[, 2], dif_first = B[, 3], dif_last = B[, 4])
    else
      data.frame(feature = rownames(X), intervention_r2 = A[, 1], intervention_dep = A[, 2], dif_r2 = B[, 1], dif_dep = B[, 2], dif_first = B[, 3], dif_last = B[, 4])
  } else if (tool == "limma") {
    suppressMessages(library(limma))
    cell <- factor(paste0(ifelse(cas, "K", "C"), "_", match(tms, common)))
    des <- model.matrix(~ 0 + cell); colnames(des) <- levels(cell)
    fit <- lmFit(X, des)
    k <- seq_along(common)
    cons <- c(sprintf("K_%d - C_%d", k, k), sprintf("K_%d - K_1", k[-1]))
    nm <- c(sprintf("gap_%d", k), sprintf("onset_%d", k[-1]))
    cm <- makeContrasts(contrasts = cons, levels = des); colnames(cm) <- nm
    f2 <- eBayes(contrasts.fit(fit, cm))
    se <- f2$stdev.unscaled * sqrt(f2$s2.post)
    q <- apply(f2$p.value, 2, p.adjust, method = "BH")
    df <- data.frame(feature = rownames(X), s2_post = f2$s2.post, df_total = f2$df.total)
    for (j in nm) { df[[paste0(j, "_coef")]] <- f2$coefficients[, j]; df[[paste0(j, "_se")]] <- se[, j]; df[[paste0(j, "_q")]] <- q[, j] }
    attr(df, "times") <- common
    df
  } else stop("unknown tool ", tool)
}, silent = TRUE)

if (inherits(res, "try-error")) {
  writeLines(gsub("[\r\n]+", " ", as.character(res)), sub("\\.tsv$", ".fail", out))
} else {
  if (tool == "limma") writeLines(paste(attr(res, "times"), collapse = ","), sub("\\.tsv$", ".times", out))
  tmp <- paste0(out, ".part"); write.table(res, tmp, sep = "\t", quote = FALSE, row.names = FALSE); file.rename(tmp, out)
}
unlink(wd, recursive = TRUE)

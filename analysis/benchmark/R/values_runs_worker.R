#!/usr/bin/env Rscript
a <- commandArgs(trailingOnly = TRUE)
quiet <- function(expr) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(expr)), type = "output")); r }
none <- function(e) if (grepl("No targets selected", conditionMessage(e))) data.frame(target_id = character(0), cp = numeric(0), shape = character(0)) else stop(e)

if (a[1] != "dir") stop("usage: Rscript values_runs_worker.R dir <dir> <tool>")
{
  dir <- a[2]; tool <- a[3]
  out <- file.path(dir, paste0(tool, ".tsv"))
  if (file.exists(out)) quit(save = "no")
  X <- as.matrix(read.delim(file.path(dir, "X.tsv"), row.names = 1, check.names = FALSE))
  meta <- read.delim(file.path(dir, "meta.tsv"), stringsAsFactors = FALSE)
  X <- X[, meta$sample]
  wd <- file.path(tempdir(), paste(basename(dirname(dir)), basename(dir), tool, sep = "_")); dir.create(wd, showWarnings = FALSE); setwd(wd)
  set.seed(1)
  cnt_of <- function(M) { Y <- if (min(M) < 2) M - min(M) + 2 else M; if (max(Y) > 30) Y <- Y - (max(Y) - 30)
                          x <- round(2^Y); storage.mode(x) <- "integer"; x }

  # one two-group analysis (control, case) of the samples `s`, as sim_cascade_worker.R runs it
  run_masigpro <- function(Xs, tms, cas) {
    suppressMessages(library(maSigPro))
    ctl <- !cas; K <- length(unique(tms)); grp <- factor(ifelse(cas, "case", "control"), levels = c("control", "case"))
    ed <- data.frame(Time = tms, Replicate = as.integer(factor(paste(grp, tms))), control = as.integer(ctl),
                     case = as.integer(cas), row.names = colnames(Xs))
    d <- quiet(make.design.matrix(ed, degree = min(3, K - 1), time.col = 1, repl.col = 2, group.cols = 3:4))
    pv <- quiet(p.vector(Xs, d, Q = 0.05, MT.adjust = "BH", min.obs = 3))
    q <- rep(1, nrow(Xs)); names(q) <- rownames(Xs)
    if (pv$i > 0) {
      tfit <- quiet(T.fit(pv, step.method = "backward", alfa = 0.05))
      sg <- quiet(get.siggenes(tfit, rsq = 0.7, vars = "groups"))
      kk <- grep("vscontrol", names(sg$sig.genes), ignore.case = TRUE)
      if (length(kk)) { hit <- rownames(sg$sig.genes[[kk[1]]]$sig.profiles); q[hit] <- 0 }
    }
    as.numeric(q)
  }
  run_cpam_cc <- function(cnt, tms, cas) {
    suppressMessages({library(cpam); library(dplyr)})
    ed <- data.frame(sample = colnames(cnt), time = tms, condition = ifelse(cas, "treatment", "control"))
    rc <- tryCatch({
      o <- quiet({o <- prepare_cpam(exp_design = ed, count_matrix = cnt, model_type = "case-control", condition_var = "condition",
                                    case_value = "treatment", bootstrap = FALSE, gene_level = TRUE, normalize = TRUE, num_cores = 1)
                  o <- compute_p_values(o); o <- estimate_changepoint(o); select_shape(o)})   # as sim_cascade_worker.R
      as.data.frame(quiet(cpam::results(o, p_threshold = 0.05, add_lfc = TRUE, add_counts = FALSE)))
    }, error = none)
    sig <- rownames(cnt) %in% rc$target_id
    m <- match(rownames(cnt), rc$target_id)
    # the log-fold changes per sampled time that results(add_lfc = TRUE) returns (columns
    # lfc.<time>_ctrl and lfc.<time>_case; cpam subtracts one shared reference, so case minus ctrl is the fitted difference)
    lc <- grep("^lfc\\.", names(rc), value = TRUE)      # lfc.<time>_ctrl and lfc.<time>_case
    L <- if (length(lc)) sapply(lc, function(c) as.numeric(rc[[c]][m])) else matrix(NA_real_, nrow(cnt), 0)
    if (length(lc)) colnames(L) <- sub("^lfc\\.", "", lc)
    list(sig = sig, cp = as.numeric(rc$cp[m]), lfc = L)
  }
  run_detime <- function(Xs, tms, cas) {
    suppressMessages(library(DEtime))
    ctl <- !cas
    ut <- sort(unique(tms)); step <- min(diff(ut)); shift <- min(tms) - step; tt <- tms - shift
    llr <- rep(NA_real_, nrow(Xs)); MAP <- rep(NA_real_, nrow(Xs))
    grid <- seq(min(tt), max(tt), length.out = 41)
    for (i in seq_len(nrow(Xs))) {
      rk <- try(quiet(DEtime_rank(ControlTimes = tt[ctl], ControlData = Xs[i, ctl, drop = FALSE], PerturbedTimes = tt[cas],
                                  PerturbedData = Xs[i, cas, drop = FALSE], gene_ID = rownames(Xs)[i], savefile = FALSE)), silent = TRUE)
      if (inherits(rk, "try-error") || is.null(rk)) next
      llr[i] <- as.numeric(rk[1, 2])
      if (!is.finite(llr[i]) || llr[i] <= 1) next
      r <- try(quiet(DEtime_infer(ControlTimes = tt[ctl], ControlData = Xs[i, ctl, drop = FALSE], PerturbedTimes = tt[cas],
                                  PerturbedData = Xs[i, cas, drop = FALSE], TestTimes = grid, gene_ID = rownames(Xs)[i])), silent = TRUE)
      if (inherits(r, "try-error") || is.null(r)) next
      MAP[i] <- as.numeric(r$result$MAP[1]) + shift
    }
    list(llr = llr, MAP = MAP)
  }

  res <- try({
    if (tool == "impulse_full") {
      suppressMessages(library(ImpulseDE2))
      cnt <- cnt_of(X); colnames(cnt) <- make.unique(colnames(cnt))
      tms <- meta$time; cas <- meta$arm == "case"
      ann <- data.frame(Sample = colnames(cnt), Condition = ifelse(cas, "case", "control"), Time = tms, row.names = colnames(cnt))
      o <- quiet(runImpulseDE2(matCountData = cnt, dfAnnotation = ann, boolCaseCtrl = TRUE, vecConfounders = NULL,
                               scaNProc = 1, boolIdentifyTransients = TRUE, boolVerbose = FALSE))
      r <- o$dfImpulseDE2Results
      fits <- get_lsModelFits(o)
      m <- match(rownames(X), r$Gene)
      df <- data.frame(feature = rownames(X), padj = as.numeric(r$padj[m]), isTransient = as.logical(r$isTransient[m]),
                       isMonotonous = as.logical(r$isMonotonous[m]),
                       impulseTOsigmoid_padj = as.numeric(r$impulseTOsigmoid_padj[m]),
                       sigmoidTOconst_padj = as.numeric(r$sigmoidTOconst_padj[m]))
      df$t1_case <- sapply(rownames(X), function(g) {
        mm <- fits[["case"]][[g]]
        if (is.null(mm) || is.null(mm$lsImpulseFit)) NA_real_ else as.numeric(mm$lsImpulseFit$vecImpulseParam[5])
      })
      df
    } else if (tool %in% c("masigpro_lvl", "cpam_lvl", "detime_lvl")) {
      df <- data.frame(feature = rownames(X))
      for (g in c("WT", "KO")) {
        s <- meta$geno == g
        Xs <- X[, s, drop = FALSE]; tms <- meta$time[s]; cas <- meta$dose[s] == "High"
        p <- tolower(g)
        if (tool == "masigpro_lvl") {
          df[[paste0(p, "_q")]] <- run_masigpro(Xs, tms, cas)
        } else if (tool == "cpam_lvl") {
          cnt <- cnt_of(Xs)
          r <- run_cpam_cc(cnt, tms, cas)
          df[[paste0(p, "_sig")]] <- r$sig; df[[paste0(p, "_cp")]] <- r$cp
          if (ncol(r$lfc)) for (cn in colnames(r$lfc)) df[[paste0(p, "_lfc_", cn)]] <- r$lfc[, cn]
        } else {
          r <- run_detime(Xs, tms, cas)
          df[[paste0(p, "_llr")]] <- r$llr; df[[paste0(p, "_MAP")]] <- r$MAP
        }
      }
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

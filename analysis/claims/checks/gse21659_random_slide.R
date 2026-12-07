## Return tests of the self-incompatible strain of GSE21659 with the slide as a random effect (R with limma).
##
## The arrays of the strain at 1 to 4 h lie on other slides than its 0 h arrays, so the own change at 3 and 4 h cannot
## be separated from a slide effect by any model. This script asks a narrower question: does the call of the
## persistence test of the response (back to baseline or sustained) change when arrays on one slide are allowed to
## correlate? The own fit of the strain is repeated with limma's duplicateCorrelation (block = slide), once with the
## consensus correlation of all arrays of the strain and once with that of its 1 to 4 h arrays, and the persistence
## test of Methods M4 (inverse-variance mean of the last two time points, margin of eq. 9, noncentral t where the
## standard deviation part of the margin binds) is applied to the four genes of the return tests. The variant
## "default" has independent arrays and reproduces the package (columns response_sustained_p and
## response_back_to_baseline_p of the run table).
##
## Inputs: the GEO series matrix of GSE21659, GPL10116.soft.txt and inputs/designs/GSE21659__SI_vs_WT.tsv.
## Output: <out>/gse21659_random_slide.tsv
## Usage: Rscript gse21659_random_slide.R <series_matrix.txt.gz> <GPL10116.soft.txt> <design.tsv> <out dir>
suppressMessages(library(limma))
args <- commandArgs(trailingOnly = TRUE)
GEO <- args[1]; GPL <- args[2]; DESIGN <- args[3]; OUT <- args[4]
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
options(width = 220, digits = 10)
cat("R", R.version.string, "limma", as.character(packageVersion("limma")), "\n")
GENES <- c(T061 = "Pa_1_16130", T063 = "Pa_1_18880", T065 = "Pa_2_6830", T067 = "Pa_3_1720")

## ------------------------------------------------------------------ design: strain, time and slide of each array
D <- read.delim(DESIGN, check.names = FALSE, quote = "", colClasses = "character")
D <- D[D$used == "yes", ]
lay <- data.frame(gsm = D$gsm, strain = ifelse(D$group == "intervention", "SI", "WT"), time = as.numeric(D$time),
                  slide = sub("^slide ([0-9]+).*$", "\\1", D$batch_or_block), stringsAsFactors = FALSE)
stopifnot(nrow(lay) == 48, all(grepl("^[0-9]+$", lay$slide)))

## ------------------------------------------------------------------ values: non-control spots averaged per oligonucleotide
L <- readLines(gzfile(GEO), encoding = "UTF-8", warn = FALSE)
b <- which(L == "!series_matrix_table_begin"); e <- which(L == "!series_matrix_table_end")
tab <- read.delim(text = L[(b + 1):(e - 1)], check.names = FALSE, na.strings = c("", "null", "NA"), quote = '"')
rownames(tab) <- as.character(tab[[1]]); X <- as.matrix(tab[, lay$gsm]); storage.mode(X) <- "double"
G <- readLines(GPL, encoding = "UTF-8", warn = FALSE)
gb <- which(G == "!platform_table_begin"); ge <- which(G == "!platform_table_end")
P <- read.delim(text = G[(gb + 1):(ge - 1)], check.names = FALSE, quote = "", colClasses = "character")
nc <- P[P$CONTROL_TYPE == "0" & P$ID %in% rownames(X), ]
Xn <- X[nc$ID, ]; grp <- factor(nc$NAME)
S <- rowsum(ifelse(is.na(Xn), 0, Xn), grp, reorder = TRUE); C <- rowsum((!is.na(Xn)) * 1, grp, reorder = TRUE)
Y <- S / C; Y[C == 0] <- NA
gene_of <- tapply(nc$GENE_NAME, nc$NAME, function(v) paste(unique(v), collapse = ";"))
stopifnot(quantile(Y, 0.99, na.rm = TRUE) <= 50)                 # no log transform (Supplementary Method 4)
Y <- Y[rowMeans(is.na(Y)) <= 0.30, ]
cat("oligonucleotides after the missing-value rule:", nrow(Y), "\n")
feat <- sapply(GENES, function(g) { k <- names(gene_of)[gene_of == g]; stopifnot(length(k) == 1); k })

## ------------------------------------------------------------------ own fit of the strain
times <- sort(unique(lay$time)); K <- length(times)
sel <- lay$strain == "SI"; y <- Y[, lay$gsm[sel]]; tf <- factor(lay$time[sel], levels = times)
Dm <- model.matrix(~ 0 + tf); colnames(Dm) <- paste0("t", times)
CM <- matrix(0, K, K - 1, dimnames = list(colnames(Dm), paste0("o", times[-1])))
for (j in 2:K) { CM[1, j - 1] <- -1; CM[j, j - 1] <- 1 }
own_fit <- function(block = NULL, cor = NULL) {
  f <- if (is.null(block)) lmFit(y, Dm) else lmFit(y, Dm, block = block, correlation = cor)
  eBayes(contrasts.fit(f, CM), legacy = TRUE)                    # prior by the method of moments on log s^2 (Methods M1)
}
eb <- own_fit()
Pm <- eb$p.value; Pm[!is.finite(Pm)] <- 1
simes <- apply(Pm, 1, function(p) { s <- sort(p); min(1, min(s * length(s) / seq_along(s))) })
qs <- p.adjust(simes, "BH"); aII <- 0.05 * sum(qs < 0.05) / length(qs)
cat(sprintf("own-baseline screen: %d of %d pass; level of the second stage %.6f\n", sum(qs < 0.05), length(qs), aII))

## ------------------------------------------------------------------ persistence test of the response (Methods M4)
persist <- function(o, se, df, s2, Vtail, share = 0.25, k = 2, f = 0.5) {
  Kp <- length(o); tail <- (Kp - 1):Kp; early <- seq_len(Kp - 2); sd_part <- k * sqrt(s2)
  w <- 1 / se[tail]^2; W <- sum(w); bm <- sum(w * o[tail]) / W
  sem <- sqrt(as.numeric(t(w) %*% Vtail %*% w)) / W
  c_of <- function(a) qt(1 - share * a / (2 * length(early)), df)
  p_sustained <- function(a) {
    hi <- max(abs(o[early]) + c_of(a) * se[early]); tr <- min(sd_part, f * hi)
    if (sd_part <= tr) { t <- bm / sem; psi <- tr / sem; pt(abs(t), df, ncp = psi, lower.tail = FALSE) + pt(-abs(t), df, ncp = psi) }
    else pt((abs(bm) - tr) / sem, df, lower.tail = FALSE) + pt((abs(bm) + tr) / sem, df, lower.tail = FALSE)
  }
  p_back_to_baseline <- function(a) {
    lo <- f * max(0, max(abs(o[early]) - c_of(a) * se[early]))
    p_peak <- max(pt((bm + lo) / sem, df, lower.tail = FALSE), pt((lo - bm) / sem, df, lower.tail = FALSE))
    t <- bm / sem; psi <- sd_part / sem
    max(max(pt(t, df, ncp = psi), pt(t, df, ncp = -psi, lower.tail = FALSE)), p_peak)
  }
  smallest <- function(test) {                                    # smallest level a with test(a) <= (1 - share) a
    if (!(test(1) <= 1 - share)) return(1)
    lo <- log(1e-300); hi <- 0
    for (i in 1:200) { mid <- (lo + hi) / 2; if (test(exp(mid)) <= (1 - share) * exp(mid)) hi <- mid else lo <- mid }
    exp(hi)
  }
  c(sustained = smallest(p_sustained), back = smallest(p_back_to_baseline), mean = bm, se = sem)
}
call_of <- function(pb, ps, a) if (pb < a) "response back to baseline" else if (ps < a) "response sustained" else "undetermined"

rows <- list()
add <- function(ebx, variant, rho) for (tid in names(feat)) {
  fid <- feat[[tid]]; stopifnot(!any(is.na(y[fid, ])), qs[fid] < 0.05)
  jj <- match(fid, rownames(ebx$coefficients)); s2 <- as.numeric(ebx$s2.post[jj]); df <- as.numeric(ebx$df.total[jj])
  o <- as.numeric(ebx$coefficients[fid, ]); se <- as.numeric(ebx$stdev.unscaled[fid, ] * sqrt(s2))
  r <- persist(o, se, df, s2, Vtail = s2 * ebx$cov.coefficients[(K - 2):(K - 1), (K - 2):(K - 1)])
  rows[[length(rows) + 1]] <<- data.frame(test = tid, gene = GENES[[tid]], feature = fid, variant = variant,
    within_slide_correlation = rho, own_change_3h = o[K - 2], own_change_4h = o[K - 1], tail_mean = r[["mean"]],
    tail_se = r[["se"]], df = df, response_back_to_baseline_p = r[["back"]], response_sustained_p = r[["sustained"]],
    level = aII,
    call = call_of(r[["back"]], r[["sustained"]], aII), stringsAsFactors = FALSE)
}
add(eb, "independent arrays (default)", NA)
blk <- lay$slide[sel]
rho_all <- duplicateCorrelation(y, Dm, block = blk)$consensus.correlation
late <- lay$time[sel] >= 1
rho_late <- duplicateCorrelation(y[, late], model.matrix(~ 0 + factor(lay$time[sel][late])), block = blk[late])$consensus.correlation
cat(sprintf("within-slide consensus correlation: all arrays of the strain %.4f; its 1 to 4 h arrays %.4f\n", rho_all, rho_late))
add(own_fit(blk, rho_all), "slide as random effect, correlation of all arrays of the strain", rho_all)
add(own_fit(blk, rho_late), "slide as random effect, correlation of the 1 to 4 h arrays", rho_late)
R1 <- do.call(rbind, rows)
write.table(R1, file.path(OUT, "gse21659_random_slide.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
print(R1[, c("test", "gene", "variant", "within_slide_correlation", "tail_mean", "tail_se", "response_back_to_baseline_p", "response_sustained_p", "call")], row.names = FALSE)

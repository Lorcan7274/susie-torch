#!/usr/bin/env Rscript
# validation/susie_rss.R with each step timed and its peak resident memory read from /proc; writes OUT_PREFIX.timing.json
timing <- list()
stage_start <- function() {
  try(writeLines("5", "/proc/self/clear_refs"), silent = TRUE)
  proc.time()[["elapsed"]]
}
stage_end <- function(name, t0) {
  status <- readLines("/proc/self/status")
  hwm <- as.numeric(gsub("[^0-9]", "", status[grep("^VmHWM", status)])) / 2^20
  timing[[name]] <<- c(seconds = proc.time()[["elapsed"]] - t0, peak_host_gib = hwm)
}
# status 1 is kept for SuSiE's own errors, which leave one locus out; these stop the run
tryCatch(suppressPackageStartupMessages(library(susieR)), error = function(e) {
  message(conditionMessage(e))
  quit(status = 3)
})

a <- commandArgs(trailingOnly = TRUE)
if (length(a) != 9) {
  message("usage: susie_rss.R Z_FILE LD_F32 N MAX_CAUSAL COVERAGE OUT_PREFIX PRIOR_FILE|none ESTIMATE_RESIDUAL_VARIANCE CHECK_LD")
  quit(status = 2)
}
t0 <- stage_start()
z <- scan(a[1], quiet = TRUE)
m <- length(z)
n <- as.numeric(a[3])
prior <- if (a[7] == "none") NULL else scan(a[7], quiet = TRUE)
X <- readBin(a[2], "numeric", n = m * m, size = 4)
dim(X) <- c(m, m)
stage_end("load", t0)
z <- z * sqrt((n - 1) / (z^2 + n - 2))

# the estimate estimate_s_rss gives, written in the projections of z so that no second matrix is built
s <- "NA"
if (as.logical(a[9])) {
  t0 <- stage_start()
  e <- eigen(X, symmetric = TRUE)
  lambda <- ifelse(e$values < 1e-8, 0, e$values)
  u2 <- drop(crossprod(e$vectors, z))^2
  rm(e)
  invisible(gc())
  nll <- function(s) 0.5 * sum(log((1 - s) * lambda + s)) + 0.5 * sum(u2 / ((1 - s) * lambda + s))
  s <- format(optim(0.5, nll, method = "Brent", lower = 0, upper = 1)$par)
  stage_end("ld_check", t0)
}
writeLines(s, paste0(a[6], ".susie.lambda.txt"))

# the fit susie_rss gives, without its copies of the matrix: base R's symmetry test alone makes several
t0 <- stage_start()
X <- X * (n - 1)
class(X) <- "symmetric"
invisible(gc())
isSymmetric.symmetric <- function(object, ...) TRUE
# 0.0001 is PolyFun's starting prior variance; susieR's own 0.2 can end in different sets at small n
fit <- susie_suff_stat(XtX = X, Xty = sqrt(n - 1) * z, yty = n - 1, n = n, L = as.integer(a[4]),
                       scaled_prior_variance = 1e-4, prior_weights = prior,
                       estimate_residual_variance = as.logical(a[8]),
                       standardize = FALSE, check_prior = TRUE, coverage = NULL)
X <- unclass(X) / (n - 1)
# purity on all pairs: susieR's default judges a set above 100 variants on a random 100 of them
t_sets <- proc.time()[["elapsed"]]
sets <- susie_get_cs(fit, Xcorr = X, coverage = as.numeric(a[5]), check_symmetric = FALSE, n_purity = m)
sets_seconds <- proc.time()[["elapsed"]] - t_sets
cs <- rep(NA_integer_, m)
# a variant in two sets keeps the first, which is the purer one, as PolyFun does
for (i in rev(seq_along(sets$cs))) cs[sets$cs[[i]]] <- i

write.table(data.frame(pip = susie_get_pip(fit), cs = cs, converged = isTRUE(fit$converged)), paste0(a[6], ".susie.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
stage_end("fit", t0)
fit_extra <- sprintf(', "niter": %d, "sets_seconds": %.6f', as.integer(fit$niter), sets_seconds)
json <- sprintf('"%s": {"seconds": %.6f, "peak_host_gib": %.6f%s}', names(timing),
                sapply(timing, `[[`, "seconds"), sapply(timing, `[[`, "peak_host_gib"),
                ifelse(names(timing) == "fit", fit_extra, ""))
writeLines(paste0("{", paste(json, collapse = ", "), "}"), paste0(a[6], ".timing.json"))

skip_if_not_installed("susieR")
skip_if_not(reticulate::py_module_available("susie_torch"), "susie_torch is not importable")

region <- function(p = 200, n = 50000, seed = 1) {
  set.seed(seed)
  R <- 0.9^abs(outer(seq_len(p), seq_len(p), "-"))
  b <- replace(numeric(p), c(50, 150), c(0.03, -0.025))
  z <- drop(sqrt(n) * R %*% b + t(chol(R)) %*% stats::rnorm(p))
  names(z) <- paste0("rs", seq_len(p))
  list(z = z, R = R, n = n)
}

reference <- function(z, R, n) {
  z <- z * sqrt((n - 1) / (z^2 + n - 2))
  fit <- susieR::susie_suff_stat(XtX = (n - 1) * R, Xty = sqrt(n - 1) * unname(z), yty = n - 1, n = n, L = 10,
                                 scaled_prior_variance = 1e-4, estimate_residual_variance = FALSE,
                                 standardize = FALSE, check_prior = TRUE, coverage = NULL)
  fit$sets <- susieR::susie_get_cs(fit, Xcorr = R, coverage = 0.95, n_purity = nrow(R))
  e <- eigen(R, symmetric = TRUE)
  lambda <- ifelse(e$values < 1e-8, 0, e$values)
  u2 <- drop(crossprod(e$vectors, z))^2
  nll <- function(s) 0.5 * sum(log((1 - s) * lambda + s)) + 0.5 * sum(u2 / ((1 - s) * lambda + s))
  fit$s <- stats::optim(0.5, nll, method = "Brent", lower = 0, upper = 1)$par
  fit
}

test_that("one region matches susie_rss.R's susieR fit", {
  d <- region()
  fit <- susie_torch(d$z, d$R, d$n, device = "cpu")
  ref <- reference(d$z, d$R, d$n)
  expect_lt(max(abs(fit$pip - susieR::susie_get_pip(ref))), 1e-6)
  expect_equal(fit$sets$cs, ref$sets$cs)
  expect_equal(fit$sets$purity, ref$sets$purity, tolerance = 1e-6)
  expect_equal(fit$lbf, ref$lbf, tolerance = 1e-6)
  expect_equal(fit$converged, ref$converged)
  expect_lt(abs(fit$ld_mismatch - ref$s), 1e-6)
  expect_named(fit$pip, names(d$z))
})

test_that("susieR summarises and plots the result", {
  d <- region()
  fit <- susie_torch(d$z, d$R, d$n, device = "cpu")
  s <- summary(fit)
  expect_equal(nrow(s$cs), length(fit$sets$cs))
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_no_error(susieR::susie_plot(fit, y = "PIP"))
})

test_that("a matrix of Z-scores gives one fit per column, and an error where susieR stops", {
  d <- region()
  Z <- cbind(d$z, rev(d$z), d$z / 4)
  fits <- susie_torch(Z, d$R, c(d$n, d$n, 1), device = "cpu")
  expect_length(fits, 3)
  expect_lt(max(abs(fits[[1]]$pip - susie_torch(d$z, d$R, d$n, device = "cpu")$pip)), 1e-6)
  expect_s3_class(fits[[3]], "error")
  expect_error(susie_torch(d$z, d$R, 1, device = "cpu"), "n must be greater than 1")
})

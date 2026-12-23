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
  fit <- susieR::susie_rss(unname(z), R, n = n, n_purity = nrow(R))
  fit$s <- susieR::estimate_s_rss(unname(z), R, n = n)
  fit
}

test_that("one region matches susieR's susie_rss and estimate_s_rss", {
  d <- region()
  fit <- susie_torch(d$z, d$R, d$n, device = "cpu")
  ref <- reference(d$z, d$R, d$n)
  expect_lt(max(abs(fit$pip - ref$pip)), 1e-6)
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

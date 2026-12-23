susie_torch <- function(z, R, n, L = 10, coverage = 0.95, prior_weights = NULL,
                        estimate_residual_variance = FALSE, check_ld = TRUE, scaled_prior_variance = 0.2,
                        min_abs_corr = 0.5, max_iter = 100, tol = 1e-3, mask = NULL, susier = "0.12.35",
                        device = NULL, dtype = c("float64", "float32")) {
  dtype <- match.arg(dtype)
  one <- !is.matrix(z)
  Z <- if (one) matrix(z, ncol = 1, dimnames = list(names(z), NULL)) else z
  storage.mode(Z) <- "double"
  R <- as.matrix(R)
  storage.mode(R) <- "double"
  if (nrow(R) != ncol(R) || nrow(R) != nrow(Z)) {
    stop("R must be square, with one row for each Z-score")
  }
  if (!is.null(mask)) {
    mask <- as.matrix(mask)
    storage.mode(mask) <- "logical"
  }
  susie <- module()
  torch <- reticulate::import("torch", convert = FALSE)
  out <- susie$fit_batch(Z, R, n, L = as.integer(L), scaled_prior_variance = scaled_prior_variance,
                          prior_weights = prior_weights, estimate_residual_variance = estimate_residual_variance,
                          coverage = coverage, min_abs_corr = min_abs_corr, max_iter = as.integer(max_iter),
                          tol = tol, check_ld = check_ld, mask = mask, susier = susier, device = device,
                          dtype = torch[[dtype]])
  variants <- if (!is.null(rownames(Z))) rownames(Z) else colnames(R)
  coverage <- rep_len(coverage, ncol(Z))
  fits <- lapply(seq_len(ncol(Z)), function(g) column_fit(out, g, R, variants, coverage[g], max_iter))
  if (!one) {
    return(fits)
  }
  if (inherits(fits[[1]], "error")) {
    stop(fits[[1]])
  }
  fits[[1]]
}

column_fit <- function(out, g, R, variants, coverage, max_iter) {
  error <- out$error[[g]]
  if (!is.null(error)) {
    return(simpleError(error))
  }
  effects <- which(!is.na(out$V[, g]))
  alpha <- matrix(out$alpha[effects, , g], length(effects))
  sets <- lapply(out$sets[[g]], function(v) as.integer(v) + 1L)
  index <- as.integer(unlist(out$effects[[g]])) + 1L
  names(sets) <- paste0("L", index)
  pip <- out$pip[, g]
  names(pip) <- variants
  fit <- list(alpha = alpha, mu = matrix(out$mu[effects, , g], length(effects)),
              mu2 = matrix(out$mu2[effects, , g], length(effects)), V = out$V[effects, g],
              lbf = out$lbf[effects, g], sigma2 = out$sigma2[g], elbo = unlist(out$elbo[[g]]),
              niter = as.integer(out$niter[g]), converged = out$converged[g], pip = pip, null_index = 0,
              sets = list(cs = NULL, coverage = NULL, requested_coverage = coverage),
              cs_label = out$cs[, g], ld_mismatch = if (is.nan(out$s[g])) NA_real_ else out$s[g])
  if (length(sets)) {
    purity <- t(vapply(sets, function(v) purity_of(R[v, v, drop = FALSE]), numeric(3)))
    fit$sets <- list(cs = sets,
                     purity = data.frame(min.abs.corr = purity[, 1], mean.abs.corr = purity[, 2],
                                         median.abs.corr = purity[, 3], row.names = names(sets)),
                     cs_index = index,
                     coverage = vapply(seq_along(sets), function(i) sum(alpha[index[i], sets[[i]]]), 0),
                     requested_coverage = coverage)
  }
  if (!fit$converged) {
    warning(sprintf("IBSS algorithm did not converge in %d iterations!", as.integer(max_iter)), call. = FALSE)
  }
  class(fit) <- c("susietorch", "susie")
  fit
}

purity_of <- function(r) {
  if (nrow(r) == 1) {
    return(c(1, 1, 1))
  }
  r <- abs(r[upper.tri(r)])
  c(min(r), mean(r), stats::median(r))
}

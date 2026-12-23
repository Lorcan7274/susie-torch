#!/usr/bin/env Rscript
# susieR's own susie_rss and estimate_s_rss at their defaults, on the files and arguments validation/susie_rss.R takes.
# Purity is checked over every pair of a set's variants, as susie-torch does: the default's random 100 variants make
# a larger set's fate depend on the seed.
suppressPackageStartupMessages(library(susieR))
a <- commandArgs(trailingOnly = TRUE)
z <- scan(a[1], quiet = TRUE)
m <- length(z)
n <- as.numeric(a[3])
prior <- if (a[7] == "none") NULL else scan(a[7], quiet = TRUE)
R <- matrix(readBin(a[2], "numeric", n = m * m, size = 4), m, m)
s <- "NA"
if (as.logical(a[9])) s <- format(estimate_s_rss(z, R, n = n))
writeLines(s, paste0(a[6], ".susie.lambda.txt"))
fit <- susie_rss(z = z, R = R, n = n, L = as.integer(a[4]), prior_weights = prior,
                 estimate_residual_variance = as.logical(a[8]), coverage = as.numeric(a[5]), n_purity = m)
cs <- rep(NA_integer_, m)
for (i in rev(seq_along(fit$sets$cs))) cs[fit$sets$cs[[i]]] <- i
write.table(data.frame(pip = fit$pip, cs = cs, converged = isTRUE(fit$converged)), paste0(a[6], ".susie.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

\name{susie_torch}
\alias{susie_torch}
\title{Fine-map GWAS regions with susie-torch}
\description{
Fits SuSiE to Z-scores and an LD matrix with the Python package susie-torch, on a GPU or the CPU. With the
defaults the result is what \code{susieR::susie_rss(z, R, n)} gives in susieR 0.12.35, except that a credible set's
purity is checked over every pair of its variants, where susieR samples 100 variants of a larger set. Each fit also
estimates the LD mismatch as \code{susieR::estimate_s_rss} does, unless \code{check_ld = FALSE}.
}
\usage{
susie_torch(z, R, n, L = 10, coverage = 0.95, prior_weights = NULL,
            estimate_residual_variance = FALSE, check_ld = TRUE, scaled_prior_variance = 0.2,
            min_abs_corr = 0.5, max_iter = 100, tol = 1e-3, mask = NULL, susier = "0.12.35",
            device = NULL, dtype = c("float64", "float32"))
}
\arguments{
\item{z}{Z-scores: a vector for one region, or a matrix with one column per region, all on \code{R}.}
\item{R}{The LD correlation matrix, one row and column per variant.}
\item{n}{The GWAS sample size, or one per column of \code{z}.}
\item{L}{The largest number of effects, or one per column.}
\item{coverage}{The coverage of each credible set, or one per column.}
\item{prior_weights}{\code{NULL} for equal weights, a vector, or a matrix with one column per region.}
\item{estimate_residual_variance}{Whether to estimate the residual variance, or one value per column.}
\item{check_ld}{Whether to estimate the LD mismatch \code{s} as susieR's \code{estimate_s_rss} does, or one value
per column.}
\item{scaled_prior_variance}{The starting prior variance of each effect, 0.2 as in susieR; PolyFun uses 1e-4.}
\item{min_abs_corr}{The smallest absolute correlation between two variants of a credible set.}
\item{max_iter, tol}{When IBSS stops.}
\item{mask}{\code{NULL}, or a logical matrix like \code{z} that is \code{FALSE} where a region lacks a variant. That
region is then fitted as if the variant were not in \code{R}, and its PIP is \code{NaN}.}
\item{susier}{\code{"0.12.35"}, or \code{"0.14.2"} to weigh prior weights as susieR 0.14.2 does.}
\item{device}{\code{"cuda"}, \code{"cuda:1"} or \code{"cpu"}; \code{NULL} uses a GPU when there is one.}
\item{dtype}{\code{"float64"}, or \code{"float32"}, which halves the memory of the LD matrix and is less exact.}
}
\value{
For a vector \code{z}, an object of class \code{c("susietorch", "susie")} with susieR's fields (\code{pip},
\code{alpha}, \code{mu}, \code{mu2}, \code{V}, \code{lbf}, \code{sigma2}, \code{elbo}, \code{niter},
\code{converged}, \code{null_index} and \code{sets}), so that susieR's \code{summary} and \code{susie_plot} work on
it; \code{ld_mismatch}, the LD mismatch estimate \code{s}; and \code{cs_label}, the number of each variant's
credible set, \code{NaN} outside every set. It stops with susieR's message where susieR stops. For a matrix
\code{z}, a list with one such object per column, or a \code{simpleError} for a column on which susieR would stop.
}
\examples{
\dontrun{
R <- 0.9^abs(outer(1:200, 1:200, "-"))
z <- drop(R \%*\% replace(numeric(200), 50, 7) + t(chol(R)) \%*\% rnorm(200))
fit <- susie_torch(z, R, n = 50000)
fit$sets$cs
susieR::susie_plot(fit, y = "PIP")
}
}

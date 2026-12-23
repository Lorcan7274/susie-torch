python <- NULL
quiet <- "import warnings\nwarnings.filterwarnings('ignore', message='The given NumPy array is not writable')"

# Installed from GitHub, the Python package comes from the same commit; otherwise the same version comes from PyPI.
requirement <- function(pkgname) {
  sha <- utils::packageDescription(pkgname, fields = "RemoteSha")
  if (is.na(sha)) {
    return(paste0("susie-torch==", utils::packageVersion(pkgname)))
  }
  paste0("susie-torch @ git+https://github.com/lorcan7274/susie-torch@", sha)
}

.onLoad <- function(libname, pkgname) {
  if (!nzchar(Sys.getenv("RETICULATE_PYTHON"))) {
    reticulate::py_require(requirement(pkgname))
  }
  python <<- reticulate::import("susie_torch", delay_load = list(on_load = function() reticulate::py_run_string(quiet)))
}

module <- function() {
  tryCatch({
    python$fit_batch
    python
  }, error = function(e) {
    stop("susietorch could not load the Python package susie_torch from ", reticulate::py_config()$python,
         ". Install it there with reticulate::py_install(\"susie-torch\"), or set RETICULATE_PYTHON to a Python ",
         "that has it before loading susietorch.\n", conditionMessage(e), call. = FALSE)
  })
}

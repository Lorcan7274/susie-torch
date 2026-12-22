python <- NULL
quiet <- "import warnings\nwarnings.filterwarnings('ignore', message='The given NumPy array is not writable')"

.onLoad <- function(libname, pkgname) {
  if (!nzchar(Sys.getenv("RETICULATE_PYTHON"))) {
    sha <- utils::packageDescription(pkgname, fields = "RemoteSha")
    reticulate::py_require(paste0("susie-torch @ git+https://github.com/lorcan7274/susie-torch@",
                                  if (is.na(sha)) "main" else sha))
  }
  python <<- reticulate::import("susie_torch", delay_load = list(on_load = function() reticulate::py_run_string(quiet)))
}

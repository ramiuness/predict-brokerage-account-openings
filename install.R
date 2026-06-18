# R dependencies for the pipeline.  Run:  Rscript install.R
pkgs <- c("tscount", "tseries", "readxl", "gridExtra")
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  install.packages(missing, repos = "https://cloud.r-project.org")
} else {
  message("all R dependencies already installed")
}

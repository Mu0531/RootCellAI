# Export 10x CSC arrays without creating a dense expression matrix.
invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))
if (nzchar(Sys.getenv("ROOTCELL_R_LIB"))) {
    .libPaths(c(Sys.getenv("ROOTCELL_R_LIB"), .libPaths()))
}
suppressPackageStartupMessages(library(rhdf5))
args <- commandArgs(trailingOnly=TRUE)
file <- args[1]
out <- args[2]
lib <- args[3]
attrs <- h5readAttributes(file, "/")
stopifnot(identical(as.character(attrs$library_ids), lib),
          identical(as.numeric(attrs$original_gem_groups), 1),
          identical(attrs$filetype, "matrix"))
nodes <- h5ls(file)
base <- nodes$group[nodes$name=="barcodes"]
stopifnot(length(base)==1L)
read <- function(name) as.vector(h5read(file, paste0(base, "/", name)))
for (name in c("genes","barcodes")) {
    v <- read(name)
    stopifnot(!anyNA(v), all(nzchar(v)), !anyDuplicated(v))
    writeLines(v, file.path(out, name))
}
for (name in c("shape","indptr","indices","data")) {
    stopifnot(nodes$dclass[nodes$name==name]=="INTEGER")
    v <- read(name)
    stopifnot(!anyNA(v), all(is.finite(v)), all(v>=0), max(v) <= .Machine$integer.max)
    writeBin(as.integer(v), file.path(out, name), size=4L, endian="little")
}
writeLines(c(sub("^/","",base), attrs$chemistry_description, R.version.string,
             as.character(packageVersion("rhdf5"))), file.path(out,"info"))
h5closeAll()

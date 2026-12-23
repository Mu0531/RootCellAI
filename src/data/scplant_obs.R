# Separate scPlantDB metadata from the historical label-joining workflow.
# Build the BDR sparse cache on first use. Compare existing data against raw/X.
invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))
if (nzchar(Sys.getenv("ROOTCELL_R_LIB"))) .libPaths(c(Sys.getenv("ROOTCELL_R_LIB"), .libPaths()))
suppressPackageStartupMessages(library(rhdf5))
base <- "data/interim/focus"
dest <- "data/interim/scplantdb"
dir.create(dest, showWarnings=FALSE, recursive=TRUE)
extract <- function(id) {
    f <- file.path(base, paste0(id, ".h5ad"))
    rd <- function(path) as.vector(h5read(f, path))
    attrs <- h5readAttributes(f, "raw/X")
    stopifnot(attrs[["encoding-type"]] == "csr_matrix")
    fields <- c("_index", "Dataset", "Orig.ident", "Celltype", "Genotype", "Condition",
                "Tissue", "Organ", "ACE", "Libraries", "nCount_RNA", "nFeature_RNA")
    m <- as.data.frame(setNames(lapply(paste0("obs/", fields), rd), fields), check.names=FALSE)
    names(m)[1] <- "Cell"
    genes <- rd("raw/var/_index")
    ptr <- as.double(rd("raw/X/indptr"))
    stopifnot(!anyNA(m), !anyDuplicated(m$Cell), !anyDuplicated(genes), all(m$Dataset == id),
              nrow(m) == attrs$shape[1], length(genes) == attrs$shape[2],
              length(ptr) == nrow(m)+1, ptr[1]==0, all(diff(ptr)==m$nFeature_RNA), all(diff(ptr)>0))
    cached <- id=="SRP235541"
    if (cached) {
        path <- file.path(base, "BDR_counts.bin")
        fresh <- !file.exists(path)
        if (!fresh) stopifnot(file.size(path)==8*tail(ptr,1))
        tmp <- tempfile(tmpdir=base, fileext=".part")
        con <- if (fresh) file(tmp,"wb") else file(path,"rb")
        on.exit(if (!is.null(con)) close(con))
    }
    for (lo in seq(1,nrow(m),by=750)) {
        hi <- min(lo+749,nrow(m))
        offsets <- ptr[lo:(hi+1)] - ptr[lo]
        n <- tail(offsets,1)
        block <- function(key) as.vector(h5read(f,paste0("raw/X/",key),start=ptr[lo]+1,count=n))
        v <- block("data")
        stopifnot(all(is.finite(v)), all(v==trunc(v)), min(v)>0,
                  all(diff(c(0,cumsum(as.double(v)))[offsets+1]) == m$nCount_RNA[lo:hi]))
        if (cached) {
            j <- block("indices")
            stopifnot(min(j)>=0, max(j)<length(genes))
            stream <- as.integer(rbind(j,v))
            if (fresh) writeBin(stream, con, size=4, endian="little")
            else stopifnot(identical(readBin(con,integer(),n=2*n,size=4,endian="little"), stream))
        }
    }
    if (cached) {
        close(con)
        con <- NULL
        if (fresh) stopifnot(file.size(tmp)==8*tail(ptr,1), !file.exists(path), file.rename(tmp,path))
    }
    write.csv(m, file.path(dest,paste0(id,".csv")),row.names=FALSE)
    writeLines(genes, file.path(dest,paste0(id,".genes.txt")))
    cat(id,nrow(m),length(genes),tail(ptr,1),sum(m$nCount_RNA),"\n")
    h5closeAll()
}
for (id in c("SRP171040","SRP173393","SRP182008","SRP235541","SRP330542")) extract(id)

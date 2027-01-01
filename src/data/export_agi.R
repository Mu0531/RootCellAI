# Cohort audit. Export sparse counts from the same object as the IDs and reference labels.
invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))
if (nzchar(Sys.getenv("ROOTCELL_R_LIB"))) .libPaths(c(Sys.getenv("ROOTCELL_R_LIB"), .libPaths()))
suppressPackageStartupMessages(library(rhdf5))
base <- "data/interim/focus"
dest <- "data/interim/v12"
dir.create(dest, showWarnings=FALSE, recursive=TRUE)
panel <- read.csv("configs/suberin_genes.csv")
stopifnot(identical(panel$agi, c("AT3G11430","AT5G58860","AT5G41040","AT5G22500","AT3G44540","AT3G44550")))
publish <- function(tmp,path) {
    if (file.exists(path)) {
        stopifnot(tools::md5sum(tmp)[[1]] == tools::md5sum(path)[[1]])
        unlink(tmp)
    } else stopifnot(file.rename(tmp,path))
}
export <- function(id) {
    f <- file.path(base,paste0(id,".h5ad"))
    rd <- function(path) as.vector(h5read(f,path))
    attrs <- h5readAttributes(f,"raw/X")
    genes <- rd("raw/var/_index")
    agi <- grepl("^AT[1-5MC]G[0-9]{5}$",genes)
    pos <- cumsum(agi)-1L
    marker <- match(genes,panel$agi,nomatch=0L)
    m <- data.frame(Cell=rd("obs/_index"),source_label=rd("obs/Celltype"),
                    raw_umi=rd("obs/nCount_RNA"),raw_genes=rd("obs/nFeature_RNA"))
    p <- as.double(rd("raw/X/indptr"))
    stopifnot(attrs[["encoding-type"]]=="csr_matrix",all(rd("obs/Dataset")==id),
        identical(genes,readLines(file.path("data/interim/scplantdb",paste0(id,".genes.txt")))),
        !anyDuplicated(m$Cell),!anyDuplicated(genes),!anyNA(m),sum(agi)==32241,
        sum(marker>0)==6,all(agi[marker>0]),length(genes)==attrs$shape[2],
        nrow(m)==attrs$shape[1],length(p)==nrow(m)+1,p[1]==0,
        all(diff(p)==m$raw_genes),all(diff(p)>0))
    prefix <- file.path(dest,id)
    tmp <- tempfile(tmpdir=dest,fileext=".part")
    con <- file(tmp,"wb")
    on.exit(if (!is.null(con)) close(con))
    m$agi_n <- m$agi_umi <- 0
    m[panel$symbol] <- 0
    for (lo in seq(1,nrow(m),by=512)) {
        hi <- min(lo+511,nrow(m))
        offset <- p[lo:(hi+1)]-p[lo]
        block <- function(k) as.vector(h5read(f,paste0("raw/X/",k),start=p[lo]+1,count=tail(offset,1)))
        j <- block("indices")+1L
        v <- block("data")
        sumrow <- function(a) diff(c(0,cumsum(as.double(a)))[offset+1])
        stopifnot(all(j>=1 & j<=length(genes)),all(is.finite(v)),min(v)>0,
                  all(v==trunc(v)),max(v)<2^31,all(sumrow(v)==m$raw_umi[lo:hi]))
        keep <- agi[j]
        m$agi_n[lo:hi] <- sumrow(keep)
        m$agi_umi[lo:hi] <- sumrow(keep*v)
        for (k in seq_len(nrow(panel))) m[lo:hi,panel$symbol[k]] <- sumrow((marker[j]==k)*v)
        writeBin(as.integer(rbind(pos[j[keep]],v[keep])),con,size=4,endian="little")
    }
    close(con)
    con <- NULL
    stopifnot(file.size(tmp)==8*sum(m$agi_n))
    publish(tmp,paste0(prefix,".bin"))
    tmp <- tempfile(tmpdir=dest,fileext=".part")
    write.csv(m,tmp,row.names=FALSE)
    publish(tmp,paste0(prefix,".csv"))
    cat(id,nrow(m),sum(m$agi_n),sum(m$agi_umi),"\n")
    h5closeAll()
}
for (id in c("SRP171040","SRP173393","SRP182008","SRP235541")) export(id)

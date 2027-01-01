# Local post-unblinding exploratory worker. No query truth or metrics.
opt <- commandArgs(TRUE)
input <- opt[1]; tool <- opt[2]; out <- opt[3]; threads <- as.integer(opt[4])
batch <- as.integer(opt[5]); globals <- as.numeric(opt[6])
options(warn=1, digits=17, future.globals.maxSize=globals*1024^3, error=function() {
  traceback(3)
  quit(status=1,save="no")
})
mark <- function(k) {cat(format(Sys.time(),"%Y-%m-%d %H:%M:%OS3"),k,"\n");flush.console()}
mark("startup")
suppressPackageStartupMessages({library(Matrix);library(rhdf5)})
read <- function(k, ...) h5read(input,k,drop=TRUE,...)
genes <- read("genes")
rid <- read("ref/cell_ordinal")
qid <- read("query/cell_ordinal")
y <- as.character(read("ref/label"))
stopifnot(length(intersect(rid,qid))==0L,length(y)==length(rid), length(genes)%in%c(30766,32241))
stopifnot(!any(h5ls(input)$group=="/query" & h5ls(input)$name=="label"))
rp <- read("ref/p"); qp <- read("query/p")
mat <- function(gr, lo,hi) {
  ptr <- if(gr=="ref") rp else qp
  ids <- if(gr=="ref") rid else qid
  p <- ptr[lo:(hi+1L)] - ptr[lo]
  n <- p[length(p)]
  vec <- function(k) {
    path <- paste0(gr,"/",k)
    if(lo==1L && hi==length(ids)) read(path) else read(path,start=ptr[lo]+1L,count=n)
  }
  v <- as.double(vec("x"))
  i <- as.integer(vec("i"))
  obj <- new("dgCMatrix", Dim=c(length(genes),length(p)-1L), x=v, i=i, p=as.integer(p),
             Dimnames=list(genes,paste0("c",ids[lo:hi])))
  obj
}
set.seed(20261222)
if(tool=="SingleR"){
  suppressPackageStartupMessages(library(SingleR))
  stopifnot(h5readAttributes(input,"/")$scale=="log")
  mark("reference read")
  ref <- mat("ref",1L,length(rid))
  invisible(gc())
  mark("trainSingleR")
  fit <- trainSingleR(ref,labels=y,test.genes=genes,de.method="wilcox",aggr.ref=TRUE,num.threads=threads)
  rm(ref);invisible(gc())
  mark("classifySingleR")
  result <- lapply(seq.int(1L,length(qid),by=batch),function(lo){
    hi <- min(length(qid),lo+batch-1L)
    obj <- mat("query",lo,hi)
    pr <- classifySingleR(obj,trained=fit,prune=FALSE,num.threads=threads)
    stopifnot(identical(rownames(pr),colnames(obj)))
    pr
  })
  pred <- if(length(result)>1L) do.call(rbind,result) else result[[1L]]
  stopifnot(identical(rownames(pred),paste0("c",qid)))
  assigned <- as.character(pred$labels)
  labels.pruned <- assigned
  labels.pruned[pruneScores(pred)] <- NA_character_
  reject <- is.na(labels.pruned)
  score <- -(pred$scores[cbind(seq_along(qid),match(assigned,colnames(pred$scores)))] - matrixStats::rowMedians(pred$scores))
  stopifnot(isTRUE(all.equal(as.numeric(score),-as.numeric(getDeltaFromMedian(pred)),tolerance=1e-14)))
  secondary <- -pred$delta.next
  if(is.null(secondary)) secondary <- rep(NA_real_,length(qid))
} else if(tool=="Seurat"){
  suppressPackageStartupMessages(library(Seurat))
  setThreads(threads)
  stopifnot(h5readAttributes(input,"/")$scale=="raw")
  mark("read reference")
  ref <- CreateSeuratObject(counts=mat("ref",1L,length(rid)))
  invisible(gc())
  mark("LogNormalize reference")
  ref <- NormalizeData(ref,normalization.method="LogNormalize",scale.factor=1e4,verbose=FALSE)
  mark("HVG")
  ref <- FindVariableFeatures(ref,nfeatures=2000,verbose=FALSE)
  hv <- VariableFeatures(ref)
  stopifnot(length(hv)==2000)
  # FindTransferAnchors trims both objects to these features. Compact before PCA.
  ref <- subset(ref,features=hv)
  VariableFeatures(ref) <- hv
  invisible(gc())
  mark("ScaleData")
  ref <- ScaleData(ref,features=hv,verbose=FALSE)
  mark("RunPCA")
  ref <- RunPCA(ref,features=hv,npcs=30,verbose=FALSE)
  stopifnot(ncol(Embeddings(ref,"pca"))==30L)
  stopifnot(identical(colnames(ref),paste0("c",rid)))
  # Normalize using the complete panel in column blocks. All query cells enter one joint anchor search.
  mark("LogNormalize query")
  parts <- lapply(seq.int(1L,length(qid),by=batch),function(lo) {
    hi <- min(length(qid),lo+batch-1L)
    raw <- mat("query",lo,hi)
    log <- NormalizeData(raw,normalization.method="LogNormalize",scale.factor=1e4,verbose=FALSE)
    list(counts=raw[hv,,drop=FALSE],data=log[hv,,drop=FALSE])
  })
  q <- CreateSeuratObject(counts=do.call(cbind,lapply(parts,"[[","counts")))
  LayerData(q,layer="data") <- do.call(cbind,lapply(parts,"[[","data"))
  rm(parts);invisible(gc())
  stopifnot(identical(colnames(q),paste0("c",qid)))
  mark("anchors")
  anchors <- FindTransferAnchors(reference=ref, query=q, reference.reduction="pca",
                features=hv,dims=1:30,reduction="pcaproject",verbose=FALSE)
  mark("transfer")
  pred <- TransferData(anchorset=anchors,refdata=y,dims=1:30,verbose=FALSE)
  stopifnot(setequal(rownames(pred),colnames(q)))
  pred <- pred[colnames(q),,drop=FALSE]
  assigned <- as.character(pred$predicted.id)
  score <- 1-pred$prediction.score.max
  reject <- pred$prediction.score.max < 0.5
  secondary <- NA_real_
} else stop("unknown tool")
stopifnot(length(score)==length(qid),all(is.finite(score)),all(assigned %in% y),!anyNA(reject))
tab <- data.frame(cell_ordinal=qid,assigned=assigned,score=score,native_reject=as.integer(reject),
                  secondary=secondary,multi=NA_real_)
write.csv(tab,out,row.names=FALSE,na="")
mark("predictions saved")

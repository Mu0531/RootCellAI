for (pkg in c("SingleR","Seurat","scrapper","SeuratObject","rhdf5","HDF5Array","BiocParallel","irlba")) {
  ns <- loadNamespace(pkg)
  for (k in intersect(ls(ns,all.names=TRUE),c("SingleR","aggregateReference","trainSingleR","classifySingleR","pruneScores","getClassicMarkers","getMarkers","FindTransferAnchors","TransferData","RunPCA.default","ProjectCellEmbeddings","ProjectCellEmbeddings.StdAssay","FindVariableFeatures.default","FindVariableFeatures.StdAssay","NormalizeData.default","NormalizeData.StdAssay","ccfind","ScaleData.default","CreateSeuratObject.default","FindVariableFeatures.V3Matrix","h5read","selectMethod",".get_genes_by_de",".aggregate_reference",".aggregateReference",".get_de_genes",".aggr_ref",".aggregate_references","ProjectCellEmbeddings.default"))) {
    cat(k,"\n")
    dump(k,file=file.path("artifacts/exploratory_v1/logs",paste0("api_",pkg,"_",k,".txt")),envir=ns)
  }
  if (pkg=="SingleR") print(ls(ns,all.names=TRUE))
}
print(sessionInfo())

invisible(lapply(c("SingleR","Seurat","scrapper","rhdf5","matrixStats","future"),loadNamespace))
p <- installed.packages(noCache=TRUE)
write.csv(data.frame(analysis="post_unblinding_exploratory",package=p[,"Package"],version=p[,"Version"],
                     built=p[,"Built"]),file="artifacts/exploratory_v1/summary/R_packages.csv",
          row.names=FALSE,fileEncoding="UTF-8")
print(sessionInfo())
print(extSoftVersion())

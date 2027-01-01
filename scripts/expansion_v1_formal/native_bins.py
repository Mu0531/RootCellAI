"""Apply the fold-local dense scratch optimization to the pinned LightGBM source."""
from pathlib import Path
import hashlib, json

native=Path(__file__).resolve().parents[2]/"artifacts/expansion_v1_formal/native"
src=native/"lightgbm-4.7.0"
receipt={}
def change(path,pairs):
    file=src/path
    import tarfile
    with tarfile.open(native/"lightgbm-4.7.0.tar.gz") as tf:
        raw=tf.extractfile(src.name+"/"+path).read()
    s=raw.decode().replace("\r\n","\n")
    head=tail=""
    if path=="src/io/dataset_loader.cpp":
        head,s=s.split("DatasetLoader::ConstructFromSampleData",1)
        head=head.replace(*pairs[0])+"DatasetLoader::ConstructFromSampleData"
        s,tail=s.split("// ---- private functions ----",1)
        tail="// ---- private functions ----"+tail
        pairs=pairs[1:]
    for a,b in pairs:
        assert s.count(a)==1, (path,a[:60],s.count(a))
        s=s.replace(a,b)
    file.write_bytes((head+s+tail).encode())
    receipt[path]=dict(before=hashlib.sha256(raw).hexdigest(),after=hashlib.sha256(file.read_bytes()).hexdigest())

change("include/LightGBM/dataset.h",[
("size_t total_sample_cnt,\n    const Config& io_config);","size_t total_sample_cnt,\n    const Config& io_config, const int* fixed_counts = nullptr);")])
change("src/io/dataset.cpp",[
("bool is_use_gpu, bool is_sparse, std::vector<int8_t>* multi_val_group) {\n  Common::FunctionTimer",
 "bool is_use_gpu, bool is_sparse, std::vector<int8_t>* multi_val_group, const int* fixed_counts) {\n  Common::FunctionTimer"),
("    auto ret = FixSampleIndices(","""    if (fixed_counts != nullptr) {
      tmp_num_per_col[fidx] = fixed_counts[fidx];
      continue;
    }
    auto ret = FixSampleIndices("""),
("                        const Config& io_config) {\n  num_total_features_",
 "                        const Config& io_config, const int* fixed_counts) {\n  num_total_features_"),
("is_sparse, &group_is_multi_val);\n  }\n\n  num_features_", "is_sparse, &group_is_multi_val, fixed_counts);\n  }\n\n  num_features_")])
change("include/LightGBM/dataset_loader.h",[
("int64_t num_dist_data);","int64_t num_dist_data, const float* dense = nullptr, const int32_t* sample_rows = nullptr);")])
change("src/io/dataset_loader.cpp",[
("using json11_internal_lightgbm::Json;", """using json11_internal_lightgbm::Json;
std::vector<int> FixSampleIndices(const BinMapper*, int, int, const int*, const double*);"""),
("int64_t num_dist_data) {\n  CheckSampleSize", "int64_t num_dist_data, const float* dense, const int32_t* sample_rows) {\n  CheckSampleSize"),
("  if (Network::num_machines() == 1) {\n    // if only one machine, find bin locally",
"""  std::vector<std::vector<int>> packed;
  std::vector<int*> idx_ptr;
  std::vector<int> count, fixed_count, all_indices;
  if (dense != nullptr) {
    CHECK_EQ(Network::num_machines(), 1);
    packed.resize(num_col);
    idx_ptr.resize(num_col);
    count.resize(num_col);
    fixed_count.resize(num_col);
    all_indices.resize(total_sample_size);
    for (size_t r=0; r<total_sample_size; ++r) all_indices[r]=static_cast<int>(r);
  }
  if (Network::num_machines() == 1) {
    // if only one machine, find bin locally"""),
("      bin_mappers[i].reset(new BinMapper());\n      if (config_.max_bin_by_feature.empty()) {",
"""      bin_mappers[i].reset(new BinMapper());
      if (dense != nullptr) {
        // Identical row sample, threshold, FindBin and post-sort FixSampleIndices.
        // Keep just the indices used by EFB and both versions of the count.
        std::vector<double> values;
        std::vector<int> original;
        values.reserve(total_sample_size);
        original.reserve(total_sample_size);
        for (size_t r=0; r<total_sample_size; ++r) {
          const double v=dense[static_cast<size_t>(sample_rows[r])*num_col+i];
          if (std::fabs(v)>kZeroThreshold || std::isnan(v)) {
            values.push_back(v);
            original.push_back(static_cast<int>(r));
          }
        }
        count[i]=static_cast<int>(values.size());
        bin_mappers[i]->FindBin(values.data(),count[i],total_sample_size,
             config_.max_bin_by_feature.empty() ? config_.max_bin : config_.max_bin_by_feature[i],
             config_.min_data_in_bin,filter_cnt,config_.feature_pre_filter,bin_type,
             config_.use_missing,config_.zero_as_missing,forced_bin_bounds[i]);
        if (!bin_mappers[i]->is_trivial()) {
          auto indices=FixSampleIndices(bin_mappers[i].get(),static_cast<int>(total_sample_size),
                      count[i],original.data(),values.data());
          const auto& kept=indices.empty()?original:indices;
          fixed_count[i]=static_cast<int>(kept.size());
          if (kept.size()==total_sample_size) {
            idx_ptr[i]=all_indices.data();
          } else {
            packed[i].assign(kept.begin(),kept.end());
            idx_ptr[i]=packed[i].data();
          }
        }
      } else if (config_.max_bin_by_feature.empty()) {"""),
("  dataset->Construct(&bin_mappers, num_total_features, forced_bin_bounds, sample_indices, sample_values, num_per_col, num_col, total_sample_size, config_);",
"""  dataset->Construct(&bin_mappers, num_total_features, forced_bin_bounds,
      dense ? idx_ptr.data() : sample_indices, sample_values, dense ? count.data() : num_per_col,
      num_col, total_sample_size, config_, dense ? fixed_count.data() : nullptr);""")])
change("src/c_api.cpp",[
("    std::vector<std::vector<double>> sample_values(ncol);\n    std::vector<std::vector<int>> sample_idx(ncol);\n\n    int offset = 0;",
"""    if (nmat==1 && is_row_major[0] && data_type==C_API_DTYPE_FLOAT32 &&
        Network::num_machines()==1 && std::getenv("ROOTCELL_DENSE_STREAM")!=nullptr) {
      DatasetLoader loader(config,nullptr,1,nullptr);
      ret.reset(loader.ConstructFromSampleData(nullptr,nullptr,ncol,nullptr,sample_cnt,
                total_nrow,total_nrow,static_cast<const float*>(data[0]),sample_indices.data()));
    } else {
    std::vector<std::vector<double>> sample_values(ncol);
    std::vector<std::vector<int>> sample_idx(ncol);

    int offset = 0;"""),
("                                             total_nrow));\n  } else {\n    ret.reset(new Dataset(total_nrow));\n    ret->CreateValid(\n      reinterpret_cast<const Dataset*>(reference));\n    if (ret->has_raw()) {\n      ret->ResizeRaw(total_nrow);\n    }\n  }\n  int32_t start_row = 0;",
"                                             total_nrow));\n    }\n  } else {\n    ret.reset(new Dataset(total_nrow));\n    ret->CreateValid(\n      reinterpret_cast<const Dataset*>(reference));\n    if (ret->has_raw()) {\n      ret->ResizeRaw(total_nrow);\n    }\n  }\n  int32_t start_row = 0;")])
(native/"edits.json").write_text(json.dumps(receipt,indent=2))

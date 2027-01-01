// Direct conversion of canonical integer CSR rows into the selected feature panel.
// No cross-row arithmetic, normalization, model, label or source metadata here.
#include <algorithm>
#include <cstdint>
extern "C" __declspec(dllexport)
void gather(const int32_t* indptr,const int32_t* indices,const int32_t* counts,
            const int32_t* ids,const int32_t* hvgs,int32_t rows,float* out) {
  for(int32_t j=0; j<rows; ++j) {
    const auto i=ids[j];
    float* row=out+2000*j;
    std::fill_n(row,2000,0.0f);
    for(int32_t a=indptr[i];a<indptr[i+1];++a) {
      int32_t col=hvgs[indices[a]];
      if(col>=0) row[col]=static_cast<float>(counts[a]);
    }
  }
}

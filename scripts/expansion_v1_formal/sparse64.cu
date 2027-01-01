// One warp per row packs the float32 non-baseline entries in ascending ordinal order.
// Exactly the same float32 observations are used in both orientations.
extern "C" __global__ void pack(const float* x,const float* base,int* ptr,
    int* index,float* val,int rows,int cols,int transpose){
  const int row = (blockIdx.x*blockDim.x+threadIdx.x)>>5;
  if(row>=rows)return;
  const int lane=threadIdx.x&31;
  int start=index?ptr[row]:0;
  for(int first=0;first<cols;first+=32) {
    int col=first+lane;
    bool used=col<cols;
    float v=0;
    if(used) {
      v=x[transpose ? col*rows+row : row*cols+col];
      used=(v!=base[transpose?row:col]);
    }
    unsigned mask=__ballot_sync(0xffffffffu, used);
    if(used && index) {
      int dest=start+__popc(mask & ((1u<<lane)-1));
      index[dest]=col; val[dest]=v;
    }
    start+=__popc(mask);
  }
  if(!index && !lane) ptr[row+1]=start;
}

// Full precision, fixed reduction tree, no atomics. A block handles one output row.
template<int K, bool TRANS, int THREADS>
__device__ void spmm(const float* value,const int* idx,const int* ptr,const float* base,
                     const double* rhs,double* dest) {
  int row=blockIdx.x,tid=threadIdx.x;
  double a[K]={};
  for(int p=ptr[row]+tid; p<ptr[row+1]; p+=THREADS){
    int col=idx[p];
    double v=static_cast<double>(value[p])-static_cast<double>(base[TRANS?row:col]);
    #pragma unroll
    for(int k=0; k<K; ++k) a[k]+=v*rhs[col*K+k];
  }
  #pragma unroll
  for(int j=16;j>0;j>>=1){
    #pragma unroll
    for(int k=0;k<K;k++) a[k]+=__shfl_down_sync(0xffffffffu,a[k],j);
  }
  if(THREADS>32) {
    __shared__ double tmp[K][THREADS/32];
    if((tid&31)==0){
      #pragma unroll
      for(int k=0;k<K;k++) tmp[k][tid/32]=a[k];
    }
    __syncthreads();
    if(tid<32){
      #pragma unroll
      for(int k=0;k<K;k++) a[k]=(tid<THREADS/32)?tmp[k][tid]:0.;
      #pragma unroll
      for(int j=THREADS/64;j>0;j>>=1){
        #pragma unroll
        for(int k=0;k<K;k++) a[k]+=__shfl_down_sync(0xffffffffu,a[k],j);
      }
    }
  }
  if(tid==0){
    #pragma unroll
    for(int k=0;k<K;k++) dest[row*K+k]=a[k];
  }
}
#define SPMM(FUNC,K,TRANS,N) extern "C" __global__ void FUNC(const float* v,const int* i,const int* p,const float* b,const double* x,double* y){ spmm<K,TRANS,N>(v,i,p,b,x,y); }
SPMM(f5,5,false,64)
SPMM(f6,6,false,64)
SPMM(t5,5,true,256)
SPMM(t6,6,true,256)

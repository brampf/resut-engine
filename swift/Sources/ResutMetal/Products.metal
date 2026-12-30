#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define SG 2
using Scope = execution_simdgroups<SG>;
using Mat = tensor<device bfloat, dextents<int,2>, tensor_inline>;

// Checkpoint rows are contiguous in K. Only the final store rounds to BF16.
kernel void linearProduct(device bfloat *x, device bfloat *w, device bfloat *y,
                          constant uint *p, uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr int T=64;
    int m=p[0], n=p[1], k=p[2], row=T*tile.y, col=T*tile.x;
    Mat a(x+row*k,dextents<int,2>(k,min(T,m-row)));
    Mat b(w+col*k,dextents<int,2>(k,min(T,n-col)));
    matmul2d<matmul2d_descriptor(T,T,int(dynamic_extent),false,true,false),Scope> op;
    auto acc=op.get_destination_cooperative_tensor<Mat,Mat,float>();
    op.run(a,b,acc);
    #pragma clang loop unroll(full)
    for (ushort i=0;i<acc.get_capacity();++i) {
        if (acc.is_valid_element(i)) {
            auto pos=acc.get_multidimensional_index(i);
            int r=row+pos[1], c=col+pos[0];
            if (r<m && c<n) y[r*n+c]=bfloat(acc[i]);
        }
    }
}

struct Params { int m,n,k,first,rows,group,causal; };
// One group owns 32 rows of one head. Keep numerator in the cooperative
// accumulator and rescale it whenever a new block raises the row maximum.
kernel void online(device bfloat *q, device bfloat *k, device bfloat *v, device bfloat *out,
                   constant Params &p, uint3 t [[threadgroup_position_in_grid]],
                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint width [[threads_per_simdgroup]]) {
    constexpr int R=32, B=64, D=128;
    int first=p.first+t.y*R, head=t.z, kv=head/p.group;
    int rows=min(R,p.first+p.rows-first);
    int end=p.causal ? first+rows : p.n;
    threadgroup float tile[R*B], high[R], denom[R], scale[R];
    using Local=tensor<threadgroup float,dextents<int,2>,tensor_inline>;
    Mat Q(q+(head*p.m+first)*D,dextents<int,2>(D,rows));
    matmul2d<matmul2d_descriptor(R,B,D,false,true),Scope> qk;
    matmul2d<matmul2d_descriptor(R,D,int(dynamic_extent),false,false,false,
        matmul2d_descriptor::mode::multiply_accumulate),Scope> pv;
    auto acc=pv.get_destination_cooperative_tensor<Local,Mat,float>();
    #pragma clang loop unroll(full)
    for (ushort i=0;i<acc.get_capacity();++i)
        if (acc.is_valid_element(i)) acc[i]=0;
    for (int base=0;base<end;base+=B) {
        int n=min(B,end-base);
        Mat K(k+(kv*p.n+base)*D,dextents<int,2>(D,n));
        Mat V(v+(kv*p.n+base)*D,dextents<int,2>(D,n));
        auto scores=qk.get_destination_cooperative_tensor<Mat,Mat,float>();
        qk.run(Q,K,scores);
        Local block(tile,dextents<int,2>(B,R));
        scores.store(block);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int row=simd;row<R;row+=SG) {
            int valid=p.causal ? clamp(first+row+1-base,0,n) : n;
            float old=base ? high[row] : -INFINITY;
            float h=old;
            for (int j=lane;j<valid;j+=width) h=max(h,tile[row*B+j]*rsqrt(128.f));
            h=simd_max(h);
            float rescale=base ? exp(old-h) : 0;
            float sum=0;
            for (int j=lane;j<n;j+=width) {
                float w=j<valid ? exp(tile[row*B+j]*rsqrt(128.f)-h) : 0;
                tile[row*B+j]=w;
                sum+=w;
            }
            sum=simd_sum(sum);
            if (!lane) {
                high[row]=h;
                denom[row]=(base ? denom[row]*rescale : 0)+sum;
                scale[row]=rescale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort i=0;i<acc.get_capacity();++i)
            if (acc.is_valid_element(i)) acc[i]*=scale[acc.get_multidimensional_index(i)[1]];
        Local P(tile,dextents<int,2>(n,R),array<int,2>{1,B});
        pv.run(P,V,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort i=0;i<acc.get_capacity();++i) {
        if (acc.is_valid_element(i)) {
            auto pos=acc.get_multidimensional_index(i);
            if (pos[1]<rows) out[(head*p.m+first+pos[1])*D+pos[0]]=bfloat(acc[i]/denom[pos[1]]);
        }
    }
}


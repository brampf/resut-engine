#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#ifndef TM
#define TM 64
#define TN 64
#define SG 4
#define CW 8
#define CH 8
#define RELAX 0
#endif
using Scope = execution_simdgroups<SG>;
using Mat = tensor<device bfloat, dextents<int,2>, tensor_inline>;
struct Params { int m,n,k,first,rows,group,causal; };

// Linear and QK^T share the checkpoint's [output,input] layout.
kernel void product(device bfloat *a, device bfloat *b, device bfloat *c,
                    constant Params &p, uint3 t [[threadgroup_position_in_grid]]) {
    int x=t.x*TN, y=t.y*TM;
    Mat A(a+(t.z*p.m+p.first)*p.k, dextents<int,2>(p.k,p.rows));
    Mat B(b+(t.z/p.group)*p.n*p.k, dextents<int,2>(p.k,p.n));
    Mat C(c+t.z*p.rows*p.n, dextents<int,2>(p.n,p.rows));
    auto l=A.slice(0,y), r=B.slice(0,x), d=C.slice(x,y);
    matmul2d<matmul2d_descriptor(TM,TN,int(dynamic_extent),false,true,RELAX),Scope> op;
    if (x+TN <= p.n && y+TM <= p.rows) {
        auto left=A.slice<dynamic_extent,TM>(0,y);
        auto right=B.slice<dynamic_extent,TN>(0,x);
        auto dest=C.slice<TN,TM>(x,y);
        op.run(left,right,dest);
    } else {
        op.run(l,r,d);
    }
}

kernel void normalize(device bfloat *s, constant Params &p,
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint width [[threads_per_simdgroup]]) {
    s+=row*p.n;
    uint end=p.causal ? p.first+row%p.rows+1 : p.n;
    float high=-INFINITY;
    for(uint i=lane;i<end;i+=width) high=max(high,float(s[i]));
    high=simd_max(high);
    float sum=0;
    for(uint i=lane;i<end;i+=width) sum+=fast::exp((float(s[i])-high)*rsqrt(128.f));
    float inv=1/simd_sum(sum);
    for(uint i=lane;i<uint(p.n);i+=width)
        s[i]=bfloat(i<end ? fast::exp((float(s[i])-high)*rsqrt(128.f))*inv : 0.f);
}

kernel void weighted(device bfloat *s, device bfloat *v, device bfloat *o,
                     constant Params &p, uint3 t [[threadgroup_position_in_grid]]) {
    int x=t.x*TN, y=t.y*TM;
    Mat A(s+t.z*p.rows*p.n,dextents<int,2>(p.n,p.rows));
    Mat B(v+(t.z/p.group)*p.n*128,dextents<int,2>(128,p.n));
    Mat C(o+(t.z*p.m+p.first)*128,dextents<int,2>(128,p.rows));
    auto l=A.slice(0,y), r=B.slice(x,0), d=C.slice(x,y);
    matmul2d<matmul2d_descriptor(TM,TN,int(dynamic_extent),false,false,RELAX),Scope> op;
    op.run(l,r,d);
}

kernel void convolution(device bfloat *a, device bfloat *b, device bfloat *c,
                        constant Params &p, uint3 t [[threadgroup_position_in_grid]]) {
    using Image=tensor<device bfloat,dextents<int,4>,tensor_inline>;
    Image A(a,dextents<int,4>(p.k,p.m,p.m,1)), B(b,dextents<int,4>(p.k,p.k,3,3));
    Image C(c,dextents<int,4>(p.k,p.m,p.m,1));
    int x=t.x*CW,y=t.y*CH,z=t.z*TN;
    auto l=A.slice(0,x,y,0), r=B.slice(z,0,0,0), d=C.slice(z,x,y,0);
    constexpr auto desc=convolution2d_descriptor(int4(TN,CW,CH,1),int4(-1,CW+2,CH+2,1),
        int2(3),convolution2d_activation_layout::nhwc,convolution2d_weights_layout::hwio,
        int2(1),int2(1),1,RELAX);
    convolution2d<desc,Scope> op;
    op.set_offsets(int2(-1));
    op.run(l,r,d);
}

kernel void checksum(device const uchar *bytes, device uint *sums, constant ulong &length,
                     uint i [[thread_position_in_grid]], uint count [[threads_per_grid]]) {
    uint sum=0;
    for(ulong j=i;j<length;j+=count) sum+=bytes[j];
    sums[i]=sum;
}

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template<bool relaxed,typename T=float>
kernel void product(device T *a, device bfloat *b, device float *c,
                    constant uint3 &mnk, uint2 t [[threadgroup_position_in_grid]]) {
    int x=t.x*64, y=t.y*64;
    tensor<device T,dextents<int,2>,tensor_inline> A(a,dextents<int,2>(mnk.z,mnk.x));
    tensor<device bfloat,dextents<int,2>,tensor_inline> B(b,dextents<int,2>(mnk.z,mnk.y));
    tensor<device float,dextents<int,2>,tensor_inline> C(c,dextents<int,2>(mnk.y,mnk.x));
    auto l=A.slice(0,y); auto r=B.slice(0,x); auto d=C.slice(x,y);
    matmul2d<matmul2d_descriptor(64,64,int(dynamic_extent),false,true,relaxed),execution_simdgroups<2>> op;
    op.run(l,r,d);
}
template [[host_name("strict")]] kernel void product<false>(device float*,device bfloat*,device float*,constant uint3&,uint2);
template [[host_name("relaxed")]] kernel void product<true>(device float*,device bfloat*,device float*,constant uint3&,uint2);
template [[host_name("wideout")]] kernel void product<false,bfloat>(device bfloat*,device bfloat*,device float*,constant uint3&,uint2);

using BF = tensor<device bfloat,dextents<int,2>,tensor_inline>;
using FP = tensor<device float,dextents<int,2>,tensor_inline>;
// One head at a time per z slice. Each dispatch covers a band of queries.
kernel void score(device bfloat *q,device bfloat *k,device float *s,constant uint3 &p,uint3 t [[threadgroup_position_in_grid]]) {
    int n=p.x, m=p.y, x=t.x*64,y=t.y*64;
    BF a(q+(t.z*n+p.z)*128,dextents<int,2>(128,m)), b(k+t.z*n*128,dextents<int,2>(128,n));
    FP c(s+t.z*m*n,dextents<int,2>(n,m));
    auto l=a.slice(0,y),r=b.slice(0,x); auto d=c.slice(x,y);
    matmul2d<matmul2d_descriptor(64,64,128,false,true),execution_simdgroups<2>> op;
    op.run(l,r,d);
}
kernel void soft(device float *s, device bfloat *o, constant uint3 &p,uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_simdgroup]]) {
    s+=row*p.x; o+=row*p.x;
    float high=-INFINITY,sum=0;
    for(uint j=i;j<p.x;j+=32) high=max(high,s[j]);
    high=simd_max(high);
    for(uint j=i;j<p.x;j+=32) sum+=exp((s[j]-high)*rsqrt(128.f));
    float inv=1/simd_sum(sum);
    for(uint j=i;j<p.x;j+=32) o[j]=bfloat(exp((s[j]-high)*rsqrt(128.f))*inv);
}
kernel void value32(device bfloat *s,device bfloat *v,device float *o,constant uint3 &p,uint3 t [[threadgroup_position_in_grid]]) {
    int n=p.x,m=p.y,x=t.x*64,y=t.y*64;
    BF a(s+t.z*m*n,dextents<int,2>(n,m)), b(v+t.z*n*128,dextents<int,2>(128,n));
    FP c(o+(t.z*n+p.z)*128,dextents<int,2>(128,m));
    auto l=a.slice(0,y),r=b.slice(x,0); auto d=c.slice(x,y);
    matmul2d<matmul2d_descriptor(64,64,int(dynamic_extent)),execution_simdgroups<2>> op;
    op.run(l,r,d);
}

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template<bool relaxed>
kernel void product(device float *a, device bfloat *b, device float *c,
                    constant uint3 &mnk, uint2 t [[threadgroup_position_in_grid]]) {
    int x=t.x*64, y=t.y*64;
    tensor<device float,dextents<int,2>,tensor_inline> A(a,dextents<int,2>(mnk.z,mnk.x));
    tensor<device bfloat,dextents<int,2>,tensor_inline> B(b,dextents<int,2>(mnk.z,mnk.y));
    tensor<device float,dextents<int,2>,tensor_inline> C(c,dextents<int,2>(mnk.y,mnk.x));
    auto l=A.slice(0,y); auto r=B.slice(0,x); auto d=C.slice(x,y);
    matmul2d<matmul2d_descriptor(64,64,int(dynamic_extent),false,true,relaxed),execution_simdgroups<2>> op;
    op.run(l,r,d);
}
template [[host_name("strict")]] kernel void product<false>(device float*,device bfloat*,device float*,constant uint3&,uint2);
template [[host_name("relaxed")]] kernel void product<true>(device float*,device bfloat*,device float*,constant uint3&,uint2);

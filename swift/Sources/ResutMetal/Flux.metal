#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define ATILE 128
template<bool relaxed,int K=256>
kernel void product(device float *a, device bfloat *b, device float *c,
                    constant uint4 &mnk, uint2 t [[threadgroup_position_in_grid]]) {
    int x=t.x*64,y=t.y*64;
    tensor<device float,dextents<int,2>,tensor_inline> A(a,dextents<int,2>(mnk.z,mnk.x));
    tensor<device bfloat,dextents<int,2>,tensor_inline> B(b,dextents<int,2>(mnk.z,mnk.y));
    tensor<device float,dextents<int,2>,tensor_inline> C(c,dextents<int,2>(mnk.y,mnk.x));
    auto l=A.slice(0,y); auto r=B.slice(0,x); auto d=C.slice(x,y);
    using Scope=execution_simdgroups<2>;
    if constexpr(K>0) {
        constexpr int step=K;
        matmul2d<matmul2d_descriptor(64,64,step,false,true,relaxed,
            matmul2d_descriptor::mode::multiply_accumulate),Scope> op;
        auto acc=op.template get_destination_cooperative_tensor<decltype(A),decltype(B),float>();
        #pragma clang loop unroll(full)
        for(ushort i=0;i<acc.get_capacity();i++) if(acc.is_valid_element(i)) acc[i]=0;
        for(int i=0;i<int(mnk.z);i+=step) {
            auto u=A.slice<step,dynamic_extent>(i,y); auto v=B.slice<step,dynamic_extent>(i,x);
            op.run(u,v,acc);
        }
        if constexpr(relaxed) {
            #pragma clang loop unroll(full)
            for(ushort i=0;i<acc.get_capacity();i++)
                if(acc.is_valid_element(i)) acc[i]*=as_type<float>(mnk.w);
        }
        acc.store(d);
    } else {
        matmul2d<matmul2d_descriptor(64,64,int(dynamic_extent),false,true,relaxed),Scope> op;
        op.run(l,r,d);
    }
}
template [[host_name("relaxed")]] kernel void product<true,0>(device float*,device bfloat*,device float*,constant uint4&,uint2);
template [[host_name("strict")]] kernel void product<false,0>(device float*,device bfloat*,device float*,constant uint4&,uint2);
template [[host_name("corrected")]] kernel void product<true>(device float*,device bfloat*,device float*,constant uint4&,uint2);

// Two independent products as in the stacked-row experiment. Sum once in FP32
// before storing, avoiding a doubled FP32 expansion and a separate sum pass.
kernel void split(device bfloat *x,device bfloat *w,device float *out,
                  constant uint4 &p,uint2 group [[threadgroup_position_in_grid]]) {
    int col=group.x*64,row=group.y*64;
    using BF=tensor<device bfloat,dextents<int,2>,tensor_inline>;
    BF a(x,dextents<int,2>(p.z,p.x)), lo(x+p.x*p.z,dextents<int,2>(p.z,p.x));
    BF b(w,dextents<int,2>(p.z,p.y));
    tensor<device float,dextents<int,2>,tensor_inline> c(out,dextents<int,2>(p.y,p.x));
    auto h=a.slice(0,row), l=lo.slice(0,row), r=b.slice(0,col);
    matmul2d<matmul2d_descriptor(64,64,int(dynamic_extent),false,true,false),execution_simdgroups<2>> op;
    auto u=op.get_destination_cooperative_tensor<BF,BF,float>();
    auto v=op.get_destination_cooperative_tensor<BF,BF,float>();
    op.run(h,r,u);
    op.run(l,r,v);
    #pragma clang loop unroll(full)
    for(ushort i=0;i<u.get_capacity();i++) if(u.is_valid_element(i)) u[i]+=v[i];
    auto dst=c.slice(col,row);
    u.store(dst);
}
using FP = tensor<device float,dextents<int,2>,tensor_inline>;
// One head at a time per z slice. Each dispatch covers a band of queries.
template<typename T,bool relax=true>
kernel void score(device T *q,device T *k,device float *s,constant uint3 &p,uint3 t [[threadgroup_position_in_grid]]) {
    int n=p.x, m=p.y, x=t.x*ATILE,y=t.y*ATILE;
    tensor<device T,dextents<int,2>,tensor_inline> a(q+(t.z*n+p.z)*128,dextents<int,2>(128,m)), b(k+t.z*n*128,dextents<int,2>(128,n));
    FP c(s+t.z*m*n,dextents<int,2>(n,m));
    auto l=a.slice(0,y),r=b.slice(0,x); auto d=c.slice(x,y);
    matmul2d<matmul2d_descriptor(ATILE,ATILE,128,false,true,relax),execution_simdgroups<2>> op;
    op.run(l,r,d);
}
template [[host_name("scoreR")]] kernel void score<float>(device float*,device float*,device float*,constant uint3&,uint3);
template [[host_name("scoreExact")]] kernel void score<float,false>(device float*,device float*,device float*,constant uint3&,uint3);
template<typename T>
kernel void soft(device float *s, device T *o, constant uint3 &p,uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_simdgroup]]) {
    s+=row*p.x; o+=row*p.x;
    float high=-INFINITY,sum=0;
    for(uint j=i;j<p.x;j+=32) high=max(high,s[j]);
    high=simd_max(high);
    for(uint j=i;j<p.x;j+=32) sum+=exp((s[j]-high)*rsqrt(128.f));
    float inv=1/simd_sum(sum);
    for(uint j=i;j<p.x;j+=32) {
        float v=exp((s[j]-high)*rsqrt(128.f))*inv;
        o[j]=T(v);
    }
}
template [[host_name("softR")]] kernel void soft<float>(device float*,device float*,constant uint3&,uint,uint);
template<typename T,bool relax=true>
kernel void value32(device T *s,device T *v,device float *o,constant uint3 &p,uint3 t [[threadgroup_position_in_grid]]) {
    int n=p.x,m=p.y,x=t.x*ATILE,y=t.y*ATILE;
    tensor<device T,dextents<int,2>,tensor_inline> a(s+t.z*m*n,dextents<int,2>(n,m)), b(v+t.z*n*128,dextents<int,2>(128,n));
    FP c(o+(t.z*n+p.z)*128,dextents<int,2>(128,m));
    auto l=a.slice(0,y),r=b.slice(x,0); auto d=c.slice(x,y);
    matmul2d<matmul2d_descriptor(ATILE,ATILE,int(dynamic_extent),false,false,relax),execution_simdgroups<2>> op;
    op.run(l,r,d);
}
template [[host_name("value32R")]] kernel void value32<float>(device float*,device float*,device float*,constant uint3&,uint3);
template [[host_name("value32Exact")]] kernel void value32<float,false>(device float*,device float*,device float*,constant uint3&,uint3);

// One group owns 32 rows of one head. Keep numerator in the cooperative
// accumulator and rescale it whenever a new block raises the row maximum.
template<bool relaxed>
kernel void attention(device float *q, device float *k, device float *v, device float *out,
                   constant uint4 &p, uint3 t [[threadgroup_position_in_grid]],
                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int R=32, B=ATILE, D=128, SG=4;
    using Scope=execution_simdgroups<SG>;
    int first=p.z+t.y*R, head=t.z, kv=head;
    int rows=min(R,int(p.x)-first);
    int end=int(p.x), stride=max(B,end);
    threadgroup float tile[R*B], high[R], denom[R], scale[R];
    using Local=tensor<threadgroup float,dextents<int,2>,tensor_inline>;
    FP Q(q+(head*stride+first)*D,dextents<int,2>(D,rows));
    matmul2d<matmul2d_descriptor(R,B,D,false,true,relaxed),Scope> qk;
    matmul2d<matmul2d_descriptor(R,D,B,false,false,relaxed,
        matmul2d_descriptor::mode::multiply_accumulate),Scope> pv;
    auto acc=pv.template get_destination_cooperative_tensor<Local,FP,float>();
    #pragma clang loop unroll(full)
    for (ushort i=0;i<acc.get_capacity();++i)
        if (acc.is_valid_element(i)) acc[i]=0;
    for (int base=0;base<end;base+=B) {
        // End-align the last full tile, masking keys already visited.
        int offset=min(base,stride-B), skip=base-offset;
        FP K(k+(kv*stride+offset)*D,dextents<int,2>(D,B));
        FP V(v+(kv*stride+offset)*D,dextents<int,2>(D,B));
        auto scores=qk.template get_destination_cooperative_tensor<FP,FP,float>();
        qk.run(Q,K,scores);
        Local block(tile,dextents<int,2>(B,R));
        scores.store(block);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int row=simd;row<R;row+=SG) {
            float old=base ? high[row] : -INFINITY;
            float factor=(1.44269504089f*0.08838834765f)*(relaxed ? as_type<float>(p.y) : 1.f);
            float h=old;
            float sum=0;
            threadgroup float *pRow=tile+row*B;
            // Keep logits in registers between maximum and exponential.
            constexpr int N=B/32;
            float logits[N];
            #pragma clang loop unroll(full)
            for(int i=0;i<N;i++) {
                int col=lane+i*32;
                logits[i]=(col<skip || col+offset>=end) ? -INFINITY : pRow[col]*factor;
                h=max(h,logits[i]);
            }
            h=simd_max(h);
            float rescale=base ? (relaxed ? fast::exp2(old-h) : precise::exp2(old-h)) : 0;
            #pragma clang loop unroll(full)
            for(int i=0;i<N;i+=4) {
                float4 z=float4(logits[i],logits[i+1],logits[i+2],logits[i+3])-h;
                float4 v=relaxed ? fast::exp2(z) : precise::exp2(z);
                for(int j=0;j<4;j++) pRow[lane+(i+j)*32]=v[j];
                sum+=dot(v,float4(1));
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
        Local P(tile,dextents<int,2>(B,R));
        pv.run(P,V,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort i=0;i<acc.get_capacity();++i) {
        if (acc.is_valid_element(i)) {
            auto pos=acc.get_multidimensional_index(i);
            if (pos[1]<rows) {
                int row=first+pos[1];
                int dst=row*24+head;
                out[dst*D+pos[0]]=acc[i]*(relaxed ? as_type<float>(p.y) : 1.f)/denom[pos[1]];
            }
        }
    }
}

template [[host_name("online")]] kernel void attention<true>(
    device float*,device float*,device float*,device float*,constant uint4&,uint3,uint,uint);
template [[host_name("onlineStrict")]] kernel void attention<false>(
    device float*,device float*,device float*,device float*,constant uint4&,uint3,uint,uint);

// Short text blocks have 80 rows. Pad to one key tile and mask the tail in online.
kernel void prepareHeads(device float4 *q, device float4 *k, device float4 *v,
    device bfloat4 *gq, device bfloat4 *gk, device float2 *c, device float2 *s,
    device float4 *rq, device float4 *rk, device float4 *rv, constant uint3 &p,
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=i/(24*32), head=(i/32)%24, dst=(head*max(p.x,128u)+row)*32+lane;
    if (row>=p.x) {
        rq[dst]=rk[dst]=rv[dst]=float4(0);
        return;
    }
    float2 a=c[row*32+lane], b=s[row*32+lane];
    float4 u=q[i], w=k[i];
    u*=rsqrt(simd_sum(dot(u,u))/128+1e-6f)*float4(gq[lane]);
    w*=rsqrt(simd_sum(dot(w,w))/128+1e-6f)*float4(gk[lane]);
    float4 r=b.xxyy*float4(-1,1,-1,1);
    rq[dst]=u*a.xxyy+u.yxwz*r;
    rk[dst]=w*a.xxyy+w.yxwz*r;
    rv[dst]=v[i];
}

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

// One group per padded pixel. Include the copy in the measured command buffer.
kernel void halo(device bfloat *a, device bfloat *dst, constant Params &p,
                 uint2 xy [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint2 threads [[threads_per_threadgroup]]) {
    int x=int(xy.x)-1, y=int(xy.y)-1;
    int pitch=((p.m+CW-1)/CW)*CW+2;
    bool valid=x>=0 && y>=0 && x<p.m && y<p.m;
    for (int i=tid;i<p.k;i+=threads.x)
        dst[(xy.y*pitch+xy.x)*p.k+i]=valid ? a[(y*p.m+x)*p.k+i] : bfloat(0);
}

// Tile-local origins and explicit parent strides. No negative offset, implicit
// padding or dynamic channel sentinel. All SG SIMD groups participate together.
template<int C>
inline void convolve(device bfloat *a, device bfloat *b, device bfloat *c,
                     int size, uint3 t) {
    constexpr int O=C<TN ? C : TN;
    int x=t.x*CW,y=t.y*CH,z=t.z*O;
    int pitch=((size+CW-1)/CW)*CW+2;
    using Image=tensor<device bfloat,dextents<int,4>,tensor_inline>;
    Image src(a+(y*pitch+x)*C,dextents<int,4>(C,CW+2,CH+2,1),
              array<int,4>{1,C,pitch*C,pitch*C*(CH+2)});
    Image weights(b+z,dextents<int,4>(O,C,3,3),array<int,4>{1,C,C*C,3*C*C});
    Image dst(c+(y*size+x)*C+z,dextents<int,4>(O,min(CW,size-x),min(CH,size-y),1),
              array<int,4>{1,C,size*C,size*size*C});
    constexpr auto desc=convolution2d_descriptor(int4(O,CW,CH,1),int4(C,CW+2,CH+2,1),
        int2(3),convolution2d_activation_layout::nhwc,convolution2d_weights_layout::hwio,
        int2(1),int2(1),1,RELAX);
    convolution2d<desc,Scope> op;
    if (x+CW<=size && y+CH<=size) {
        op.run(src,weights,dst);
    } else {
        auto result=op.template get_destination_cooperative_tensor<Image,Image,float>();
        op.run(src,weights,result);
        for (ushort i=0;i<result.get_capacity();++i) {
            if (result.is_valid_element(i)) {
                auto pos=result.get_multidimensional_index(i);
                int ox=x+pos[1], oy=y+pos[2];
                if (ox<size && oy<size) c[(oy*size+ox)*C+z+pos[0]]=bfloat(result[i]);
            }
        }
    }
}

kernel void convolution(device bfloat *a, device bfloat *b, device bfloat *c,
                        constant Params &p, uint3 t [[threadgroup_position_in_grid]]) {
    if (p.k==32) convolve<32>(a,b,c,p.m,t);
    else if (p.k==128) convolve<128>(a,b,c,p.m,t);
    else convolve<512>(a,b,c,p.m,t);
}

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
            float rescale=base ? fast::exp(old-h) : 0;
            float sum=0;
            for (int j=lane;j<n;j+=width) {
                float w=j<valid ? fast::exp(tile[row*B+j]*rsqrt(128.f)-h) : 0;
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

kernel void checksum(device const uchar *bytes, device uint *sums, constant ulong &length,
                     uint i [[thread_position_in_grid]], uint count [[threads_per_grid]]) {
    uint sum=0;
    for(ulong j=i;j<length;j+=count) sum+=bytes[j];
    sums[i]=sum;
}

#include <metal_stdlib>
using namespace metal;
kernel void euler(device const bfloat *x,device const bfloat *v,device bfloat *y,
                  constant float &delta,uint i [[thread_position_in_grid]]) {
    bfloat term=bfloat(float(v[i])*delta);
    y[i]=bfloat(float(x[i])+float(term));
}
kernel void widenSample(device const bfloat *x,device float *out,constant uint &unused,
                        uint i [[thread_position_in_grid]]) {
    out[i]=float(x[i]);
}
kernel void euler32(device const float *x,device const bfloat *v,device float *y,
                    constant float &delta,uint i [[thread_position_in_grid]]) {
    y[i]=x[i]+float(v[i])*delta;
}
kernel void unpack32(device const float *x,device const bfloat *mean,device const bfloat *variance,
                     device bfloat *out,constant uint &w,uint i [[thread_position_in_grid]]) {
    uint token=i/128, f=i%128;
    uint y=2*(token/w)+(f%4)/2, col=2*(token%w)+f%2;
    float stddev=sqrt(float(variance[f])+0.0001f);
    out[(y*2*w+col)*32+f/4]=bfloat(x[i]*stddev+float(mean[f]));
}
kernel void embedding(device const bfloat *table,device const uint *ids,device bfloat *out,
                       constant uint &width,uint i [[thread_position_in_grid]]) {
    out[i]=table[ids[i/width]*width+i%width];
}
kernel void unpack(device const bfloat *x,device const bfloat *mean,device const bfloat *variance,
                   device bfloat *out,constant uint &w,uint i [[thread_position_in_grid]]) {
    uint token=i/128, f=i%128;
    uint y=2*(token/w)+(f%4)/2, col=2*(token%w)+f%2;
    bfloat stddev=bfloat(sqrt(float(bfloat(variance[f]+bfloat(0.0001f)))));
    bfloat product=bfloat(x[i]*stddev);
    out[(y*2*w+col)*32+f/4]=product+mean[f];
}

// 1024 partial sums per group, first for the mean then for centered squares.
// The working set stays fixed as the spatial dimensions grow.
kernel void partial(device const bfloat *x,device float *scratch,constant uint4 &p,
                    uint i [[thread_position_in_grid]]) {
    uint group=i/1024, channels=p.y/32;
    float sum=0;
    for (uint j=i%1024;j<p.x*channels;j+=1024) {
        float a=float(x[(j/channels)*p.y+group*channels+j%channels]);
        if(p.z) {float d=a-scratch[32768+group];sum+=d*d;} else sum+=a;
    }
    scratch[i]=sum;
}
kernel void reduceGroup(device float *scratch,constant uint4 &p,uint group [[thread_position_in_grid]]) {
    float4 sum=0;
    for(uint j=0;j<1024;j+=4) sum+=((device float4*)scratch)[group*256+j/4];
    float value=dot(sum,float4(1))/(p.x*(p.y/32));
    scratch[32768+p.z*32+group]=p.z ? rsqrt(value+1e-6f) : value;
}
kernel void activate(device const bfloat *x,device const bfloat *gain,device const bfloat *bias,
                     device const float *stats,device bfloat *y,constant uint &channels,
                     uint i [[thread_position_in_grid]]) {
    uint c=i%channels,g=c/(channels/32);
    float z=(float(x[i])-stats[32768+g])*stats[32800+g];
    float f=float(bfloat(z*float(gain[c])+float(bias[c])));
    y[i]=bfloat(f/(1.f+exp(-f)));
}
kernel void residual(device const bfloat *x,device bfloat *y,constant uint &unused,
                     uint i [[thread_position_in_grid]]) {y[i]=bfloat(x[i]+y[i]);}
kernel void embedding32(device const bfloat *table,device const uint *ids,device float *out,
                       constant uint &width,uint i [[thread_position_in_grid]]) {
    out[i]=float(table[ids[i/width]*width+i%width]);
}

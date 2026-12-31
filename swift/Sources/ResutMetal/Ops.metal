#include <metal_stdlib>
using namespace metal;
kernel void euler(device const bfloat *x,device const bfloat *v,device bfloat *y,
                  constant float &delta,uint i [[thread_position_in_grid]]) {
    bfloat term=bfloat(float(v[i])*delta);
    y[i]=bfloat(float(x[i])+float(term));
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
inline bfloat activated(bfloat value,device const bfloat *gain,device const bfloat *bias,
                        device const float *stats,uint channels,uint i) {
    uint c=i%channels,g=c/(channels/32);
    float z=(float(value)-stats[32768+g])*stats[32800+g];
    float f=float(bfloat(z*float(gain[c])+float(bias[c])));
    return bfloat(f/(1.f+exp(-f)));
}
kernel void activate(device const bfloat *x,device const bfloat *gain,device const bfloat *bias,
                     device const float *stats,device bfloat *y,constant uint &channels,
                     uint i [[thread_position_in_grid]]) {
    y[i]=activated(x[i],gain,bias,stats,channels,i);
}
kernel void activateInPlace(device bfloat *x,device const bfloat *gain,device const bfloat *bias,
                            device const float *stats,constant uint &channels,
                            uint i [[thread_position_in_grid]]) {
    x[i]=activated(x[i],gain,bias,stats,channels,i);
}
kernel void residual(device const bfloat *x,device bfloat *y,constant uint &unused,
                     uint i [[thread_position_in_grid]]) {y[i]=bfloat(x[i]+y[i]);}
kernel void embedding32(device const bfloat *table,device const uint *ids,device float *out,
                       constant uint &width,uint i [[thread_position_in_grid]]) {
    out[i]=float(table[ids[i/width]*width+i%width]);
}

kernel void narrow(device const float *x,device bfloat *y,uint i [[thread_position_in_grid]]) {
    y[i]=bfloat(x[i]);
}
kernel void zDecode(device const float *x,device bfloat *y,constant uint &plane,uint i [[thread_position_in_grid]]) {
    bfloat v=bfloat(x[(i%16)*plane+i/16]);
    y[i]=bfloat(float(v)/0.3611f)+bfloat(0.1159f);
}
kernel void zStep(device const float *x,device const bfloat *raw,device float *y,constant float &delta,uint i [[thread_position_in_grid]]) {
    float term=-float(raw[i])*delta;
    y[i]=x[i]+term;
}
kernel void euler32(device const float *x,device const float *v,device float *y,constant float &delta,uint i [[thread_position_in_grid]]) {
    float term=v[i]*delta;
    y[i]=x[i]+term;
}

kernel void fluxPack(device const float *x,device bfloat *y,constant uint2 &p,uint i [[thread_position_in_grid]]) {
    bfloat hi=bfloat(x[i]); y[i]=hi;
    if(p.y) y[i+p.x]=bfloat(x[i]-float(hi));
}
kernel void fluxSum(device const float *x,device float *y,constant uint &n,uint i [[thread_position_in_grid]]) {
    y[i]=x[i]+x[i+n];
}
kernel void fluxTap(device float *a,device float *b,constant uint &tap,uint i [[thread_position_in_grid]]) {
    b[(i/2560*8+tap)*2560+i%2560]=a[i];
}

kernel void partial32(device const float *x,device float *scratch,constant uint4 &p,
                    uint i [[thread_position_in_grid]]) {
    uint group=i/1024, channels=p.y/32;
    float sum=0;
    for (uint j=i%1024;j<p.x*channels;j+=1024) {
        float a=float(x[(j/channels)*p.y+group*channels+j%channels]);
        if(p.z) {float d=a-scratch[32768+group];sum+=d*d;} else sum+=a;
    }
    scratch[i]=sum;
}
inline float activated32(float value,device const float *gain,device const float *bias,
                        device const float *stats,uint channels,uint i) {
    uint c=i%channels,g=c/(channels/32);
    float z=(float(value)-stats[32768+g])*stats[32800+g];
    float f=float(float(z*float(gain[c])+float(bias[c])));
    return float(f/(1.f+exp(-f)));
}
kernel void activate32(device const float *x,device const float *gain,device const float *bias,
                     device const float *stats,device float *y,constant uint &channels,
                     uint i [[thread_position_in_grid]]) {
    y[i]=activated32(x[i],gain,bias,stats,channels,i);
}
kernel void activateInPlace32(device float *x,device const float *gain,device const float *bias,
                            device const float *stats,constant uint &channels,
                            uint i [[thread_position_in_grid]]) {
    x[i]=activated32(x[i],gain,bias,stats,channels,i);
}
kernel void residual32(device const float *x,device float *y,constant uint &unused,
                     uint i [[thread_position_in_grid]]) {y[i]=float(x[i]+y[i]);}

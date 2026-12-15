// Identical scalar HR recurrence for each row, with one warp reducing the 24 hidden channels.
extern "C" __global__ void hr_scan(const float* obs, const float* hr, const bool* step,
        const float* init, const float* base, const float* wi, const float* wo,
        const float* bias, float* clean, float* alpha, int H) {
    const int b=blockIdx.x, lane=threadIdx.x; float state=init[b];
    for(int t=0;t<H;++t) {
        const int i=b*H+t;const float o=obs[i],d=fminf(4.f,fabsf(o-state));
        float val=0.f;
        if(lane<24) { const float h=base[i*24+lane]+d*wi[lane]; val=wo[lane]*h/(1.f+expf(-h)); }
        #pragma unroll
        for(int n=16;n>=1;n/=2) val+=__shfl_down_sync(0xffffffffu,val,n);
        val=__shfl_sync(0xffffffffu,val,0);
        const float a=hr[i]/(1.f+expf(-(val+bias[0])));
        if(step[i]) state=a*o+(1.f-a)*(.985f*state-.009f);
        if(!lane) { clean[i]=state;alpha[i]=a; }
    }
}
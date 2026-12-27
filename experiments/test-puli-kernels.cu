// Standalone numerical and timing check, built with test-puli-kernels.cmd.
#include "ggml-cuda/tq1-g.cuh"
#include <random>

#define CU(expr) do { auto e = (expr); if (e != cudaSuccess) { fprintf(stderr,"%s: %s\n", #expr, cudaGetErrorString(e)); exit(2); } } while(0)

static float decode(const block_tq1_g & w, int e) {
    const float gain[] = {0.62f,0.86f,1.12f,1.48f};
    const int place[] = {1,3,9,27,81};
    const int q = e < 160 ? w.qs[e%32] : e < 240 ? w.qs[32+e%16] : w.qh[e%4];
    const int d = e < 160 ? e/32 : e < 240 ? (e-160)/16 : (e-240)/4;
    const int trit = ((uint8_t(q*place[d])*3)>>8)-1;
    return trit*gain[(w.g[e/64]>>(2*(e/16%4)))&3]*exp2f((int(w.s[e/128])-128)/24.f);
}

int main() {
    constexpr int k = 6656, m = 19968, n = 256;
    std::vector<block_tq1_g> w(m*k/256);
    std::vector<float> x(n*k), y(m*n);
    std::vector<half> xh(n*k);
    std::mt19937 rnd(42);
    for (auto & b : w) {
        for (auto & q : b.qs) q = rnd();
        for (auto & q : b.qh) q = rnd();
        for (auto & g : b.g) g = rnd();
        for (auto & s : b.s) s = rnd();
    }
    for (int i=0; i<n*k; ++i) xh[i] = __float2half(x[i] = int(rnd()%2001 - 1000)/1000.f);
    block_tq1_g * dw;
    half * dxh;
    float * dx, * dy;
    CU(cudaMalloc(&dw,w.size()*58));
    CU(cudaMalloc(&dx,x.size()*4));
    CU(cudaMalloc(&dxh,x.size()*2));
    CU(cudaMalloc(&dy,y.size()*4));
    CU(cudaMemcpy(dw,w.data(),w.size()*58,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dxh,xh.data(),x.size()*2,cudaMemcpyHostToDevice));
    cudaEvent_t a,b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    bool ok = true;
    auto run = [&](int cols, int threads, auto fn) {
        CU(cudaMemset(dy,0xff,y.size()*4));
        fn();
        CU(cudaEventRecord(a));
        int reps = cols == 1 ? 80 : 8;
        for (int i=0;i<reps;++i) fn();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms;
        CU(cudaEventElapsedTime(&ms,a,b));
        CU(cudaMemcpy(y.data(),dy,m*cols*4,cudaMemcpyDeviceToHost));
        double err=0, norm=0;
        for (int i=0;i<128;++i) {
            const int row=(i*1019)%m, col=(i*73+cols-1)%cols;
            double sum=0;
            for (int j=0;j<k;++j) sum+=double(decode(w[(row*k+j)/256],j%256))*x[col*k+j];
            const double diff=sum-y[col*m+row];
            err+=diff*diff; norm+=sum*sum;
        }
        double rel=sqrt(err/norm);
        printf("n=%d threads=%d us=%.1f normalized_RMSE=%.3g\n",cols,threads,1000*ms/reps,rel);
        ok &= rel < (cols==1 ? 1e-5 : 1e-3);
    };
    for (int rep=0;rep<2;++rep) {
#define MV(T) run(1,T,[&]{tq1_g_mv<T><<<m,T>>>(dw,dx,dy,k/256);})
        MV(32); MV(64); MV(128); MV(256);
#define MM(W,N,T) run(N,32*W,[&]{tq1_g_mm<W,T><<<dim3(m/(16*T),((N)+16*W-1)/(16*W)),32*W>>>(dw,dxh,dy,k/256,m,N);})
        for (int tiles : {1,2,4}) {
            printf("tiles=%d\n",tiles);
#define CASE(T) if (tiles==T) {MM(8,17,T); MM(8,64,T); MM(8,128,T); MM(16,256,T);}
            CASE(1); CASE(2); CASE(4);
        }
    }
    return !ok;
}

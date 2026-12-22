// Exercise the actual GPU filter, RNG, tree positions and graph replay.
// Build with the same nvcc flags as the engine, linking only this file.
#include "../cuda/sampling.cu"
#include <cassert>
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

#define CHECK(x) do { auto err = (x); if (err != cudaSuccess) { \
    fprintf(stderr, "line %d %s\n",__LINE__,cudaGetErrorString((cudaError_t)err)); return 1; } } while (0)

static double reference_draw(uint64_t seed, int offset) {
    uint64_t x = seed + 0x9e3779b97f4a7c15ULL * (offset + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return double(x >> 11) * 0x1.0p-53;
}

int main() {
    constexpr int vocab=202048, stride=202112, rows=64, width=16;
    constexpr float scale=0.1961161345243454f, cap=20.f;
    size_t bytes=glimmer_sampling_bytes(stride);
    printf("scratch %zu bytes\n",bytes);
    void *tmp;
    __nv_bfloat16 *logits;
    Sampling *params;
    int *pos,*out;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaMalloc(&tmp,bytes));
    CHECK(cudaMalloc(&logits,rows*stride*2));
    CHECK(cudaMalloc(&params,rows*sizeof(Sampling)));
    CHECK(cudaMalloc(&pos,rows*4));
    CHECK(cudaMalloc(&out,rows*4));
    int positions[rows],result[rows];
    std::vector<__nv_bfloat16> x(rows*stride, __float2bfloat16(-400.f));
    for (int r=0;r<rows;++r) {
        // Poison padding. Mix equal scores, tile boundaries, and the last valid id.
        x[r*stride+vocab] = __float2bfloat16(200.f);
        for (int i=0;i<128;++i)
            x[r*stride+vocab-1-i*1499] = __float2bfloat16(10.f-i/3);
        int d=r%width;
        positions[r]=answer_tree::encode(100+d,100+d/2);
    }
    CHECK(cudaMemcpy(logits,x.data(),x.size()*2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(pos,positions,sizeof(positions),cudaMemcpyHostToDevice));
    // Compare both captured kernels against the same reference. Wide
    // top-k stays on the full path. Greedy lanes can carry any k.
    int cases=0;
    for (int tiled : {0, 1}) {
        Sampling ps[4]={{1,1,.95,64,0,100,0},{22,0,1,64,0,100,0},
                        {12,1,1,vocab,0,100,0},{17,2,.9,8,.55,100,0}};
        ps[1].top_k = vocab;
        ps[2].top_k = tiled ? 64 : vocab;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        CHECK(glimmer_sample(logits,out,rows,vocab,stride,scale,cap,params,pos,width,tiled,tmp,bytes,stream));
        CHECK(cudaStreamEndCapture(stream,&graph));
        CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        for (int t=0;t<12;++t) {
            for(auto &p:ps)p.seed+=391;
            if (t==6) {ps[0].top_k=3; ps[2].top_k=tiled?63:93; ps[2].top_p=.37; ps[3].temperature=.2;}
            CHECK(cudaMemsetAsync(out,0xff,rows*4,stream));
            CHECK(cudaMemcpyAsync(params,ps,sizeof(ps),cudaMemcpyHostToDevice,stream));
            CHECK(cudaGraphLaunch(exec,stream));
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy(result,out,sizeof(result),cudaMemcpyDeviceToHost));
            for (int r=0;r<rows;r++) {
                const auto p=ps[r/width];
                if (!p.temperature) {assert(result[r]==-1);continue;}
                std::vector<int> ids;
                for (int i=0;i<128;++i)ids.push_back(vocab-1-i*1499);
                auto value=[&](int i){return cap*tanhf(scale*__bfloat162float(x[r*stride+i])/cap);};
                std::sort(ids.begin(),ids.end(),[&](int a,int b){
                    return value(a)==value(b) ? a<b : value(a)>value(b);
                });
                double total=0;
                std::vector<double> cdf;
                for(int j=0;j<std::min(128,p.top_k);j++) {
                    double w=exp(double(value(ids[j])-value(ids[0]))/p.temperature);
                    if(w < p.min_p)break;
                    cdf.push_back(total+=w);
                }
                double kept=*std::lower_bound(cdf.begin(),cdf.end(),total*p.top_p);
                double q=reference_draw(p.seed,1+(r%width)/2)*kept;
                int expected=ids[std::upper_bound(cdf.begin(),cdf.end(),q)-cdf.begin()];
                if(result[r]!=expected) {
                    fprintf(stderr,"seed %llu row %d expected %d got %d\n",(unsigned long long)p.seed,r,expected,result[r]);
                    return 1;
                }
                ++cases;
            }
        }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
    printf("%d draws matched CPU and 384 greedy rows preserved\n",cases);
}

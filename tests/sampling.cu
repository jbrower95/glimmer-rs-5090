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
    // Compare every retained ID with a stable CPU sort. Exercise ordinary
    // and dense tiles, ties, the final partial tile and many winners that
    // would collide in a thread-local shortlist.
    {
        constexpr int tiles = (vocab + tile_size - 1) / tile_size;
        constexpr int partial = tiles * 64;
        int *draft_ids;
        float *draft_scores;
        CHECK(cudaMalloc(&draft_ids, rows*16*sizeof(int)));
        CHECK(cudaMalloc(&draft_scores, rows*16*sizeof(float)));
        std::vector<int> draft(rows*16), target(rows*64), order(vocab);
        std::vector<float> scores(rows*16);
        for (int r=0; r<rows; ++r) {
            for (int j=0; j<vocab; ++j) {
                unsigned h=(j+r*stride)*0x9e3779b9u;
                h=(h^(h>>16))*0x7feb352du;
                float s=float(int(h>>16)-32768)/512;
                if (r%4==1) s=1.f;
                if (r%4==2) s=(j%4096==0)?128.f:s;
                if (r%4==3 && j>=vocab-80) s=100.f;
                x[r*stride+j]=__float2bfloat16(s);
            }
            x[r*stride+vocab]=__float2bfloat16(1000.f);
        }
        CHECK(cudaMemcpy(logits,x.data(),x.size()*2,cudaMemcpyHostToDevice));
        CHECK(glimmer_draft_select(logits,draft_ids,draft_scores,rows,vocab,stride,tmp,bytes,stream));
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(draft.data(),draft_ids,draft.size()*4,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(scores.data(),draft_scores,scores.size()*4,cudaMemcpyDeviceToHost));
        auto *keys=static_cast<__nv_bfloat16*>(tmp);
        auto *top=keys+rows*partial;
        auto *ix=reinterpret_cast<int*>(top+rows*64);
        auto *ids=ix+rows*partial;
        tile_candidates<64><<<dim3(tiles,rows),256,0,stream>>>(logits,stride,vocab,keys,ix);
        select64<true><<<dim3(1,rows),256,0,stream>>>(keys,ix,partial,partial,top,ids);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(target.data(),ids,target.size()*4,cudaMemcpyDeviceToHost));
        for (int r=0;r<rows;++r) {
            for(int j=0;j<vocab;++j) order[j]=j;
            auto score_at=[&](int j){return __bfloat162float(x[r*stride+j]);};
            std::partial_sort(order.begin(),order.begin()+64,order.end(),[&](int a,int b){
                return score_at(a)==score_at(b) ? a<b : score_at(a)>score_at(b);
            });
            for(int i=0;i<64;i++) {
                assert(target[64*r+i]==order[i]);
                if(i<16 && r%16!=0) {
                    assert(draft[r*16+i]==order[i]);
                    assert(scores[r*16+i]==score_at(order[i]));
                }
            }
        }
        CHECK(cudaFree(draft_ids));
        CHECK(cudaFree(draft_scores));
        std::fill(x.begin(),x.end(),__float2bfloat16(-400.f));
        puts("4096 target and 960 draft ranks matched CPU");
    }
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

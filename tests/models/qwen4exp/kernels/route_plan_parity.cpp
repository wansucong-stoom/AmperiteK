// tests/models/qwen4exp/kernels/route_plan_parity.cpp - native_router_plan against native_router_multi + resident_plan.
//
//     build/route_plan_parity
//
// Random logits for windows of 1..kVerifyMaxT tokens (at most kRoutePlanMax entries) at 256 experts top 8 and 512 top 10, every expert resident in a
// random slot (and one window in five with an expert missing): the ids, the weights, the plan and the error word must
// equal the two-launch path's bit for bit.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_plan_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int MAXT = kVerifyMaxT, MAXE = 512, MAXK = 10;
    const long long capx = (long long) MAXT * MAXK;
    const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
    std::mt19937 rng(20261204);
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_l, *d_w0, *d_w1;
    int32_t *d_i0, *d_i1, *d_p0, *d_p1, *d_res;
    uint32_t *d_e0, *d_e1;
    cudaMalloc(&d_l, MAXT * MAXE * 4);
    cudaMalloc(&d_w0, MAXT * MAXK * 4);
    cudaMalloc(&d_w1, MAXT * MAXK * 4);
    cudaMalloc(&d_i0, MAXT * MAXK * 4);
    cudaMalloc(&d_i1, MAXT * MAXK * 4);
    cudaMalloc(&d_p0, plan_words * 4);
    cudaMalloc(&d_p1, plan_words * 4);
    cudaMalloc(&d_res, MAXE * 4);
    cudaMalloc(&d_e0, 4);
    cudaMalloc(&d_e1, 4);
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
    long bad = 0, windows = 0;
    double max_abs = 0, max_rel = 0;
    uint64_t hash = 1469598103934665603ull;
    for (int it = 0; it < 2000; ++it) {
        const bool big = it % 2 == 1;
        const int NE = big ? 512 : 256, K = big ? 10 : 8;
        // the router's plan is one block's: a window of n_tok rows carries n_tok * K entries, at most kRoutePlanMax, so the
        // widest window at K = 10 is shorter than at K = 8
        const int nt = 1 + (int) (rng() % std::min(MAXT, kRoutePlanMax / K));
        std::vector<float> lg((size_t) nt * NE);
        std::normal_distribution<float> nrm(0.0f, 2.0f);
        for (auto& x : lg) x = nrm(rng);
        if (it < 8) {
            for (int t = 0; t < nt; ++t) {
                float* row = lg.data() + t * NE;
                if (it < 2) std::fill_n(row, NE, 1.f);
                else if (it < 4) for (int j = 0; j < K; ++j) row[(t + j * 32) % NE] = 12.f - j * .25f;
                else if (it < 6) std::fill_n(row, K + 2, 12.f);
                else for (int j = 0; j < K + 1; ++j) row[j] = 12.f - j * 1.e-5f;
            }
        }
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        if (it % 5 == 0) res[rng() % NE] = -1;
        cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_p0, 0x5a, plan_words * 4);
        cudaMemset(d_p1, 0x5a, plan_words * 4);
        cudaMemset(d_e0, 0, 4);
        cudaMemset(d_e1, 0, 4);
        native_router_multi(d_l, d_i0, d_w0, nt, NE, K, s, true);
        resident_plan(d_i0, nt * K, K, d_res, NE, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);
        ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
        pa.plan_err = d_e1;
        native_router_plan(d_l, d_i1, d_w1, nt, NE, K, true, pa, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error\n"); return 1; }
        std::vector<int32_t> i0(nt * K), i1(nt * K), p0(plan_words), p1(plan_words);
        std::vector<float> w0(nt * K), w1(nt * K);
        uint32_t e0 = 0, e1 = 0;
        cudaMemcpy(i0.data(), d_i0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(i1.data(), d_i1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w0.data(), d_w0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), d_w1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p0.data(), d_p0, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p1.data(), d_p1, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e0, d_e0, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e1, d_e1, 4, cudaMemcpyDeviceToHost);
        ++windows;
        bad += i0 != i1 || std::memcmp(w0.data(), w1.data(), w0.size() * 4) != 0 || p0 != p1 || e0 != e1;
        for (size_t j = 0; j < w0.size(); ++j) {
            uint32_t u;
            std::memcpy(&u, &w0[j], 4);
            hash = ((hash ^ (uint32_t) i0[j]) * 1099511628211ull ^ u) * 1099511628211ull;
        }
        if (it < 100) {
            const float* row = lg.data() + (nt - 1) * NE;
            std::vector<int> order(NE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] > row[b];
            });
            double sum = 0;
            for (int j = 0; j < K; ++j) sum += std::exp((double) row[order[j]] - row[order[0]]);
            for (int j = 0; j < K; ++j) {
                const int p = (nt - 1) * K + j;
                const double ref = std::exp((double) row[order[j]] - row[order[0]]) / sum;
                const double diff = std::fabs(ref - w0[p]);
                bad += i0[p] != order[j] || !(diff <= 1.e-5 * ref);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / ref);
            }
            native_router_multi(d_l + (nt - 1) * NE, d_i1, d_w1, 1, NE, K, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) return 1;
            cudaMemcpy(i1.data(), d_i1, K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(w1.data(), d_w1, K * 4, cudaMemcpyDeviceToHost);
            bad += std::memcmp(w0.data() + (nt - 1) * K, w1.data(), K * 4) != 0 ||
                   std::memcmp(i0.data() + (nt - 1) * K, i1.data(), K * 4) != 0;
        }
    }
    std::printf("router vs double: max abs %.3e rel %.3e, hash %016llx\n", max_abs, max_rel, (unsigned long long) hash);
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    for (int n : {1, 2, 4, 8}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return 1;
        for (int i = 0; i < 128; ++i) native_router_multi(d_l, d_i0, d_w0, n, 256, 8, s);
        if (cudaStreamEndCapture(s, &graph) != cudaSuccess || cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) return 1;
        std::vector<float> times;
        for (int i = -5; i < 31; ++i) {
            float ms = 0;
            cudaEventRecord(start, s);
            if (cudaGraphLaunch(exec, s) != cudaSuccess) return 1;
            cudaEventRecord(end, s);
            if (cudaEventSynchronize(end) != cudaSuccess || cudaEventElapsedTime(&ms, start, end) != cudaSuccess) return 1;
            if (i >= 0) times.push_back(1000.f * ms / 128);
        }
        std::sort(times.begin(), times.end());
        const double us = times[times.size() / 2];
        std::printf("router 256/8 T %d graph %.3f us, %.2f GB/s\n", n, us, n * (256 + 16) * 4 / us / 1000);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    std::printf("route_plan_parity: %ld windows, %ld mismatches\n", windows, bad);
    return bad == 0 ? 0 : 1;
}

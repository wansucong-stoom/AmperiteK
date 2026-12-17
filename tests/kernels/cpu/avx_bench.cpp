// tests/kernels/cpu/avx_bench.cpp - the CPU expert kernels on each instruction set side by side, at the decode geometry.
//
//     build/avx_bench [tokens] [threads] [experts] [reps] [--a3b [pack]]
//
// Each line is one kernel on one instruction set: weight bytes read per second with the worker threads each taking
// a slice of the rows of every expert in a working set far larger than the caches (DRAM-bound), and with one
// thread on one cache-resident expert (compute ceiling).  The last line is one NVFP4 expert through the expert pool
// (the decode CPU tier's path): cold, the pool's idle read of it, and the expert computed after that read.  Calls go straight to each set's kernels, so the CPU can
// time the set it does not dispatch to.  Weights are random bytes with a valid scale field.
#include "basalt/ggml/ggml.h"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx512.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

int NH = 2560, NFF = 640;
int NT = 4;

struct Op {
    const char* name;
    const char* isa;
    size_t bytes;        // weight bytes one call reads over its whole row range
    int rows;            // rows split across the threads
    std::function<void(const uint8_t* blob, int r0, int r1, int tid)> run;
    size_t stride;       // distance between experts in memory
};

// Random weight bytes; the scale field at the start of each block is a small valid half (or NVFP4 exponent).
void fill(std::vector<uint8_t>& v, int type, size_t blk, uint64_t seed) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) { uint64_t r = rng(); std::memcpy(v.data() + i, &r, 8); }
    for (size_t b = 0; b + blk <= v.size(); b += blk) {
        if (type == 40) { for (int k = 0; k < 4; ++k) v[b + k] = 0x30 + (v[b + k] & 7); }
        else { const uint16_t d = 0x2800 + (v[b] & 0xff); std::memcpy(&v[b], &d, 2); if (type == 12) { const uint16_t dm = 0x2400 + (v[b + 3] & 0xff); std::memcpy(&v[b + 2], &dm, 2); } }
    }
}

struct Acts {
    std::vector<std::vector<uint8_t>> q8k, q8k_h, q80, q80_h;
    std::vector<cpu::ActQ> q21, q21_h;
    std::vector<std::vector<float>> x, h;
};

double run_mt(const Op& op, std::vector<uint8_t*>& blobs, int threads, int reps) {
    std::atomic<int> ready{0}, go{0};
    const int per = (op.rows + threads - 1) / threads;
    std::vector<std::thread> th;
    std::vector<double> secs(threads);
    for (int t = 0; t < threads; ++t) th.emplace_back([&, t] {
        const int r0 = t * per, r1 = std::min(op.rows, r0 + per);
        ready.fetch_add(1);
        while (!go.load()) {}
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < reps; ++rep)
            for (uint8_t* b : blobs) op.run(b, r0, r1, t);
        secs[t] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
    while (ready.load() < threads) {}
    go.store(1);
    for (auto& x : th) x.join();
    double mx = 0;
    for (double s : secs) mx = std::max(mx, s);
    return (double) op.bytes * blobs.size() * reps / mx / 1e9;
}

double run_1t(const Op& op, uint8_t* blob, int reps) {
    for (int i = 0; i < 3; ++i) op.run(blob, 0, op.rows, 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; ++rep) op.run(blob, 0, op.rows, 0);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (double) op.bytes * reps / s / 1e9;
}

// Read the whole working set before timing. Each pass uses every expert once, in the same shuffled order.
int resident_pool(const char* pack, int workers, int count, int reps, const std::vector<std::vector<float>>& xs) {
    using Clock = std::chrono::steady_clock;
    basalt::core::ModelFile model;
    std::string err;
    std::vector<uint8_t> text;
    if (!model.open(pack, err) || !model.read("experts.layout", text, err) ||
        !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 40, 256, err, NH, NFF)) {
        std::printf("cannot read expert geometry: %s\n", err.c_str());
        return 1;
    }
    const auto& layout = cpu::expert_layout();
    if (layout.n_expert != 256) return 1;
    const auto& fmt = layout.fmt.front();
    for (int l = 0; l < 40; ++l)
        if (layout.has_per_expert(l) || layout.gu_type(l, 0) != 40 || layout.d_type(l, 0) != 40 ||
            layout.up_type(l, 0) != 40 || layout.blob_bytes(l) != fmt.bytes ||
            layout.layer_offset(l) != l * 256 * fmt.bytes) return 1;
    const auto range = model.range("experts");
    const size_t stride = (fmt.bytes + 4095) & ~size_t(4095);
    const size_t bytes = stride * count;
    if (range.bytes != 10240 * fmt.bytes || count > 10240 || count % 4 || NT < 2) return 1;
    if (basalt::platform::process_memory().avail_mib < (bytes >> 20) + 1024) {
        std::printf("insufficient RAM for resident working set\n");
        return 1;
    }
    std::unique_ptr<void, decltype(&basalt::platform::free_aligned)> arena(
        basalt::platform::alloc_aligned(bytes, 4096), basalt::platform::free_aligned);
    if (!arena) return 1;
    auto* base = (uint8_t*) arena.get();
    for (int i = 0; i < count; i += 64) {
        const int n = std::min(count - i, 64);
        auto* dst = base + i * stride;
        if (!basalt::core::read_range_at(range, i * fmt.bytes, dst, n * fmt.bytes, err)) {
            std::printf("expert read failed: %s\n", err.c_str());
            return 1;
        }
        for (int j = n - 1; j > 0; --j) std::memmove(dst + j * stride, dst + j * fmt.bytes, fmt.bytes);
    }
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(order.begin(), order.end(), rng);
    cpu::ExpertPool pool(workers);
    std::vector<std::vector<uint8_t>> acts(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
    for (int t = 0; t < NT; ++t) cpu::native_quant_act(fmt, xs[t].data(), acts[t].data());
    cpu::ExpertJobMulti jobs[4]{};
    std::vector<float> out(4 * NT * NH + 16);
    float* y = (float*) (((uintptr_t) out.data() + 63) & ~uintptr_t(63));
    for (int j = 0; j < 4; ++j) {
        jobs[j].blob = base + order[j] * stride;
        jobs[j].nt = NT;
        for (int t = 0; t < NT; ++t) {
            jobs[j].nact[t] = acts[t].data();
            jobs[j].out[t] = y + (j * NT + t) * NH;
        }
    }
    for (int i = 0; i < 32; ++i) pool.run_split_multi_native(fmt, jobs, 4);
    std::printf("resident arena %zu bytes, stride %zu, %d experts\n", bytes, stride, count);
    for (int pass = 0; pass < reps; ++pass) {
        for (int batch : {1, 2, 4}) {
            std::vector<double> us(count / batch);
            for (int j = 0; j < batch; ++j) jobs[j].nt = batch == 2 ? NT : 1;
            uint64_t hash = 14695981039346656037ull;
            const auto before = basalt::platform::process_memory();
            for (int i = 0; i < count; i += batch) {
                for (int j = 0; j < batch; ++j) jobs[j].blob = base + order[i + j] * stride;
                const auto t0 = Clock::now();
                pool.run_split_multi_native(fmt, jobs, batch);
                us[i / batch] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                if (pass == 0) {
                    for (int j = 0; j < batch; ++j)
                        for (int t = 0; t < jobs[j].nt; ++t)
                            for (int r = 0; r < NH; ++r) {
                                const float v = jobs[j].out[t][r];
                                if (!std::isfinite(v)) return 1;
                                uint32_t bits;
                                std::memcpy(&bits, &v, sizeof(bits));
                                hash = (hash ^ bits) * 1099511628211ull;
                            }
                }
            }
            const auto after = basalt::platform::process_memory();
            std::sort(us.begin(), us.end());
            const double mean = std::accumulate(us.begin(), us.end(), 0.0) / us.size();
            std::printf("pass %d jobs %d T %d median %.2f p95 %.2f mean %.2f us %.2f GB/s RSS %llu/%llu MiB faults %llu",
                        pass, batch, jobs[0].nt, us[us.size()/2], us[us.size()*95/100], mean,
                        batch * fmt.bytes / (mean * 1e3), before.rss_mib, after.rss_mib, after.faults - before.faults);
            if (!pass) std::printf(" hash %016llx", (unsigned long long) hash);
            std::printf("\n");
            if (std::min(before.rss_mib, after.rss_mib) < (bytes >> 20)) return 1;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1) NT = std::atoi(argv[1]);
    const int threads = argc > 2 ? std::atoi(argv[2]) : 14;
    const int E = argc > 3 ? std::atoi(argv[3]) : 96;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 3;
    const bool a3b = argc > 5 && std::strcmp(argv[5], "--a3b") == 0;
    if (NT < 1 || NT > 8 || threads <= 0 || E <= 0 || reps <= 0) return 1;
    if (a3b) { NH = 2048; NFF = 512; }
    std::printf("avx_bench: %s, %d tokens, %d threads, %d experts per pass, %d passes (weight bytes read / s)\n",
                cpu::cpu_name().c_str(), NT, threads, E, reps);

    // activations (shared by the ops)
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto* tq8k = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K);
    const auto* tq80 = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_0);
    std::vector<std::vector<float>> xs(NT, std::vector<float>(NH)), hs(NT, std::vector<float>(NFF));
    std::vector<std::vector<uint8_t>> a_k(NT), a_0(NT), h_0(NT);
    std::vector<cpu::ActQ> a_1(NT), h_1(NT);
    const void *pk[8], *p0[8], *ph0[8];
    const cpu::ActQ* ph1[8];
    for (int t = 0; t < NT; ++t) {
        for (auto& v : xs[t]) v = nd(rng);
        for (auto& v : hs[t]) v = nd(rng);
        a_k[t].resize(ggml_row_size(GGML_TYPE_Q8_K, NH));
        a_0[t].resize(ggml_row_size(GGML_TYPE_Q8_0, NH));
        h_0[t].resize(ggml_row_size(GGML_TYPE_Q8_0, NFF));
        tq8k->from_float(xs[t].data(), a_k[t].data(), NH);
        tq80->from_float(xs[t].data(), a_0[t].data(), NH);
        tq80->from_float(hs[t].data(), h_0[t].data(), NFF);
        cpu::act_quant_q8_1_avx2(xs[t].data(), NH, a_1[t]);
        cpu::act_quant_q8_1_avx2(hs[t].data(), NFF, h_1[t]);
        pk[t] = a_k[t].data(); p0[t] = a_0[t].data(); ph0[t] = h_0[t].data(); ph1[t] = &h_1[t];
    }
    if (a3b && argc > 6) return resident_pool(argv[6], threads, E, reps, xs);
    std::vector<std::vector<float>> ffv(NT, std::vector<float>(NFF)), outv(NT, std::vector<float>(NH));
    // per-thread outputs: each thread writes its own rows, so sharing the arrays is safe
    float* ff[8]; float* out[8];
    for (int t = 0; t < NT; ++t) { ff[t] = ffv[t].data(); out[t] = outv[t].data(); }

    std::vector<Op> ops;
    auto gu_row = [](int type) { return ggml_row_size((ggml_type) type, NH); };
    auto d_row = [](int type) { return ggml_row_size((ggml_type) type, NFF); };
    struct Gu { int type; const char* name; };
    // gate/up: i-quants on both sets
    for (Gu g : {Gu{18, "IQ3_XXS gate/up"}, Gu{21, "IQ3_S gate/up"}, Gu{16, "IQ2_XXS gate/up"}, Gu{17, "IQ2_XS gate/up"}, Gu{22, "IQ2_S gate/up"}}) {
        const size_t row = gu_row(g.type), up = row * NFF, bytes = 2 * up;
        const int type = g.type;
        ops.push_back({g.name, "avx512", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::iq512_gu_rows(type, b, row, up, NH, pk, NT, ff, r0, r1); }, bytes});
        ops.push_back({g.name, "avx2", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::iq256_gu_rows(type, b, row, up, NH, pk, NT, ff, r0, r1); }, bytes});
    }
    {   // Q4_K gate/up: AVX-512 CPUs run ggml's dot per token; AVX2 CPUs the multi-token kernel
        const size_t row = gu_row(12), up = row * NFF, bytes = 2 * up;
        auto tr = [&](const ggml_type_traits_cpu* t) {
            return [=](const uint8_t* b, int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) for (int k = 0; k < NT; ++k) { float g, u; t->vec_dot(NH, &g, 0, b + r * row, 0, pk[k], 0, 1); t->vec_dot(NH, &u, 0, b + up + r * row, 0, pk[k], 0, 1); ff[k][r] = g * u; } };
        };
        ops.push_back({"Q4_K gate/up", "avx512", bytes, NFF, tr(ggml_get_type_traits_cpu_avx512(GGML_TYPE_Q4_K)), bytes});
        ops.push_back({"Q4_K gate/up", "avx2", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::kq256_gu_rows(12, b, row, up, NH, pk, NT, ff, r0, r1); }, bytes});
    }
    {   // NVFP4 gate/up and down
        const size_t row = gu_row(40), up = row * NFF, bytes = 2 * up, drow = d_row(40), dbytes = drow * NH;
        auto tr = [&](const ggml_type_traits_cpu* t) {
            return [=](const uint8_t* b, int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) for (int k = 0; k < NT; ++k) { float g, u; t->vec_dot(NH, &g, 0, b + r * row, 0, p0[k], 0, 1); t->vec_dot(NH, &u, 0, b + up + r * row, 0, p0[k], 0, 1); ff[k][r] = g * u; } };
        };
        auto trd = [&](const ggml_type_traits_cpu* t) {
            return [=](const uint8_t* b, int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) for (int k = 0; k < NT; ++k) t->vec_dot(NFF, &out[k][r], 0, b + r * drow, 0, ph0[k], 0, 1); };
        };
        ops.push_back({"NVFP4 gate/up", "avx512", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_512_gu_rows(b, row, up, NH, 1.f, 1.f, {}, p0, NT, ff, r0, r1); }, bytes});
        ops.push_back({"NVFP4 gate/up", "avx2", bytes, NFF, tr(ggml_get_type_traits_cpu_avx2(GGML_TYPE_NVFP4)), bytes});
        ops.push_back({"NVFP4 gate/up", "avx2 mt", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_256_gu_rows_base(b, row, up, NH, 1.f, 1.f, {}, p0, NT, ff, r0, r1); }, bytes});
        if (cpu::cpu_avxvnni_ok())
            ops.push_back({"NVFP4 gate/up", "vnni mt", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_256_gu_rows_dpbusd(b, row, up, NH, 1.f, 1.f, {}, p0, NT, ff, r0, r1); }, bytes});
        if (cpu::cpu_avxvnni_int8_ok())
            ops.push_back({"NVFP4 gate/up", "vnni8 mt", bytes, NFF, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_256_gu_rows_vnni(b, row, up, NH, 1.f, 1.f, {}, p0, NT, ff, r0, r1); }, bytes});
        ops.push_back({"NVFP4 down", "avx2 mt", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_256_down_rows_base(b, drow, NFF, 1.f, ph0, NT, out, r0, r1); }, dbytes});
        if (cpu::cpu_avxvnni_ok())
            ops.push_back({"NVFP4 down", "vnni mt", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_256_down_rows_dpbusd(b, drow, NFF, 1.f, ph0, NT, out, r0, r1); }, dbytes});
        if (cpu::cpu_avxvnni_int8_ok())
            ops.push_back({"NVFP4 down", "vnni8 mt", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_256_down_rows_vnni(b, drow, NFF, 1.f, ph0, NT, out, r0, r1); }, dbytes});
        ops.push_back({"NVFP4 down", "avx512", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::nvfp4_512_down_rows(b, drow, NFF, 1.f, ph0, NT, out, r0, r1); }, dbytes});
        ops.push_back({"NVFP4 down", "avx2", dbytes, NH, trd(ggml_get_type_traits_cpu_avx2(GGML_TYPE_NVFP4)), dbytes});
    }
    {   // IQ4_NL down: ggml's dot per token on AVX-512 CPUs, the multi-token kernel on AVX2 CPUs
        const size_t drow = d_row(20), dbytes = drow * NH;
        const auto* t = ggml_get_type_traits_cpu_avx512(GGML_TYPE_IQ4_NL);
        ops.push_back({"IQ4_NL down", "avx512", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) for (int k = 0; k < NT; ++k) t->vec_dot(NFF, &out[k][r], 0, b + r * drow, 0, ph0[k], 0, 1); }, dbytes});
        ops.push_back({"IQ4_NL down", "avx2", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::iq4nl256_down_rows(b, drow, NFF, ph0, NT, out, r0, r1); }, dbytes});
    }
    {   // Q2_0 down
        const size_t drow = d_row(42), dbytes = drow * NH;
        ops.push_back({"Q2_0 down", "avx512", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::q2_0_gguf_rows_multi(b, drow, NFF / 64, ph1, NT, out, r0, r1); }, dbytes});
        ops.push_back({"Q2_0 down", "avx2", dbytes, NH, [=](const uint8_t* b, int r0, int r1, int) { cpu::q2_0_gguf_rows_multi_avx2(b, drow, NFF / 64, ph1, NT, out, r0, r1); }, dbytes});
    }

    // a CPU without AVX-512 times only the sets it can run
    const bool avx512 = cpu::cpu_avx512_ok();
    if (!avx512) {
        ops.erase(std::remove_if(ops.begin(), ops.end(), [](const Op& op) { return std::string(op.isa) == "avx512"; }),
                  ops.end());
        std::printf("no AVX-512 on this CPU: its rows are left out\n");
    }

    if (!a3b) {   // activation quantizers, one token: us per call
        auto time_us = [&](const std::function<void()>& f) {
            for (int i = 0; i < 2000; ++i) f();
            const auto t0 = std::chrono::steady_clock::now();
            const int R = 50000;
            for (int i = 0; i < R; ++i) f();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
        };
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_K, NH));
        auto time_512 = [&](const std::function<void()>& f) { return avx512 ? time_us(f) : NAN; };
        std::printf("q8_K quantize 2560   ggml scalar %.2f us   avx2 %.2f us   avx512 %.2f us\n",
                    time_us([&] { tq8k->from_float(xs[0].data(), q.data(), NH); }),
                    time_us([&] { cpu::quantize_q8_K_avx2(xs[0].data(), q.data(), NH); }),
                    time_512([&] { cpu::quantize_q8_K_avx512(xs[0].data(), q.data(), NH); }));
        std::vector<uint8_t> q0(ggml_row_size(GGML_TYPE_Q8_0, NH));
        std::printf("q8_0 quantize 2560   ggml avx2 %.2f us   ggml avx512 %.2f us\n",
                    time_us([&] { tq80->from_float(xs[0].data(), q0.data(), NH); }),
                    time_512([&] { ggml_get_type_traits_cpu_avx512(GGML_TYPE_Q8_0)->from_float(xs[0].data(), q0.data(), NH); }));
        cpu::ActQ aq;
        std::printf("q8_1 quantize  640   avx2 %.2f us   avx512 %.2f us\n",
                    time_us([&] { cpu::act_quant_q8_1_avx2(hs[0].data(), NFF, aq); }),
                    time_512([&] { cpu::act_quant_q8_1(hs[0].data(), NFF, aq); }));
    }

    std::vector<uint8_t> proto;
    for (const Op& op : ops) {
        if (a3b && std::strncmp(op.name, "NVFP4", 5) != 0) continue;
        int type = 0;
        const std::string n = op.name;
        size_t blk = 0;
        if (n.rfind("IQ3_XXS", 0) == 0) type = 18; else if (n.rfind("IQ3_S", 0) == 0) type = 21; else if (n.rfind("IQ2_XXS", 0) == 0) type = 16;
        else if (n.rfind("IQ2_XS", 0) == 0) type = 17; else if (n.rfind("IQ2_S", 0) == 0) type = 22; else if (n.rfind("Q4_K", 0) == 0) type = 12;
        else if (n.rfind("NVFP4", 0) == 0) type = 40; else if (n.rfind("IQ4_NL", 0) == 0) type = 20; else if (n.rfind("Q2_0", 0) == 0) type = 42;
        blk = ggml_type_size((ggml_type) type);
        const size_t stride = (op.bytes + 63) & ~size_t(63);
        std::vector<uint8_t> mem(stride * E + 64);
        uint8_t* base = (uint8_t*) (((uintptr_t) mem.data() + 63) & ~uintptr_t(63));
        std::vector<uint8_t> one(op.bytes);
        fill(one, type, blk, 1234);
        // rows begin on block boundaries; the fill's block grid matches since row sizes are whole blocks
        std::vector<uint8_t*> blobs;
        for (int e = 0; e < E; ++e) { std::memcpy(base + stride * e, one.data(), op.bytes); blobs.push_back(base + stride * e); }
        double bw = 0;   // best of three: another process's burst only slows a trial
        for (int trial = 0; trial < 3; ++trial) bw = std::max(bw, run_mt(op, blobs, threads, reps));
        double c1 = 0;
        for (int trial = 0; trial < 3; ++trial) c1 = std::max(c1, run_1t(op, blobs[0], 30));
        const double mt_us = (double) op.bytes / bw / 1e3;
        const double c1_us = (double) op.bytes / c1 / 1e3;
        std::printf("%-18s %-8s %6.1f GB/s (%5.1f us/call) on %d threads   %5.1f GB/s (%6.1f us/call) on 1 thread in cache\n",
                    op.name, op.isa, bw, mt_us, threads, c1, c1_us);
    }

    {   // one NVFP4 expert through the expert pool: cold, its idle read (the warm-up's), and computed after the read
        cpu::NativeFmt f;
        std::string ferr;
        if (!cpu::native_fmt(40, 40, NH, NFF, f, ferr)) { std::printf("NVFP4 expert via the pool: %s\n", ferr.c_str()); return 0; }
        const size_t stride = (f.bytes + 4095) & ~size_t(4095);
        const int NB = 192;   // each pick is a different expert, far past the caches
        std::vector<uint8_t> mem(stride * NB + 4096);
        uint8_t* base = (uint8_t*) (((uintptr_t) mem.data() + 4095) & ~uintptr_t(4095));
        std::vector<uint8_t> one(f.bytes);
        fill(one, 40, ggml_type_size(GGML_TYPE_NVFP4), 99);
        const float tail[4] = {1.f, 1.f, 1.f, 0.f};
        std::memcpy(one.data() + f.bytes - sizeof tail, tail, sizeof tail);
        for (int e = 0; e < NB; ++e) std::memcpy(base + stride * e, one.data(), f.bytes);
        std::vector<std::vector<uint8_t>> nact(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
        cpu::ExpertJobMulti job;
        job.nt = NT;
        for (int t = 0; t < NT; ++t) {
            cpu::native_quant_act(f, xs[t].data(), nact[t].data());
            job.nact[t] = nact[t].data();
            job.out[t] = out[t];
        }
        struct Read {
            const uint8_t* blob = nullptr;
            size_t bytes = 0, down_off = 0;
            std::atomic<int> done{0};
            std::atomic<uint64_t> sink{0};
        } rd;
        rd.bytes = f.bytes;
        rd.down_off = f.down_off;
        auto read_fn = [](void* ctx, int w, int W, const std::atomic<bool>& stop) {   // gate/up rows first, then down
            Read& r = *(Read*) ctx;
            uint64_t x = 0;
            for (int part = 0; part < 2 && !stop.load(); ++part) {
                const size_t r0 = part == 0 ? 0 : r.down_off, r1 = part == 0 ? r.down_off : r.bytes;
                const size_t per = ((r1 - r0 + (size_t) W - 1) / (size_t) W + 63) & ~(size_t) 63;
                const size_t b0 = std::min(r1, r0 + per * (size_t) w), b1 = std::min(r1, b0 + per);
                for (size_t o = b0; o + 8 <= b1; o += 64) x += *(const volatile uint64_t*) (r.blob + o);
            }
            r.sink.fetch_add(x);
            r.done.fetch_add(1);
        };
        cpu::ExpertPool pool(a3b ? threads : (std::max)(1, (int) cpu::physical_cores(true).size()));
        std::vector<double> cold, readus, warm;
        int pick = 0;
        for (int it = 0; it < (a3b ? 240 : 40); ++it) {
            job.blob = base + stride * (size_t) (pick++ % NB);
            auto t0 = std::chrono::steady_clock::now();
            pool.run_split_multi_native(f, &job, 1);
            cold.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            rd.blob = job.blob = base + stride * (size_t) (pick++ % NB);
            rd.done.store(0);
            t0 = std::chrono::steady_clock::now();
            pool.idle_start(read_fn, &rd);
            while (rd.done.load() < pool.active_workers()) {}
            readus.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            t0 = std::chrono::steady_clock::now();
            pool.run_split_multi_native(f, &job, 1);
            warm.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::printf("NVFP4 expert via the pool (%d workers + host, %.2f MB): cold %.1f us (%.1f GB/s)   idle read %.1f us   "
                    "after the read %.1f us\n", pool.workers(), f.bytes / 1e6, med(cold), f.bytes / (med(cold) * 1e3),
                    med(readus), med(warm));
        if (a3b) return 0;
        // the same cold expert at each active worker count
        std::vector<int> cs;
        for (int k = 1; k < pool.workers(); k *= 2) cs.push_back(k);
        cs.push_back(pool.workers());
        for (int k : cs) {
            pool.set_active_workers(k);
            std::vector<double> us;
            for (int it = 0; it < 40; ++it) {
                job.blob = base + stride * (size_t) (pick++ % NB);
                const auto t0 = std::chrono::steady_clock::now();
                pool.run_split_multi_native(f, &job, 1);
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::printf("NVFP4 expert, %3d active workers + host: cold %.1f us (%.1f GB/s)\n", k, med(us),
                        f.bytes / (med(us) * 1e3));
        }
        pool.set_active_workers(pool.workers());
    }
    return 0;
}

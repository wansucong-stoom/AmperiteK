// Replay the step-end kernel with a marker in place of the next conditional draft.
#include "basalt/core/draft_cum.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace {
void check(cudaError_t rc) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "mtp_copy_parity: %s\n", cudaGetErrorString(rc));
    std::exit(1);
}

struct State {
    int32_t ids[8], row[4 + basalt::core::kDraftRuleWords], next, out[8], marker;
    float probs[8], published[8], history[8];
};
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    State* device = nullptr;
    check(cudaMalloc(&device, sizeof(State)));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int cases = 0, suppressed = 0;
    std::mt19937 rng(42);
    for (int j : {0, 1, 5}) {
        cudaGraph_t graph = nullptr;
        check(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle handle;
        check(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));
        const unsigned long long raw = handle;
        check(cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        if (!basalt::kernels::mtp_step_end(device->ids, device->row + 1, &device->next, device->out, j,
                                          device->probs, device->published, &raw, 1, device->row + 3,
                                          device->history, stream)) return 1;
        cudaGraph_t captured = nullptr;
        check(cudaStreamEndCapture(stream, &captured));
        cudaGraphNode_t first = nullptr;
        size_t count = 1;
        check(cudaGraphGetNodes(graph, &first, &count));
        if (captured != graph || count != 1 || !first) return 1;
        cudaGraphNodeParams branch{};
        branch.type = cudaGraphNodeTypeConditional;
        branch.conditional.handle = handle;
        branch.conditional.type = cudaGraphCondTypeIf;
        branch.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        check(cudaGraphAddNode(&node, graph, &first, nullptr, 1, &branch));
        cudaMemsetParams mark{};
        mark.dst = &device->marker;
        mark.value = 1;
        mark.width = mark.height = 1;
        mark.elementSize = 4;
        cudaGraphNode_t write = nullptr;
        check(cudaGraphAddMemsetNode(&write, branch.conditional.phGraph_out[0], nullptr, 0, &mark));
        cudaGraphExec_t exec;
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int row : {0, 7}) {
            for (float p : {0.f, .29999f, .30f, .5f, .7f, .8f, .9f, .95f, .99f, 1.f}) {
                for (float threshold : {.1f, .35f, .96f}) {
                    for (int hint : {-1, 0, 1, 0, -1}) {
                        State h{};
                        for (int i = 0; i < 8; ++i) {
                            h.ids[i] = static_cast<int32_t>(rng() % 248320);
                            h.probs[i] = i == row ? p : .25f;
                            h.history[i] = 1.f;
                            h.out[i] = -3;
                            h.published[i] = -1.f;
                        }
                        if (!row) h.ids[row] = 0;
                        h.row[1] = row;
                        h.row[2] = hint < 0 ? -1 : (h.ids[row] ^ hint);
                        h.row[3] = std::bit_cast<int32_t>(threshold);
                        State expected = h;
                        expected.next = expected.out[j] = h.ids[row];
                        expected.published[j] = p;
                        float pr[8] = {1, 1, 1, 1, 1, 1, 1, 1};
                        pr[j] = p;
                        const bool active = basalt::core::draft_keep(basalt::core::DraftCumTable::Mtp, pr, j, threshold);
                        const bool skip = j == 0 && hint == 0;
                        expected.marker = active && !skip;
                        suppressed += active && skip;
                        check(cudaMemcpyAsync(device, &h, sizeof(h), cudaMemcpyHostToDevice, stream));
                        check(cudaGraphLaunch(exec, stream));
                        check(cudaMemcpyAsync(&h, device, sizeof(h), cudaMemcpyDeviceToHost, stream));
                        check(cudaStreamSynchronize(stream));
                        if (std::memcmp(&h, &expected, sizeof(h)) != 0) {
                            std::fprintf(stderr, "step %d row %d p=%f threshold=%f hint=%d marker=%d expected=%d\n",
                                         j, row, p, threshold, hint, h.marker, expected.marker);
                            return 1;
                        }
                        ++cases;
                    }
                }
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaStreamDestroy(stream));
    check(cudaFree(device));
    std::printf("mtp_copy_parity: %d cases, %d continuations suppressed\n", cases, suppressed);
    return suppressed > 0 ? 0 : 1;
}

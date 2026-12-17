#pragma once

namespace basalt::kernels {

// Unmodified logits only. The caller lends a dead device buffer of rows * words_per_row floats.
void sample_greedy_rows(const float* logits, int rows, int vocab, int* out, float* scratch, int words_per_row,
                        void* stream);

}  // namespace basalt::kernels

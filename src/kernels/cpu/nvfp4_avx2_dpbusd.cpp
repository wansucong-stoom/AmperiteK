// Unsigned biased weights against signed activations, with the correction in the initial int32 accumulator.

#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#define BASALT_NVFP4_VNNI_INT8 0
#define BASALT_NVFP4_VNNI 1
#define BASALT_NVFP4_EXPORT(name) name##_dpbusd
#include "nvfp4_avx2_rows.inc"

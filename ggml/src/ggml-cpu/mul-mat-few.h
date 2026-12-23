#pragma once

#include "ggml-cpu-impl.h"
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// MUL_MAT of a Q4_K or Q6_K matrix with 2 or more rows of activations, Arm with i8mm only:
// the activations are packed once and all their rows share the unpacked weights

// size of the packed activations in wdata, 0 if the op is not supported
size_t ggml_mul_mat_few_wdata_size(const struct ggml_tensor * dst);

// returns true if the op was computed here, false to fall through to the stock path
bool ggml_compute_forward_mul_mat_few(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif

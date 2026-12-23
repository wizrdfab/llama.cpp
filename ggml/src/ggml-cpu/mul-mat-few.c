#include "mul-mat-few.h"
#include "quants.h"
#include "simd-mappings.h"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)

#include <string.h>

// The 2x2 vec_dot kernels unpack a row of weights again for each pair of activation rows. Here 2 rows of weights are
// unpacked once and multiplied with up to FEW_PAIRS pairs of activation rows, which are already interleaved for SMMLA.
// This gets close to the memory bandwidth without repacking the weights, they stay as they are in the file.

#define FEW_PAIRS  4
#define FEW_CHUNK  128 // rows of weights, long reads are faster

// QK_K values of 2 rows of activations a and b: 8 values of a, 8 values of b, ..
typedef struct {
    int8_t  y[QK_K/8][16];
    int32_t bias[QK_K/16][4]; // -32 * bsums: the weights are stored as x + 32
    float   d[4];             // da, da, db, db
} few_q6;

typedef struct {
    int8_t  y[QK_K/8][16];
    int8_t  sum_lo[16];       // sums of 32 values: a0..a7, b0..b7 (lower 6 bits)
    int8_t  sum_hi[16];
    float   d[4];
} few_q4;

static void few_pack(const float * a, const float * b, bool is_q6, void * out) {
    block_q8_K t[2];
    memset(t, 0, sizeof(t));
    quantize_row_q8_K(a, &t[0], QK_K);
    if (b) {
        quantize_row_q8_K(b, &t[1], QK_K);
    }

    int8_t (*y)[16] = out; // y is the first member of both
    for (int j = 0; j < QK_K/8; ++j) {
        memcpy(y[j],     t[0].qs + 8*j, 8);
        memcpy(y[j] + 8, t[1].qs + 8*j, 8);
    }

    float * d;
    if (is_q6) {
        few_q6 * p = out;
        for (int j = 0; j < QK_K/16; ++j) {
            p->bias[j][0] = p->bias[j][1] = -32*t[0].bsums[j];
            p->bias[j][2] = p->bias[j][3] = -32*t[1].bsums[j];
        }
        d = p->d;
    } else {
        few_q4 * p = out;
        for (int r = 0; r < 2; ++r) {
            for (int j = 0; j < QK_K/32; ++j) {
                const int sum = t[r].bsums[2*j] + t[r].bsums[2*j + 1]; // [-4064, 4064]
                p->sum_lo[8*r + j] = sum & 63;
                p->sum_hi[8*r + j] = sum >> 6;
            }
        }
        d = p->d;
    }
    d[0] = d[1] = t[0].d;
    d[2] = d[3] = t[1].d;
}

static inline uint8x16_t few_zip1(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
}

static inline uint8x16_t few_zip2(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
}

// scales of 2 rows, as s0[0], s1[0], s0[1], s1[1], .. -> s0[i], s1[i], s0[i], s1[i]
static inline int32x4_t few_scale(const int32x4_t * s, int i) {
    const int64x2_t v = vreinterpretq_s64_s32(s[i/2]);
    return vreinterpretq_s32_s64(i % 2 ? vdupq_laneq_s64(v, 1) : vdupq_laneq_s64(v, 0));
}

static inline float32x4_t few_f16x2(ggml_half a, ggml_half b) { // a, b, a, b
    const float fa = GGML_CPU_FP16_TO_FP32(a);
    const float fb = GGML_CPU_FP16_TO_FP32(b);
    const float32x2_t v = { fa, fb };
    return vcombine_f32(v, v);
}

// acc[p]: a*x0, a*x1, b*x0, b*x1 of pair p
static inline __attribute__((always_inline)) void few_kernel_q6(
        int nb, const block_q6_K * x0, const block_q6_K * x1, size_t ahead, const few_q6 * y, int64_t ys, const int np, float32x4_t * acc) {
    const uint8x16_t m6 = vdupq_n_u8(0x3f);

    for (int p = 0; p < np; ++p) {
        acc[p] = vdupq_n_f32(0.0f);
    }

    for (int i = 0; i < nb; ++i, ++x0, ++x1, y += ys) {
        for (int j = 0; j < 4; ++j) {
            __builtin_prefetch((const char *) x0 + ahead + 64*j);
            __builtin_prefetch((const char *) x1 + ahead + 64*j);
        }

        int32x4_t s[8];
        {
            const int8x16_t s0 = vld1q_s8(x0->scales);
            const int8x16_t s1 = vld1q_s8(x1->scales);
            const int8x16_t lo = vzip1q_s8(s0, s1);
            const int8x16_t hi = vzip2q_s8(s0, s1);
            const int16x8_t v[4] = { vmovl_s8(vget_low_s8(lo)), vmovl_high_s8(lo), vmovl_s8(vget_low_s8(hi)), vmovl_high_s8(hi) };
            for (int j = 0; j < 4; ++j) {
                s[2*j]     = vmovl_s16(vget_low_s16(v[j]));
                s[2*j + 1] = vmovl_high_s16(v[j]);
            }
        }

        int32x4_t sum[FEW_PAIRS];
        for (int p = 0; p < np; ++p) {
            sum[p] = vdupq_n_s32(0);
        }

        for (int h = 0; h < 2; ++h) {
            uint8x16_t l[8], u[4], v[4]; // lower 4 bits, upper 2 bits
            for (int j = 0; j < 4; ++j) {
                const uint8x16_t a = vld1q_u8(x0->ql + 64*h + 16*j);
                const uint8x16_t b = vld1q_u8(x1->ql + 64*h + 16*j);
                l[2*j]     = few_zip1(a, b);
                l[2*j + 1] = few_zip2(a, b);
            }
            for (int j = 0; j < 2; ++j) {
                const uint8x16_t a = vld1q_u8(x0->qh + 32*h + 16*j);
                const uint8x16_t b = vld1q_u8(x1->qh + 32*h + 16*j);
                u[2*j]     = few_zip1(a, b);
                u[2*j + 1] = few_zip2(a, b);
            }
            for (int j = 0; j < 4; ++j) {
                v[j] = vshrq_n_u8(u[j], 2);
            }

#define FEW_GROUP(g, X0, X1) {                                                                 \
                const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(X0, m6));                    \
                const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(X1, m6));                    \
                const int32x4_t sg = few_scale(s, 8*h + g);                                    \
                for (int p = 0; p < np; ++p) {                                                 \
                    int32x4_t r = vld1q_s32(y[p].bias[8*h + g]);                               \
                    r = vmmlaq_s32(r, vld1q_s8(y[p].y[16*h + 2*g]),     w0);                   \
                    r = vmmlaq_s32(r, vld1q_s8(y[p].y[16*h + 2*g + 1]), w1);                   \
                    sum[p] = vmlaq_s32(sum[p], r, sg);                                         \
                }                                                                              \
            }
            FEW_GROUP(0, vsliq_n_u8(l[0], u[0], 4), vsliq_n_u8(l[1], u[1], 4))
            FEW_GROUP(1, vsliq_n_u8(l[2], u[2], 4), vsliq_n_u8(l[3], u[3], 4))
            FEW_GROUP(2, vsliq_n_u8(l[4], v[0], 4), vsliq_n_u8(l[5], v[1], 4))
            FEW_GROUP(3, vsliq_n_u8(l[6], v[2], 4), vsliq_n_u8(l[7], v[3], 4))
            FEW_GROUP(4, vsriq_n_u8(u[0], l[0], 4), vsriq_n_u8(u[1], l[1], 4))
            FEW_GROUP(5, vsriq_n_u8(u[2], l[2], 4), vsriq_n_u8(u[3], l[3], 4))
            FEW_GROUP(6, vsriq_n_u8(v[0], l[4], 4), vsriq_n_u8(v[1], l[5], 4))
            FEW_GROUP(7, vsriq_n_u8(v[2], l[6], 4), vsriq_n_u8(v[3], l[7], 4))
#undef FEW_GROUP
        }

        const float32x4_t d = few_f16x2(x0->d, x1->d);
        for (int p = 0; p < np; ++p) {
            acc[p] = vfmaq_f32(acc[p], vcvtq_f32_s32(sum[p]), vmulq_f32(d, vld1q_f32(y[p].d)));
        }
    }
}

static inline void few_scales_q4(const uint8_t * p, uint8x8_t * scales, uint8x8_t * mins) {
    uint32_t u[3];
    memcpy(u, p, 12);
    const uint32_t s0 = u[0] & 0x3f3f3f3f;
    const uint32_t s1 = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    const uint32_t m0 = u[1] & 0x3f3f3f3f;
    const uint32_t m1 = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    *scales = vcreate_u8((uint64_t) s0 | ((uint64_t) s1 << 32));
    *mins   = vcreate_u8((uint64_t) m0 | ((uint64_t) m1 << 32));
}

static inline __attribute__((always_inline)) void few_kernel_q4(
        int nb, const block_q4_K * x0, const block_q4_K * x1, size_t ahead, const few_q4 * y, int64_t ys, const int np, float32x4_t * acc) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);

    for (int p = 0; p < np; ++p) {
        acc[p] = vdupq_n_f32(0.0f);
    }

    for (int i = 0; i < nb; ++i, ++x0, ++x1, y += ys) {
        for (int j = 0; j < 3; ++j) {
            __builtin_prefetch((const char *) x0 + ahead + 64*j);
            __builtin_prefetch((const char *) x1 + ahead + 64*j);
        }

        uint8x8_t s0, s1, m0, m1;
        few_scales_q4(x0->scales, &s0, &m0);
        few_scales_q4(x1->scales, &s1, &m1);
        const int8x16_t mins = vreinterpretq_s8_u8(vcombine_u8(m0, m1));

        int32x4_t s[4];
        {
            const uint8x8x2_t z = vzip_u8(s0, s1);
            for (int j = 0; j < 2; ++j) {
                const uint16x8_t v = vmovl_u8(z.val[j]);
                s[2*j]     = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v)));
                s[2*j + 1] = vreinterpretq_s32_u32(vmovl_high_u16(v));
            }
        }

        int32x4_t sum[FEW_PAIRS];
        for (int p = 0; p < np; ++p) {
            sum[p] = vdupq_n_s32(0);
        }

        for (int j = 0; j < QK_K/64; ++j) {
            const uint8x16_t a0 = vld1q_u8(x0->qs + 32*j), a1 = vld1q_u8(x0->qs + 32*j + 16);
            const uint8x16_t b0 = vld1q_u8(x1->qs + 32*j), b1 = vld1q_u8(x1->qs + 32*j + 16);
            const uint8x16_t z[4] = { few_zip1(a0, b0), few_zip2(a0, b0), few_zip1(a1, b1), few_zip2(a1, b1) };

            for (int g = 0; g < 2; ++g) {
                int8x16_t w[4];
                for (int l = 0; l < 4; ++l) {
                    w[l] = vreinterpretq_s8_u8(g ? vshrq_n_u8(z[l], 4) : vandq_u8(z[l], m4));
                }
                const int32x4_t sg = few_scale(s, 2*j + g);
                for (int p = 0; p < np; ++p) {
                    int32x4_t r = vdupq_n_s32(0);
                    for (int l = 0; l < 4; ++l) {
                        r = vmmlaq_s32(r, vld1q_s8(y[p].y[8*j + 4*g + l]), w[l]);
                    }
                    sum[p] = vmlaq_s32(sum[p], r, sg);
                }
            }
        }

        const float32x4_t d    = few_f16x2(x0->d,    x1->d);
        const float32x4_t dmin = few_f16x2(x0->dmin, x1->dmin);
        for (int p = 0; p < np; ++p) {
            const int32x4_t lo = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(y[p].sum_lo), mins);
            const int32x4_t hi = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(y[p].sum_hi), mins);
            const int32x4_t sm = vaddq_s32(lo, vshlq_n_s32(hi, 6));
            const float32x4_t dy = vld1q_f32(y[p].d);
            acc[p] = vfmsq_f32(acc[p], vcvtq_f32_s32(sm),     vmulq_f32(dmin, dy));
            acc[p] = vfmaq_f32(acc[p], vcvtq_f32_s32(sum[p]), vmulq_f32(d,    dy));
        }
    }
}

#define FEW_DISPATCH(kernel, type_x, type_y)                                                                        \
    switch (np) {                                                                                                   \
        case 1:  kernel(nb, (const type_x *) x0, (const type_x *) x1, ahead, (const type_y *) y, ys, 1, acc); break; \
        case 2:  kernel(nb, (const type_x *) x0, (const type_x *) x1, ahead, (const type_y *) y, ys, 2, acc); break; \
        case 3:  kernel(nb, (const type_x *) x0, (const type_x *) x1, ahead, (const type_y *) y, ys, 3, acc); break; \
        default: kernel(nb, (const type_x *) x0, (const type_x *) x1, ahead, (const type_y *) y, ys, 4, acc); break; \
    }

static void few_run(bool is_q6, int nb, const char * x0, const char * x1, size_t ahead, const char * y, int64_t ys, int np, float32x4_t * acc) {
    if (is_q6) {
        FEW_DISPATCH(few_kernel_q6, block_q6_K, few_q6)
    } else {
        FEW_DISPATCH(few_kernel_q4, block_q4_K, few_q4)
    }
}

static bool few_supported(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    return (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && src0->extra == NULL &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->nb[0] == sizeof(float) && src1->ne[1] >= 2 &&
        src0->ne[2]*src0->ne[3] == 1 && src1->ne[2]*src1->ne[3] == 1;
}

static size_t few_row_size(const struct ggml_tensor * dst, int64_t n_pairs) {
    return dst->src[0]->ne[0]/QK_K*n_pairs*(dst->src[0]->type == GGML_TYPE_Q6_K ? sizeof(few_q6) : sizeof(few_q4));
}

size_t ggml_mul_mat_few_wdata_size(const struct ggml_tensor * dst) {
    return few_supported(dst) ? 64 + few_row_size(dst, (dst->src[1]->ne[1] + 1)/2) : 0;
}

bool ggml_compute_forward_mul_mat_few(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (params->use_ref || !few_supported(dst)) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const bool    is_q6   = src0->type == GGML_TYPE_Q6_K;
    const size_t  size_y  = is_q6 ? sizeof(few_q6) : sizeof(few_q4);
    const int64_t nb      = src0->ne[0]/QK_K;
    const int64_t nr0     = src0->ne[1];
    const int64_t nr1     = src1->ne[1];
    const int64_t n_pairs = (nr1 + 1)/2;
    const int     ith     = params->ith;
    const int     nth     = params->nth;

    char * wdata = (char *) GGML_PAD((uintptr_t) params->wdata, 64);

    for (int64_t ib = nb*ith/nth; ib < nb*(ith + 1)/nth; ++ib) {
        for (int64_t ip = 0; ip < n_pairs; ++ip) {
            const char * a = (const char *) src1->data + 2*ip*src1->nb[1] + ib*QK_K*sizeof(float);
            const char * b = 2*ip + 1 < nr1 ? a + src1->nb[1] : NULL;
            few_pack((const float *) a, (const float *) b, is_q6, wdata + (ib*n_pairs + ip)*size_y);
        }
    }

    // rows per chunk, less if the matrix is small
    const int64_t nr = MIN(FEW_CHUNK, MAX(16, GGML_PAD(nr0/(8*nth), 2)));

    if (ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, 0);
    }

    ggml_barrier(params->threadpool);

    while (true) {
        const int64_t ir0_start = nr*ggml_threadpool_chunk_add(params->threadpool, 1);
        const int64_t ir0_end   = MIN(ir0_start + nr, nr0);
        if (ir0_start >= nr0) {
            break;
        }

        for (int64_t ip = 0; ip < n_pairs; ip += FEW_PAIRS) {
            const int np = MIN(FEW_PAIRS, n_pairs - ip);

            for (int64_t ir0 = ir0_start; ir0 < ir0_end; ir0 += 2) {
                const bool   two = ir0 + 1 < ir0_end;
                const char * x0  = (const char *) src0->data + ir0*src0->nb[1];
                const char * x1  = two ? x0 + src0->nb[1] : x0;

                float32x4_t acc[FEW_PAIRS];
                few_run(is_q6, nb, x0, x1, 2*src0->nb[1], wdata + ip*size_y, n_pairs, np, acc);

                for (int r = 0; r < 2*np && 2*ip + r < nr1; ++r) {
                    float * d = (float *) ((char *) dst->data + (2*ip + r)*dst->nb[1]) + ir0;
                    const float32x2_t v = r % 2 ? vget_high_f32(acc[r/2]) : vget_low_f32(acc[r/2]);
                    if (two) {
                        vst1_f32(d, v);
                    } else {
                        vst1_lane_f32(d, v, 0);
                    }
                }
            }
        }
    }

    return true;
}

#else

size_t ggml_mul_mat_few_wdata_size(const struct ggml_tensor * dst) {
    GGML_UNUSED(dst);
    return 0;
}

bool ggml_compute_forward_mul_mat_few(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
}

#endif

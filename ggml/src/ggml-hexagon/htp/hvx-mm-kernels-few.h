#ifndef HVX_MM_KERNELS_FEW_H
#define HVX_MM_KERNELS_FEW_H

// Matmul kernels for 2..4 activation rows (speculative verification)
//
// The tiled activations keep every group of 4 int8 values replicated over a whole vector (40 bytes per value). Four rows
// of them fill the VTCM, so wide matrices are computed in 2..4 passes that stream all weights each time, and every row
// costs 10 vector loads per tile. Here the activations stay compact in DDR (L2) and HVX multiplies by a scalar register:
// 4 rows always fit in one pass, and a tile is computed in less time than its DMA transfer takes.
//
// The int8 values, the scales and the integer sums are those of the tiled kernels.

#include "matmul-internal.h"

#define HVX_MM_FEW_NROWS 4
#define HVX_MM_FEW_AHEAD 4  // tiles the activations are prefetched ahead

// 32 k of all rows, a multiple of the L1 line
struct hvx_mm_few_act {
    int32_t  w[HVX_MM_FEW_NROWS][8];     // int8 values, 4 per word
    uint32_t so[HVX_MM_FEW_NROWS];       // 2 x fp16: scale (low half) and scale * sum of the values, or the scale twice
    int32_t  corr[HVX_MM_FEW_NROWS][2];  // -zero_point * sum of k 0..15 and of k 16..31, see hvx_mm_few_zero_point()
    uint32_t pad[4];
} __attribute__((aligned(64)));

// v_out: fp32 dot products of the 32 weight rows of a tile-row with the 4 activation rows, stride: bytes from tile to tile
typedef void (*hvx_mm_few_dot_fn_t)(uint32_t n_k_tiles, HVX_Vector * restrict v_out, const uint8_t * restrict tile,
                                    uint32_t stride, const struct hvx_mm_few_act * restrict act);

// vrmpy with a scalar takes unsigned weights: symmetric types are used with this added to every weight
static inline int32_t hvx_mm_few_zero_point(int weight_type) {
    return weight_type == HTP_TYPE_Q6_K ? 32 : (weight_type == HTP_TYPE_Q8_0 ? 128 : 0);
}

static inline void hvx_mm_few_prefetch(const struct hvx_mm_few_act * act) {
    Q6_dcfetch_A((void *) &act->w[0][0]);
    Q6_dcfetch_A((void *) &act->w[2][0]);
    Q6_dcfetch_A((void *) &act->so[0]);
}

#define HVX_MM_FEW_MUL(i0, i1, i2, i3, v_w, g)         \
    i0 = Q6_Vw_vrmpy_VubRb(v_w, act->w[0][g]);         \
    i1 = Q6_Vw_vrmpy_VubRb(v_w, act->w[1][g]);         \
    i2 = Q6_Vw_vrmpy_VubRb(v_w, act->w[2][g]);         \
    i3 = Q6_Vw_vrmpy_VubRb(v_w, act->w[3][g]);

#define HVX_MM_FEW_MAC(i0, i1, i2, i3, v_w, g)         \
    i0 = Q6_Vw_vrmpyacc_VwVubRb(i0, v_w, act->w[0][g]); \
    i1 = Q6_Vw_vrmpyacc_VwVubRb(i1, v_w, act->w[1][g]); \
    i2 = Q6_Vw_vrmpyacc_VwVubRb(i2, v_w, act->w[2][g]); \
    i3 = Q6_Vw_vrmpyacc_VwVubRb(i3, v_w, act->w[3][g]);

// v_acc + isum * scale_w * scale_a + offset_w * (scale_a * sum_a), v_so: fp16 pairs [scale_w, offset_w] of the 32 rows
static inline HVX_Vector hvx_mm_few_add_scaled_offset(HVX_Vector v_acc, HVX_Vector v_isum, HVX_Vector v_so, uint32_t so_a) {
    HVX_VectorPair v_p = Q6_Wqf32_vmpy_VhfVhf(v_so, Q6_V_vsplat_R(so_a));
    HVX_Vector     v_d = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_isum), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v_p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vadd_Vqf32Vqf32(v_d, Q6_V_hi_W(v_p)));
}

// v_acc + isum * scale_w * scale_a, v_s: the 32 fp16 scales in the low halves of the words
static inline HVX_Vector hvx_mm_few_add_scaled(HVX_Vector v_acc, HVX_Vector v_isum, HVX_Vector v_s, uint32_t so_a) {
    HVX_Vector v_p = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(v_s, Q6_V_vsplat_R(so_a)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_isum), Q6_Vsf_equals_Vqf32(v_p)));
}

// v_acc + (isum_lo * scale_lo + isum_hi * scale_hi) * scale_a, v_s: fp16 pairs [scale_lo, scale_hi] of the 32 rows
static inline HVX_Vector hvx_mm_few_add_scaled_pair(HVX_Vector v_acc, HVX_Vector v_isum_lo, HVX_Vector v_isum_hi,
                                                    HVX_Vector v_s, uint32_t so_a) {
    HVX_VectorPair v_p  = Q6_Wqf32_vmpy_VhfVhf(v_s, Q6_V_vsplat_R(so_a));
    HVX_Vector     v_lo = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_isum_lo), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v_p)));
    HVX_Vector     v_hi = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_isum_hi), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v_p)));
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vadd_Vqf32Vqf32(v_lo, v_hi));
}

static inline void hvx_mm_few_store(HVX_Vector * restrict v_out, HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3) {
    v_out[0] = Q6_Vsf_equals_Vqf32(a0);
    v_out[1] = Q6_Vsf_equals_Vqf32(a1);
    v_out[2] = Q6_Vsf_equals_Vqf32(a2);
    v_out[3] = Q6_Vsf_equals_Vqf32(a3);
}

// Q4_1 / Q4_K tile: 4 vectors of nibbles, then [scale, offset] pairs
static void hvx_mm_few_dot_4bit(uint32_t n_k_tiles, HVX_Vector * restrict v_out, const uint8_t * restrict tile,
                                uint32_t stride, const struct hvx_mm_few_act * restrict act) {
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();

    for (uint32_t kt = 0; kt < n_k_tiles; kt++, tile += stride, act++) {
        const HVX_Vector * restrict vp = (const HVX_Vector *) tile;
        HVX_Vector i0, i1, i2, i3;
        hvx_mm_few_prefetch(act + HVX_MM_FEW_AHEAD);

        HVX_MM_FEW_MUL(i0, i1, i2, i3, Q6_V_vand_VV(vp[0], v_0f), 0);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_Vub_vlsr_VubR(vp[0], 4), 1);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vand_VV(vp[1], v_0f), 2);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_Vub_vlsr_VubR(vp[1], 4), 3);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vand_VV(vp[2], v_0f), 4);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_Vub_vlsr_VubR(vp[2], 4), 5);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vand_VV(vp[3], v_0f), 6);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_Vub_vlsr_VubR(vp[3], 4), 7);

        const HVX_Vector v_so = vp[4];
        a0 = hvx_mm_few_add_scaled_offset(a0, i0, v_so, act->so[0]);
        a1 = hvx_mm_few_add_scaled_offset(a1, i1, v_so, act->so[1]);
        a2 = hvx_mm_few_add_scaled_offset(a2, i2, v_so, act->so[2]);
        a3 = hvx_mm_few_add_scaled_offset(a3, i3, v_so, act->so[3]);
    }
    hvx_mm_few_store(v_out, a0, a1, a2, a3);
}

// Q5_1 / Q5_K tile: 4 vectors of nibbles, [scale, offset] pairs, then the plane of the 5th bits (bit g: k-group g)
static void hvx_mm_few_dot_5bit(uint32_t n_k_tiles, HVX_Vector * restrict v_out, const uint8_t * restrict tile,
                                uint32_t stride, const struct hvx_mm_few_act * restrict act) {
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_10 = Q6_Vb_vsplat_R(0x10);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();

    for (uint32_t kt = 0; kt < n_k_tiles; kt++, tile += stride, act++) {
        const HVX_Vector * restrict vp = (const HVX_Vector *) tile;
        HVX_Vector i0, i1, i2, i3;
        hvx_mm_few_prefetch(act + HVX_MM_FEW_AHEAD);

        // move the 5th bit to bit 4 (what the word shifts drag in from the next byte is masked out)
        const HVX_Vector v_pl = vp[5];
        const HVX_Vector h0 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(v_pl, 4), v_10);
        const HVX_Vector h1 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(v_pl, 3), v_10);
        const HVX_Vector h2 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(v_pl, 2), v_10);
        const HVX_Vector h3 = Q6_V_vand_VV(Q6_Vb_vadd_VbVb(v_pl, v_pl), v_10);
        const HVX_Vector h4 = Q6_V_vand_VV(v_pl, v_10);
        const HVX_Vector h5 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_pl, 1), v_10);
        const HVX_Vector h6 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_pl, 2), v_10);
        const HVX_Vector h7 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_pl, 3), v_10);

        HVX_MM_FEW_MUL(i0, i1, i2, i3, Q6_V_vor_VV(Q6_V_vand_VV(vp[0], v_0f), h0), 0);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp[0], 4), h1), 1);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_V_vand_VV(vp[1], v_0f), h2), 2);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp[1], 4), h3), 3);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_V_vand_VV(vp[2], v_0f), h4), 4);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp[2], 4), h5), 5);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_V_vand_VV(vp[3], v_0f), h6), 6);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp[3], 4), h7), 7);

        const HVX_Vector v_so = vp[4];
        a0 = hvx_mm_few_add_scaled_offset(a0, i0, v_so, act->so[0]);
        a1 = hvx_mm_few_add_scaled_offset(a1, i1, v_so, act->so[1]);
        a2 = hvx_mm_few_add_scaled_offset(a2, i2, v_so, act->so[2]);
        a3 = hvx_mm_few_add_scaled_offset(a3, i3, v_so, act->so[3]);
    }
    hvx_mm_few_store(v_out, a0, a1, a2, a3);
}

// Q6_K tile (values 0..63): 4 vectors of low nibbles, 2 vectors of high bit pairs, then 32 scales of k 0..15 and 32 of k 16..31
static void hvx_mm_few_dot_q6_k(uint32_t n_k_tiles, HVX_Vector * restrict v_out, const uint8_t * restrict tile,
                                uint32_t stride, const struct hvx_mm_few_act * restrict act) {
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_30 = Q6_Vb_vsplat_R(0x30);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();

    for (uint32_t kt = 0; kt < n_k_tiles; kt++, tile += stride, act++) {
        const HVX_Vector * restrict vp = (const HVX_Vector *) tile;
        hvx_mm_few_prefetch(act + HVX_MM_FEW_AHEAD);

        HVX_Vector l0 = Q6_V_vsplat_R(act->corr[0][0]);
        HVX_Vector l1 = Q6_V_vsplat_R(act->corr[1][0]);
        HVX_Vector l2 = Q6_V_vsplat_R(act->corr[2][0]);
        HVX_Vector l3 = Q6_V_vsplat_R(act->corr[3][0]);
        HVX_Vector h0 = Q6_V_vsplat_R(act->corr[0][1]);
        HVX_Vector h1 = Q6_V_vsplat_R(act->corr[1][1]);
        HVX_Vector h2 = Q6_V_vsplat_R(act->corr[2][1]);
        HVX_Vector h3 = Q6_V_vsplat_R(act->corr[3][1]);

        // move the high bits to bits 4..5 (what the word shifts drag in from the next byte is masked out)
        const HVX_Vector v_b0 = vp[4];
        const HVX_Vector v_b1 = vp[5];
        #define HVX_MM_FEW_Q6(v_lo, v_hi) Q6_V_vor_VV(v_lo, Q6_V_vand_VV(v_hi, v_30))
        HVX_MM_FEW_MAC(l0, l1, l2, l3, HVX_MM_FEW_Q6(Q6_V_vand_VV(vp[0], v_0f),  Q6_Vw_vasl_VwR(v_b0, 4)),   0);
        HVX_MM_FEW_MAC(l0, l1, l2, l3, HVX_MM_FEW_Q6(Q6_Vub_vlsr_VubR(vp[0], 4), Q6_Vw_vasl_VwR(v_b0, 2)),   1);
        HVX_MM_FEW_MAC(l0, l1, l2, l3, HVX_MM_FEW_Q6(Q6_V_vand_VV(vp[1], v_0f),  v_b0),                      2);
        HVX_MM_FEW_MAC(l0, l1, l2, l3, HVX_MM_FEW_Q6(Q6_Vub_vlsr_VubR(vp[1], 4), Q6_Vuw_vlsr_VuwR(v_b0, 2)), 3);
        HVX_MM_FEW_MAC(h0, h1, h2, h3, HVX_MM_FEW_Q6(Q6_V_vand_VV(vp[2], v_0f),  Q6_Vw_vasl_VwR(v_b1, 4)),   4);
        HVX_MM_FEW_MAC(h0, h1, h2, h3, HVX_MM_FEW_Q6(Q6_Vub_vlsr_VubR(vp[2], 4), Q6_Vw_vasl_VwR(v_b1, 2)),   5);
        HVX_MM_FEW_MAC(h0, h1, h2, h3, HVX_MM_FEW_Q6(Q6_V_vand_VV(vp[3], v_0f),  v_b1),                      6);
        HVX_MM_FEW_MAC(h0, h1, h2, h3, HVX_MM_FEW_Q6(Q6_Vub_vlsr_VubR(vp[3], 4), Q6_Vuw_vlsr_VuwR(v_b1, 2)), 7);
        #undef HVX_MM_FEW_Q6

        const HVX_Vector v_s = Q6_Vh_vshuff_Vh(vp[6]);
        a0 = hvx_mm_few_add_scaled_pair(a0, l0, h0, v_s, act->so[0]);
        a1 = hvx_mm_few_add_scaled_pair(a1, l1, h1, v_s, act->so[1]);
        a2 = hvx_mm_few_add_scaled_pair(a2, l2, h2, v_s, act->so[2]);
        a3 = hvx_mm_few_add_scaled_pair(a3, l3, h3, v_s, act->so[3]);
    }
    hvx_mm_few_store(v_out, a0, a1, a2, a3);
}

// Q8_0 tile: 8 vectors of int8, then 32 scales in half a vector. Packed tiles (stride 1088) start at a multiple of 64.
static void hvx_mm_few_dot_q8_0(uint32_t n_k_tiles, HVX_Vector * restrict v_out, const uint8_t * restrict tile,
                                uint32_t stride, const struct hvx_mm_few_act * restrict act) {
    const HVX_Vector v_80 = Q6_Vb_vsplat_R(0x80);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();

    for (uint32_t kt = 0; kt < n_k_tiles; kt++, tile += stride, act++) {
        const HVX_UVector * restrict vp = (const HVX_UVector *) tile;
        hvx_mm_few_prefetch(act + HVX_MM_FEW_AHEAD);

        HVX_Vector i0 = Q6_V_vsplat_R(act->corr[0][0] + act->corr[0][1]);
        HVX_Vector i1 = Q6_V_vsplat_R(act->corr[1][0] + act->corr[1][1]);
        HVX_Vector i2 = Q6_V_vsplat_R(act->corr[2][0] + act->corr[2][1]);
        HVX_Vector i3 = Q6_V_vsplat_R(act->corr[3][0] + act->corr[3][1]);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[0], v_80), 0);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[1], v_80), 1);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[2], v_80), 2);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[3], v_80), 3);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[4], v_80), 4);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[5], v_80), 5);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[6], v_80), 6);
        HVX_MM_FEW_MAC(i0, i1, i2, i3, Q6_V_vxor_VV(vp[7], v_80), 7);

        // aligned load of the vector that holds the scales, not to read behind the last tile
        const uintptr_t  ps  = (uintptr_t) (tile + 8 * 128);
        const HVX_Vector v_s = Q6_Vh_vshuff_Vh(Q6_V_vror_VR(*(const HVX_Vector *) (ps & ~(uintptr_t) 127), (int32_t) (ps & 127)));
        a0 = hvx_mm_few_add_scaled(a0, i0, v_s, act->so[0]);
        a1 = hvx_mm_few_add_scaled(a1, i1, v_s, act->so[1]);
        a2 = hvx_mm_few_add_scaled(a2, i2, v_s, act->so[2]);
        a3 = hvx_mm_few_add_scaled(a3, i3, v_s, act->so[3]);
    }
    hvx_mm_few_store(v_out, a0, a1, a2, a3);
}

static inline hvx_mm_few_dot_fn_t hvx_mm_few_dot_func(int weight_type) {
    switch (weight_type) {
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K: return hvx_mm_few_dot_4bit;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K: return hvx_mm_few_dot_5bit;
        case HTP_TYPE_Q6_K: return hvx_mm_few_dot_q6_k;
        case HTP_TYPE_Q8_0: return hvx_mm_few_dot_q8_0;
        default:            return NULL;
    }
}

// Copy row r of a quantized activation block (128 k, 4 tiles of q_stride bytes) to its 4 compact tiles
static inline void hvx_mm_few_pack(struct hvx_mm_few_act * restrict dst, uint32_t r, const uint8_t * restrict q,
                                   uint32_t q_stride, int32_t zero_point) {
    for (uint32_t b = 0; b < 4; b++, dst++, q += q_stride) {
        int32_t s_lo = 0, s_hi = 0;
        for (uint32_t g = 0; g < 8; g++) {
            const int32_t w = *(const int32_t *) (q + g * 128);
            const int32_t s = (int8_t) w + (int8_t) (w >> 8) + (int8_t) (w >> 16) + (w >> 24);
            dst->w[r][g] = w;
            if (g < 4) { s_lo += s; } else { s_hi += s; }
        }
        const uint32_t scale = *(const uint16_t *) (q + 8 * 128);
        const uint32_t high  = zero_point ? scale : *(const uint16_t *) (q + 9 * 128);
        dst->so[r]      = scale | (high << 16);
        dst->corr[r][0] = -zero_point * s_lo;
        dst->corr[r][1] = -zero_point * s_hi;
    }
}

#endif /* HVX_MM_KERNELS_FEW_H */

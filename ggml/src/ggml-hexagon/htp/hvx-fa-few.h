#ifndef HVX_FA_FEW_H
#define HVX_FA_FEW_H

// Flash attention of 2..4 tokens over a Q8_0 KV cache (speculative verification)
//
// The HMX path converts the whole KV cache to tiles again for every op, with one common scale per block of values, and
// quantizes the softmax output relative to its maximum. With a few tokens that conversion is most of the time. Here one
// HVX thread takes a KV head and all query rows that use it (heads x tokens), streams K once and V once, and keeps the
// Q8_0 values and scales as they are:
//   1. scores: K rows are transposed to 32-row tiles like Q8_0 weights, the queries are the compact activations of
//      hvx-mm-kernels-few.h; the scores of all rows stay in VTCM as fp16, in log2 units.
//   2. output: softmax weights x the scales of the V rows, quantized to 8 bits relative to the maximum of each block of
//      128 rows, times the V rows.
//
// Order of the 64 rows of a vector of halfwords: row i in halfword 2i, row 32 + i in halfword 2i + 1.

#include "hvx-mm-kernels-few.h"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "hvx-mm-kernels-tiled.h"  // quantize_block_*_q8_0_tiled()
#pragma clang diagnostic pop

#define FA_FEW_BLOCK    128  // KV rows per step
#define FA_FEW_MAX_Q    32   // query rows of a KV head
#define FA_FEW_MAX_DIM  256

#define FA_FEW_MASKED 0xfbff  // fp16 -65504

// 2^-f = 1 - f * (C1 - f * (C2 - f * C3)) for f in [0, 1), Q15, relative error 1.1e-4
#define FA_FEW_EXP2_C1 22662
#define FA_FEW_EXP2_C2 7575
#define FA_FEW_EXP2_C3 1298

// ---- KV rows ----

// 128 int8 values of 4 Q8_0 blocks without the scales in between, as unsigned bytes (+128). off: 8 x index of the 4 blocks in the row
static inline HVX_Vector fa_few_unpack_u8(const uint8_t * restrict row, uint32_t v, HVX_VectorPred q32, HVX_VectorPred q64, HVX_VectorPred q96) {
    const HVX_Vector * restrict p = (const HVX_Vector *) row + v;
    const uint32_t   o  = 8 * v;
    const HVX_Vector v0 = p[0];
    const HVX_Vector v1 = p[1];
    HVX_Vector x = Q6_V_vmux_QVV(q96, Q6_V_valign_VVR(v1, v0, o + 6), Q6_V_valign_VVR(v1, v0, o + 8));
    x            = Q6_V_vmux_QVV(q64, Q6_V_valign_VVR(v1, v0, o + 4), x);
    x            = Q6_V_vmux_QVV(q32, Q6_V_valign_VVR(v1, v0, o + 2), x);
    return Q6_V_vxor_VV(x, Q6_Vb_vsplat_R(0x80));
}

// K tiles of 64 rows: tiles[kt * 16 + half * 8 + g] = bytes 4g..4g+3 of block kt of rows half * 32 + 0..31
static void fa_few_prep_k(const uint8_t * restrict raw, uint32_t stride, uint32_t n_kt, HVX_Vector * restrict tiles,
                          HVX_Vector * restrict tmp) {
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);

    for (uint32_t v = 0; v < n_kt / 4; v++) {
        for (uint32_t half = 0; half < 2; half++) {
            const uint8_t * restrict rows = raw + (size_t) half * 32 * stride;
            // transpose 32 x 32 words with 5 perfect shuffles of the rows: 3 on 8 rows at a time, then 2 on 4
            for (uint32_t j = 0; j < 4; j++) {
                HVX_Vector x[8];
                #pragma unroll
                for (uint32_t m = 0; m < 8; m++) {
                    x[m] = fa_few_unpack_u8(rows + (size_t) (j + 4 * m) * stride, v, q32, q64, q96);
                }
                HVX_VectorPair a[4], b[4], c[4];
                #pragma unroll
                for (uint32_t m = 0; m < 4; m++) a[m] = Q6_W_vshuff_VVR(x[m + 4], x[m], -4);
                b[0] = Q6_W_vshuff_VVR(Q6_V_lo_W(a[2]), Q6_V_lo_W(a[0]), -4);
                b[1] = Q6_W_vshuff_VVR(Q6_V_hi_W(a[2]), Q6_V_hi_W(a[0]), -4);
                b[2] = Q6_W_vshuff_VVR(Q6_V_lo_W(a[3]), Q6_V_lo_W(a[1]), -4);
                b[3] = Q6_W_vshuff_VVR(Q6_V_hi_W(a[3]), Q6_V_hi_W(a[1]), -4);
                c[0] = Q6_W_vshuff_VVR(Q6_V_lo_W(b[2]), Q6_V_lo_W(b[0]), -4);
                c[1] = Q6_W_vshuff_VVR(Q6_V_hi_W(b[2]), Q6_V_hi_W(b[0]), -4);
                c[2] = Q6_W_vshuff_VVR(Q6_V_lo_W(b[3]), Q6_V_lo_W(b[1]), -4);
                c[3] = Q6_W_vshuff_VVR(Q6_V_hi_W(b[3]), Q6_V_hi_W(b[1]), -4);
                #pragma unroll
                for (uint32_t m = 0; m < 4; m++) {
                    tmp[8 * j + 2 * m + 0] = Q6_V_lo_W(c[m]);
                    tmp[8 * j + 2 * m + 1] = Q6_V_hi_W(c[m]);
                }
            }
            HVX_Vector * restrict out = tiles + (size_t) v * 64 + half * 8;
            for (uint32_t j = 0; j < 8; j++) {
                const HVX_VectorPair a0 = Q6_W_vshuff_VVR(tmp[j + 16], tmp[j], -4);
                const HVX_VectorPair a1 = Q6_W_vshuff_VVR(tmp[j + 24], tmp[j + 8], -4);
                const HVX_VectorPair b0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a1), Q6_V_lo_W(a0), -4);
                const HVX_VectorPair b1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a1), Q6_V_hi_W(a0), -4);
                // words 4j..4j+3 of the rows: block w / 8, group w % 8
                HVX_Vector * restrict o = out + (j >> 1) * 16 + (j & 1) * 4;
                o[0] = Q6_V_lo_W(b0);
                o[1] = Q6_V_hi_W(b0);
                o[2] = Q6_V_lo_W(b1);
                o[3] = Q6_V_hi_W(b1);
            }
        }
    }
}

// V rows for 4-way byte products: out[b * 32 + rg] = 32 x 4 bytes of block b of the rows rg, rg + 64, rg + 32, rg + 96, the
// order in which the weights are packed
static void fa_few_prep_v(const uint8_t * restrict raw, uint32_t stride, uint32_t n_b, HVX_Vector * restrict out) {
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);

    for (uint32_t v = 0; v < n_b / 4; v++) {
        HVX_Vector * restrict o = out + (size_t) v * 128;
        for (uint32_t rg = 0; rg < 32; rg++) {
            const uint8_t * restrict r = raw + (size_t) rg * stride;
            const HVX_Vector x0 = fa_few_unpack_u8(r, v, q32, q64, q96);
            const HVX_Vector x1 = fa_few_unpack_u8(r + 64 * (size_t) stride, v, q32, q64, q96);
            const HVX_Vector x2 = fa_few_unpack_u8(r + 32 * (size_t) stride, v, q32, q64, q96);
            const HVX_Vector x3 = fa_few_unpack_u8(r + 96 * (size_t) stride, v, q32, q64, q96);
            const HVX_VectorPair a = Q6_W_vshuff_VVR(x2, x0, -1);
            const HVX_VectorPair b = Q6_W_vshuff_VVR(x3, x1, -1);
            const HVX_VectorPair c = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -1);
            const HVX_VectorPair d = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -1);
            o[rg +  0] = Q6_V_lo_W(c);
            o[rg + 32] = Q6_V_hi_W(c);
            o[rg + 64] = Q6_V_lo_W(d);
            o[rg + 96] = Q6_V_hi_W(d);
        }
    }
}

// ---- scores ----

#define FA_FEW_MAC(i0, i1, i2, i3, v_k, g)              \
    i0 = Q6_Vw_vrmpyacc_VwVubRb(i0, v_k, a->w[0][g]);   \
    i1 = Q6_Vw_vrmpyacc_VwVubRb(i1, v_k, a->w[1][g]);   \
    i2 = Q6_Vw_vrmpyacc_VwVubRb(i2, v_k, a->w[2][g]);   \
    i3 = Q6_Vw_vrmpyacc_VwVubRb(i3, v_k, a->w[3][g]);

// Scores of 4 query rows with 64 KV rows (log2 units), minus the offset of each query: v_neg_off in, qf32 sums of rows 0..31
// and 32..63 out
static inline void fa_few_scores(const HVX_Vector * restrict tiles, const HVX_Vector * restrict scales, uint32_t n_kt,
                                 const struct hvx_mm_few_act * restrict a, const HVX_Vector * restrict v_neg_off,
                                 HVX_VectorPair * restrict v_out) {
    HVX_Vector l0 = v_neg_off[0], l1 = v_neg_off[1], l2 = v_neg_off[2], l3 = v_neg_off[3];
    HVX_Vector h0 = l0, h1 = l1, h2 = l2, h3 = l3;

    for (uint32_t kt = 0; kt < n_kt; kt++, a++, tiles += 16) {
        const HVX_Vector c0 = Q6_V_vsplat_R(a->corr[0][0] + a->corr[0][1]);
        const HVX_Vector c1 = Q6_V_vsplat_R(a->corr[1][0] + a->corr[1][1]);
        const HVX_Vector c2 = Q6_V_vsplat_R(a->corr[2][0] + a->corr[2][1]);
        const HVX_Vector c3 = Q6_V_vsplat_R(a->corr[3][0] + a->corr[3][1]);
        HVX_Vector i0 = c0, i1 = c1, i2 = c2, i3 = c3, j0 = c0, j1 = c1, j2 = c2, j3 = c3;
        #pragma unroll
        for (uint32_t g = 0; g < 8; g++) {
            const HVX_Vector k = tiles[g];
            FA_FEW_MAC(i0, i1, i2, i3, k, g);
        }
        #pragma unroll
        for (uint32_t g = 0; g < 8; g++) {
            const HVX_Vector k = tiles[8 + g];
            FA_FEW_MAC(j0, j1, j2, j3, k, g);
        }
        const HVX_Vector s = scales[kt];
        #define FA_FEW_ADD(l, h, i, j, r) {                                                                                   \
            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(s, Q6_V_vsplat_R(a->so[r]));                                         \
            l = Q6_Vqf32_vadd_Vqf32Vqf32(l, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p))));      \
            h = Q6_Vqf32_vadd_Vqf32Vqf32(h, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(j), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)))); }
        FA_FEW_ADD(l0, h0, i0, j0, 0);
        FA_FEW_ADD(l1, h1, i1, j1, 1);
        FA_FEW_ADD(l2, h2, i2, j2, 2);
        FA_FEW_ADD(l3, h3, i3, j3, 3);
        #undef FA_FEW_ADD
    }
    v_out[0] = Q6_W_vcombine_VV(h0, l0);
    v_out[1] = Q6_W_vcombine_VV(h1, l1);
    v_out[2] = Q6_W_vcombine_VV(h2, l2);
    v_out[3] = Q6_W_vcombine_VV(h3, l3);
}

// Scores of 4 query rows with n64 x 64 KV rows: s[q * s_stride + i]. v_cap: +max where the row may be seen, FA_FEW_MASKED where
// not; v_max: running maximum of each query row
static void fa_few_score_rows(const HVX_Vector * restrict tiles, const HVX_Vector * restrict scales, uint32_t n_kt, uint32_t n64,
                              const struct hvx_mm_few_act * restrict act, const HVX_Vector * restrict v_neg_off,
                              const HVX_Vector * const * restrict v_cap, HVX_Vector * restrict s, uint32_t s_stride,
                              HVX_Vector * restrict v_max) {
    for (uint32_t i = 0; i < n64; i++, tiles += 16 * n_kt, scales += n_kt) {
        HVX_VectorPair p[4];
        fa_few_scores(tiles, scales, n_kt, act, v_neg_off, p);
        #pragma unroll
        for (uint32_t q = 0; q < 4; q++) {
            const HVX_Vector x = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Wqf32(p[q]), v_cap[q][i]);
            s[q * s_stride + i] = x;
            v_max[q]            = Q6_Vhf_vmax_VhfVhf(v_max[q], x);
        }
    }
}

// ---- softmax weights ----

// 2^x for x <= 0 (fp16) as Q15
static inline HVX_Vector fa_few_exp2_q15(HVX_Vector x) {
    // |x| capped below 16, times 1024 (+10 in the exponent), as integer
    const HVX_Vector z = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7fff)), Q6_Vh_vsplat_R(0x4bff));
    const HVX_Vector t = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(z, Q6_Vh_vsplat_R(0x2800)));
    const HVX_Vector f = Q6_Vh_vasl_VhR(Q6_V_vand_VV(t, Q6_Vh_vsplat_R(0x03ff)), 5);  // Q15
    // 1 - f * (C1 - f * (C2 - f * C3))
    HVX_Vector y = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(FA_FEW_EXP2_C2), Q6_Vh_vmpy_VhRh_s1_rnd_sat(f, FA_FEW_EXP2_C3 * 0x10001));
    y            = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(FA_FEW_EXP2_C1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(y, f));
    y            = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x7fff), Q6_Vh_vmpy_VhVh_s1_rnd_sat(y, f));
    return Q6_Vh_vlsr_VhVh(y, Q6_Vuh_vlsr_VuhR(t, 10));
}

// Maximum of each of 4 vectors of int16: [m0, m1, m2, m3] repeated
static inline HVX_Vector fa_few_max4_i16(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(b, a, -2);
    const HVX_VectorPair cd = Q6_W_vshuff_VVR(d, c, -2);
    const HVX_VectorPair x  = Q6_W_vshuff_VVR(Q6_Vh_vmax_VhVh(Q6_V_lo_W(cd), Q6_V_hi_W(cd)), Q6_Vh_vmax_VhVh(Q6_V_lo_W(ab), Q6_V_hi_W(ab)), -4);
    HVX_Vector m = Q6_Vh_vmax_VhVh(Q6_V_lo_W(x), Q6_V_hi_W(x));
    m = Q6_Vh_vmax_VhVh(m, Q6_V_vror_VR(m, 64));
    m = Q6_Vh_vmax_VhVh(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vh_vmax_VhVh(m, Q6_V_vror_VR(m, 16));
    return Q6_Vh_vmax_VhVh(m, Q6_V_vror_VR(m, 8));
}

// Maximum of each of 4 vectors of fp16: [m0, m1, m2, m3] repeated
static inline HVX_Vector fa_few_max4(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(b, a, -2);
    const HVX_VectorPair cd = Q6_W_vshuff_VVR(d, c, -2);
    const HVX_VectorPair x  = Q6_W_vshuff_VVR(Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(cd), Q6_V_hi_W(cd)), Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(ab), Q6_V_hi_W(ab)), -4);
    HVX_Vector m = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(x), Q6_V_hi_W(x));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 64));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 16));
    return Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 8));
}

// Sums of the words of 4 vectors: [s0, s1, s2, s3] repeated
static inline HVX_Vector fa_few_sum4(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(b, a, -4);
    const HVX_VectorPair cd = Q6_W_vshuff_VVR(d, c, -4);
    const HVX_VectorPair x  = Q6_W_vshuff_VVR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(cd), Q6_V_hi_W(cd)), Q6_Vw_vadd_VwVw(Q6_V_lo_W(ab), Q6_V_hi_W(ab)), -8);
    HVX_Vector s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(x), Q6_V_hi_W(x));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 64));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 32));
    return Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
}

// Softmax weights of 4 query rows for a block of 128 KV rows
// s: scores; v_scale[b][2]: scales of the V rows relative to the block maximum, 255 * 128 = 1
// w[b * 4 + q]: weight x scale as unsigned bytes in the row group order of fa_few_prep_v(), times 2^w_shift[b][q] to use their range
// (the row with the largest weight often has small values, e.g. the first token)
// w_sum[b][q]: their sums, p_sum[q]: sum of the Q15 weights, m[q]: score maximum of the block (weights are relative to it)
static void fa_few_weights(const HVX_Vector * restrict s, uint32_t s_stride, const HVX_Vector (* restrict v_scale)[2], uint32_t n_b,
                           HVX_Vector * restrict w, HVX_Vector * restrict w_shift, HVX_Vector * restrict w_sum,
                           HVX_Vector * restrict p_sum, HVX_Vector * restrict m) {
    HVX_Vector sm[4], p[4][2];
    #pragma unroll
    for (uint32_t q = 0; q < 4; q++) sm[q] = Q6_Vhf_vmax_VhfVhf(s[q * s_stride], s[q * s_stride + 1]);
    const HVX_Vector v_m = fa_few_max4(sm[0], sm[1], sm[2], sm[3]);
    *m = v_m;

    HVX_Vector ps[4];
    #pragma unroll
    for (uint32_t q = 0; q < 4; q++) {
        const HVX_Vector v_mq = hvx_vec_repl_f16(Q6_V_vror_VR(v_m, 2 * q));
        p[q][0] = fa_few_exp2_q15(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s[q * s_stride + 0], v_mq)));
        p[q][1] = fa_few_exp2_q15(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s[q * s_stride + 1], v_mq)));
        ps[q]   = Q6_Vw_vdmpyacc_VwVhRb(Q6_Vw_vdmpy_VhRb(p[q][0], 0x01010101), p[q][1], 0x01010101);
    }
    *p_sum = fa_few_sum4(ps[0], ps[1], ps[2], ps[3]);

    for (uint32_t b = 0; b < n_b; b++) {
        HVX_Vector ws[4], x[4][2];
        #pragma unroll
        for (uint32_t q = 0; q < 4; q++) {
            x[q][0] = Q6_Vh_vmpy_VhVh_s1_rnd_sat(p[q][0], v_scale[b][0]);
            x[q][1] = Q6_Vh_vmpy_VhVh_s1_rnd_sat(p[q][1], v_scale[b][1]);
        }
        const HVX_Vector v_x = fa_few_max4_i16(Q6_Vh_vmax_VhVh(x[0][0], x[0][1]), Q6_Vh_vmax_VhVh(x[1][0], x[1][1]),
                                               Q6_Vh_vmax_VhVh(x[2][0], x[2][1]), Q6_Vh_vmax_VhVh(x[3][0], x[3][1]));
        const HVX_Vector v_n = Q6_Vh_vmin_VhVh(Q6_Vh_vnormamt_Vh(v_x), Q6_Vh_vsplat_R(7));  // 7: x is below 256
        w_shift[b] = v_n;
        #pragma unroll
        for (uint32_t q = 0; q < 4; q++) {
            const HVX_Vector n = hvx_vec_repl_f16(Q6_V_vror_VR(v_n, 2 * q));
            // the shift interleaves its inputs: even bytes from rows 0..63, odd bytes from rows 64..127
            const HVX_Vector y = Q6_Vub_vasr_VhVhR_rnd_sat(Q6_Vh_vasl_VhVh(x[q][1], n), Q6_Vh_vasl_VhVh(x[q][0], n), 7);
            w[b * 4 + q] = y;
            ws[q]        = Q6_Vuw_vrmpy_VubRub(y, 0x01010101);
        }
        w_sum[b] = fa_few_sum4(ws[0], ws[1], ws[2], ws[3]);
    }
}

// ---- output ----

// out[q] += (sum over 128 rows of w * v) * f[q] for block b of the V rows; v8: 32 row groups of unsigned bytes (+128),
// w: bytes of 4 query rows, w_sum: their sums
static void fa_few_output(const HVX_Vector * restrict v8, const uint64_t * restrict w, const int32_t * restrict w_sum,
                          const float * restrict f, HVX_Vector * const * restrict out) {
    const uint64_t * restrict w0 = w;
    const uint64_t * restrict w1 = w + 16;
    const uint64_t * restrict w2 = w + 32;
    const uint64_t * restrict w3 = w + 48;
    HVX_Vector i0 = Q6_V_vsplat_R(-128 * w_sum[0]);
    HVX_Vector i1 = Q6_V_vsplat_R(-128 * w_sum[1]);
    HVX_Vector i2 = Q6_V_vsplat_R(-128 * w_sum[2]);
    HVX_Vector i3 = Q6_V_vsplat_R(-128 * w_sum[3]);
    for (uint32_t rg = 0; rg < 16; rg++) {
        const HVX_Vector va = *v8++;
        const HVX_Vector vb = *v8++;
        const uint64_t   d0 = *w0++, d1 = *w1++, d2 = *w2++, d3 = *w3++;
        i0 = Q6_Vuw_vrmpyacc_VuwVubRub(i0, va, (uint32_t) d0);
        i1 = Q6_Vuw_vrmpyacc_VuwVubRub(i1, va, (uint32_t) d1);
        i2 = Q6_Vuw_vrmpyacc_VuwVubRub(i2, va, (uint32_t) d2);
        i3 = Q6_Vuw_vrmpyacc_VuwVubRub(i3, va, (uint32_t) d3);
        i0 = Q6_Vuw_vrmpyacc_VuwVubRub(i0, vb, (uint32_t) (d0 >> 32));
        i1 = Q6_Vuw_vrmpyacc_VuwVubRub(i1, vb, (uint32_t) (d1 >> 32));
        i2 = Q6_Vuw_vrmpyacc_VuwVubRub(i2, vb, (uint32_t) (d2 >> 32));
        i3 = Q6_Vuw_vrmpyacc_VuwVubRub(i3, vb, (uint32_t) (d3 >> 32));
    }
    #define FA_FEW_ACC(q, i) \
        *out[q] = Q6_Vqf32_vadd_Vqf32Vqf32(*out[q], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i), Q6_V_vsplat_R(((const int32_t *) f)[q])));
    FA_FEW_ACC(0, i0);
    FA_FEW_ACC(1, i1);
    FA_FEW_ACC(2, i2);
    FA_FEW_ACC(3, i3);
    #undef FA_FEW_ACC
}


// ---- one KV head ----

struct fa_few_context {
    const struct htp_tensor * q;
    const struct htp_tensor * k;
    const struct htp_tensor * v;
    const struct htp_tensor * dst;
    uint32_t           n_tokens;
    uint32_t           n_heads;       // query heads per KV head
    uint32_t           n_blocks;      // blocks of FA_FEW_BLOCK KV rows
    float              scale;         // of the scores, in log2 units
    const HVX_Vector * v_cap;         // [n_tokens][n_blocks * 2], see fa_few_score_rows()
    uint8_t *          vtcm;          // fa_few_vtcm_size() per thread
    size_t             vtcm_per_hvx;
    struct fa_few_ddr * ddr;          // [n_hvx]
};

// Read with scalar loads: in DDR (L2)
struct fa_few_ddr {
    struct hvx_mm_few_act act[FA_FEW_MAX_Q / 4 * (FA_FEW_MAX_DIM / 32)];
    HVX_Vector w[FA_FEW_MAX_Q / 4][FA_FEW_MAX_DIM / 32 * 4];
    HVX_Vector w_sum[FA_FEW_MAX_Q / 4][FA_FEW_MAX_DIM / 32];
    HVX_Vector w_shift[FA_FEW_MAX_DIM / 32];
    int16_t    shift[FA_FEW_MAX_DIM / 32][64] __attribute__((aligned(128)));
    HVX_Vector v_scale[FA_FEW_MAX_DIM / 32][2];
    HVX_Vector v_neg_off[FA_FEW_MAX_Q];
    HVX_Vector v_max[FA_FEW_MAX_Q];
    HVX_Vector tiled[4 * 9];
    float      f[FA_FEW_MAX_DIM / 32][32] __attribute__((aligned(128)));
    int32_t    p_sum[32]  __attribute__((aligned(128)));
    __fp16     m_blk[64]  __attribute__((aligned(128)));
    __fp16     m_all[64]  __attribute__((aligned(128)));
    float      norm[32]   __attribute__((aligned(128)));
    __fp16     v_unit[64] __attribute__((aligned(128)));
};

static inline uint32_t fa_few_raw_stride(uint32_t dim) {
    return hex_round_up(dim / 32 * 34, 128);
}

static inline size_t fa_few_vtcm_size(uint32_t dk, uint32_t dv, uint32_t n_q, uint32_t n_blocks) {
    const uint32_t dim = MAX(dk, dv);
    const uint32_t n_r = hex_round_up(n_q, 4);
    return 2 * FA_FEW_BLOCK * (size_t) fa_few_raw_stride(dim)  // raw rows, double buffer
         + dim / 32 * 32 * 128                                 // K tiles or V row groups
         + 32 * 128                                            // K transposition
         + dim / 32 * 2 * 128                                  // Q8_0 scales
         + (size_t) n_q * dim * sizeof(float)                  // query rows, later output rows
         + (size_t) n_r * (dv / 32) * 128                      // output sums
         + (size_t) n_r * n_blocks * 2 * 128;                  // scores
}

// The Q8_0 scales of 64 rows, for all blocks of the rows: dst[b * 2] (row i in halfword 2i, row 32 + i in halfword 2i + 1)
static inline void fa_few_gather_scales(const uint8_t * restrict raw, uint32_t stride, uint32_t n_b, uint32_t dst_stride,
                                        HVX_Vector v_off, HVX_Vector * restrict dst) {
    for (uint32_t b = 0; b < n_b; b++) {
        Q6_vgather_ARMVh(dst + b * dst_stride, (size_t) (raw + b * 34), 64 * stride - 1, v_off);
    }
}

static inline HVX_Vector fa_few_scale_offsets(uint32_t stride) {
    uint16_t off[64] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32; i++) {
        off[2 * i + 0] = (uint16_t) (i * stride);
        off[2 * i + 1] = (uint16_t) ((32 + i) * stride);
    }
    return *(const HVX_Vector *) off;
}

// ggml never writes negative Q8_0 scales, but they are valid: move the sign to the values
static __attribute__((noinline)) void fa_few_abs_scales(uint8_t * raw, uint32_t stride, uint32_t n_b, uint32_t n_rows) {
    for (uint32_t r = 0; r < n_rows; r++) {
        for (uint32_t b = 0; b < n_b; b++) {
            uint8_t * p = raw + (size_t) r * stride + b * 34;
            if (p[1] & 0x80) {
                p[1] &= 0x7f;
                for (uint32_t i = 0; i < 32; i++) {
                    const int8_t x = (int8_t) p[2 + i];
                    p[2 + i] = (uint8_t) (x == -128 ? 127 : -x);
                }
            }
        }
    }
}

// The rest of the last block: rows that do not exist must not take part in the maximum of the scales
static inline void fa_few_clear_rows(uint8_t * raw, uint32_t stride, uint32_t n_rows) {
    for (HVX_Vector * p = (HVX_Vector *) (raw + (size_t) n_rows * stride); p < (HVX_Vector *) (raw + FA_FEW_BLOCK * (size_t) stride); p++) {
        *p = Q6_V_vzero();
    }
}

static inline bool fa_few_any_negative(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return (Q6_R_vextract_VR(v, 0) & 0x80008000) != 0;
}

static void fa_few_kv_head(const struct fa_few_context * ctx, dma_queue * dma_q, uint32_t ith, uint32_t kh) {
    const struct htp_tensor * q = ctx->q;
    const struct htp_tensor * k = ctx->k;
    const struct htp_tensor * v = ctx->v;
    struct fa_few_ddr * restrict ddr = ctx->ddr + ith;

    const uint32_t dk = k->ne[0], dv = v->ne[0], n_kt = dk / 32, n_b = dv / 32;
    const uint32_t n_t = ctx->n_tokens, n_h = ctx->n_heads, n_q = n_t * n_h, n_groups = (n_q + 3) / 4;
    const uint32_t n_blocks = ctx->n_blocks, n64 = n_blocks * 2;
    const uint32_t k_stride = fa_few_raw_stride(dk), v_stride = fa_few_raw_stride(dv), dim = MAX(dk, dv);

    uint8_t * p = ctx->vtcm + ctx->vtcm_per_hvx * ith;
    uint8_t * raw[2];
    raw[0] = p;                                    p += FA_FEW_BLOCK * (size_t) fa_few_raw_stride(dim);
    raw[1] = p;                                    p += FA_FEW_BLOCK * (size_t) fa_few_raw_stride(dim);
    HVX_Vector * tiles  = (HVX_Vector *) p;        p += dim / 32 * 32 * 128;
    HVX_Vector * tmp    = (HVX_Vector *) p;        p += 32 * 128;
    HVX_Vector * scales = (HVX_Vector *) p;        p += dim / 32 * 2 * 128;
    uint8_t *    rows   = p;                       p += (size_t) n_q * dim * sizeof(float);
    HVX_Vector * out    = (HVX_Vector *) p;        p += (size_t) n_groups * 4 * n_b * 128;
    HVX_Vector * s      = (HVX_Vector *) p;

    // Block i of the scores pass reads K, block n_blocks + i of the output pass V, always two ahead
    #define FA_FEW_PUSH(step, buf) {                                                                                         \
        const struct htp_tensor * t_ = (step) < n_blocks ? k : v;                                                             \
        const uint32_t b_ = (step) < n_blocks ? (step) : (step) - n_blocks;                                                   \
        const dma_addr_t a_ = (dma_addr_t) t_->data + (dma_addr_t) b_ * FA_FEW_BLOCK * t_->nb[1] + (dma_addr_t) kh * t_->nb[2]; \
        dma_queue_push(dma_q, dma_make_data(buf, a_), (step) < n_blocks ? k_stride : v_stride, t_->nb[1], t_->ne[0] / 32 * 34, \
                       MIN(FA_FEW_BLOCK, t_->ne[1] - b_ * FA_FEW_BLOCK)); }

    // Queries: row h * n_tokens + t, 4 rows (a head) per group
    const bool     q_f16   = q->type == HTP_TYPE_F16;
    const uint32_t q_size  = dk * (q_f16 ? sizeof(__fp16) : sizeof(float));
    for (uint32_t t = 0; t < n_t; t++) {
        const dma_addr_t src = (dma_addr_t) q->data + (dma_addr_t) t * q->nb[1] + (dma_addr_t) kh * n_h * q->nb[2];
        dma_queue_push(dma_q, dma_make_data(rows + (size_t) t * q_size, src), n_t * q_size, q->nb[2], q_size, n_h);
    }
    FA_FEW_PUSH(0, raw[0]);
    FA_FEW_PUSH(1, raw[1]);
    for (uint32_t t = 0; t < n_t; t++) {
        dma_queue_pop(dma_q);
    }
    if (n_q % 4) {
        memset(ddr->act + (n_groups - 1) * n_kt, 0, n_kt * sizeof(struct hvx_mm_few_act));  // missing rows of the last group
    }
    for (uint32_t r = 0; r < n_q; r++) {
        struct hvx_mm_few_act * act = ddr->act + r / 4 * n_kt;
        for (uint32_t c = 0; c < dk / 128; c++) {
            uint8_t * x = rows + (size_t) r * q_size + c * (q_size / (dk / 128));
            if (q_f16) {
                quantize_block_f16_q8_0_tiled((const __fp16 *) x, (uint8_t *) ddr->tiled);
            } else {
                quantize_block_f32_q8_0_tiled((float *) x, (uint8_t *) ddr->tiled);
            }
            hvx_mm_few_pack(act + c * 4, r % 4, (const uint8_t *) ddr->tiled, 1152, 128);
        }
        for (uint32_t kt = 0; kt < n_kt; kt++) {
            union { __fp16 f[2]; uint32_t w; } so = { .w = act[kt].so[r % 4] };
            so.f[0] = so.f[1] = (__fp16) ((float) so.f[0] * ctx->scale);
            act[kt].so[r % 4] = so.w;
        }
    }

    const HVX_Vector v_masked = Q6_Vh_vsplat_R(FA_FEW_MASKED);
    const HVX_Vector v_zero   = Q6_V_vzero();
    for (uint32_t r = 0; r < n_groups * 4; r++) {
        ddr->v_max[r] = v_masked;
        for (uint32_t b = 0; b < n_b; b++) out[r * n_b + b] = v_zero;
    }

    // 1. Scores
    const HVX_Vector v_off_k = fa_few_scale_offsets(k_stride);
    for (uint32_t blk = 0; blk < n_blocks; blk++) {
        uint8_t * r = (uint8_t *) dma_queue_pop(dma_q).dst;
        if (blk + 1 == n_blocks) fa_few_clear_rows(r, k_stride, k->ne[1] - blk * FA_FEW_BLOCK);
        for (uint32_t i = 0; i < 2; i++) {
            fa_few_gather_scales(r + i * 64 * (size_t) k_stride, k_stride, n_kt, 1, v_off_k, scales + i * n_kt);
            fa_few_prep_k(r + i * 64 * (size_t) k_stride, k_stride, n_kt, tiles + i * 16 * n_kt, tmp);
        }
        hvx_gather_sync(scales + 2 * n_kt - 1);
        if (blk == 0) {
            // fp16 is most precise close to 0: use the maximum over the first rows, where heads often park their attention, as origin
            const HVX_Vector v_no_off[4] = { v_zero, v_zero, v_zero, v_zero };
            for (uint32_t g = 0; g < n_groups; g++) {
                HVX_VectorPair sc[4];
                fa_few_scores(tiles, scales, n_kt, ddr->act + g * n_kt, v_no_off, sc);
                for (uint32_t i = 0; i < 4; i++) {
                    const HVX_Vector m = hvx_vec_reduce_max_f32(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sc[i])), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sc[i]))));
                    ddr->v_neg_off[g * 4 + i] = Q6_Vqf32_vsub_VsfVsf(v_zero, hvx_vec_repl_f32(m));
                }
            }
        }
        for (uint32_t g = 0; g < n_groups; g++) {
            const HVX_Vector * cap[4];
            for (uint32_t i = 0; i < 4; i++) cap[i] = ctx->v_cap + (size_t) ((g * 4 + i) % n_t) * n64 + blk * 2;
            fa_few_score_rows(tiles, scales, n_kt, 2, ddr->act + g * n_kt, ddr->v_neg_off + g * 4, cap,
                              s + (size_t) g * 4 * n64 + blk * 2, n64, ddr->v_max + g * 4);
        }
        if (blk + 2 < n_blocks * 2) {
            FA_FEW_PUSH(blk + 2, r);
        }
    }
    for (uint32_t g = 0; g < n_groups; g++) {
        hvx_vec_store_u(ddr->m_all + g * 4, 4 * sizeof(__fp16), fa_few_max4(ddr->v_max[g * 4], ddr->v_max[g * 4 + 1], ddr->v_max[g * 4 + 2], ddr->v_max[g * 4 + 3]));
    }
    const HVX_Vector v_m_all = Q6_V_lo_W(hvx_vec_f16_to_f32(*(const HVX_Vector *) ddr->m_all));

    // 2. Output
    const HVX_Vector v_off_v = fa_few_scale_offsets(v_stride);
    const HVX_Vector v_one   = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       v_norm  = v_zero;  // qf32 sums of the Q15 weights
    for (uint32_t blk = 0; blk < n_blocks; blk++) {
        uint8_t * r = (uint8_t *) dma_queue_pop(dma_q).dst;
        if (blk + 1 == n_blocks) fa_few_clear_rows(r, v_stride, v->ne[1] - blk * FA_FEW_BLOCK);
        for (uint32_t i = 0; i < 2; i++) {
            fa_few_gather_scales(r + i * 64 * (size_t) v_stride, v_stride, n_b, 2, v_off_v, scales + i);
        }
        hvx_gather_sync(scales + 2 * n_b - 1);
        HVX_Vector v_any = v_zero;
        for (uint32_t b = 0; b < 2 * n_b; b++) v_any = Q6_V_vor_VV(v_any, scales[b]);
        if (__builtin_expect(fa_few_any_negative(v_any), 0)) {
            fa_few_abs_scales(r, v_stride, n_b, FA_FEW_BLOCK);
            for (uint32_t b = 0; b < 2 * n_b; b++) scales[b] = Q6_V_vand_VV(scales[b], Q6_Vh_vsplat_R(0x7fff));
        }
        // scales relative to the maximum of the block
        for (uint32_t b = 0; b < n_b; b += 4) {
            hvx_vec_store_u(ddr->v_unit + b, 4 * sizeof(__fp16),
                fa_few_max4(Q6_Vhf_vmax_VhfVhf(scales[2 * b + 0], scales[2 * b + 1]), Q6_Vhf_vmax_VhfVhf(scales[2 * b + 2], scales[2 * b + 3]),
                            Q6_Vhf_vmax_VhfVhf(scales[2 * b + 4], scales[2 * b + 5]), Q6_Vhf_vmax_VhfVhf(scales[2 * b + 6], scales[2 * b + 7])));
        }
        for (uint32_t b = 0; b < n_b; b++) {
            const float      unit = (float) ddr->v_unit[b];
            const HVX_Vector v_f  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(unit > 0.0f ? 32640.0f / unit : 0.0f), v_zero);
            for (uint32_t i = 0; i < 2; i++) {
                const HVX_VectorPair x = Q6_Wqf32_vmpy_VhfVhf(scales[2 * b + i], v_one);
                ddr->v_scale[b][i] = hvx_vec_i16_from_hf_rnd_sat(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                    Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(x), v_f), Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(x), v_f))));
            }
        }
        fa_few_prep_v(r, v_stride, n_b, tiles);

        for (uint32_t g = 0; g < n_groups; g++) {
            HVX_Vector v_p, v_m;
            fa_few_weights(s + (size_t) g * 4 * n64 + blk * 2, n64, (const HVX_Vector (*)[2]) ddr->v_scale, n_b, ddr->w[g], ddr->w_shift, ddr->w_sum[g], &v_p, &v_m);
            for (uint32_t b = 0; b < n_b; b++) {
                *(uint64_t *) (ddr->shift[b] + g * 4) = *(const uint64_t *) &ddr->w_shift[b];
            }
            hvx_vec_store_u(ddr->p_sum + g * 4, 4 * sizeof(int32_t), v_p);
            hvx_vec_store_u(ddr->m_blk + g * 4, 4 * sizeof(__fp16), v_m);
        }
        // the weights are relative to the maximum of the block: 2^(block maximum - maximum) brings them together
        const HVX_Vector v_d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(hvx_vec_f16_to_f32(*(const HVX_Vector *) ddr->m_blk)), v_m_all));
        const HVX_Vector v_e = hvx_vec_exp_f32(hvx_vec_mul_f32_f32(v_d, hvx_vec_splat_f32(0.69314718f)));
        v_norm = Q6_Vqf32_vadd_Vqf32Vqf32(v_norm, Q6_Vqf32_vmpy_VsfVsf(v_e, Q6_Vsf_equals_Vw(*(const HVX_Vector *) ddr->p_sum)));
        for (uint32_t b = 0; b < n_b; b++) {
            // 2^-shift as fp32
            const HVX_Vector v_n = Q6_V_lo_W(Q6_Ww_vunpack_Vh(*(const HVX_Vector *) ddr->shift[b]));
            const HVX_Vector v_2 = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(127), v_n), 23);
            *(HVX_Vector *) ddr->f[b] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(v_e, v_2), hvx_vec_splat_f32((float) ddr->v_unit[b] * (1.0f / 255.0f)));
        }
        for (uint32_t g = 0; g < n_groups; g++) {
            for (uint32_t b = 0; b < n_b; b++) {
                HVX_Vector * o = out + (size_t) g * 4 * n_b + b;
                HVX_Vector * const outs[4] = { o, o + n_b, o + 2 * n_b, o + 3 * n_b };
                fa_few_output(tiles + b * 32, (const uint64_t *) (ddr->w[g] + b * 4), (const int32_t *) &ddr->w_sum[g][b], ddr->f[b] + g * 4, outs);
            }
        }
        if (blk + 2 < n_blocks) {
            FA_FEW_PUSH(n_blocks + blk + 2, r);
        }
    }
    #undef FA_FEW_PUSH

    // 3. Normalize and store
    *(HVX_Vector *) ddr->norm = Q6_Vsf_equals_Vqf32(v_norm);
    const bool     o_f16  = ctx->dst->type == HTP_TYPE_F16;
    const uint32_t o_size = dv * (o_f16 ? sizeof(__fp16) : sizeof(float));
    for (uint32_t r = 0; r < n_q; r++) {
        const bool       seen = ddr->m_all[r] > (__fp16) -65504.0f && ddr->norm[r] > 0.0f;  // else no row may be seen
        const HVX_Vector v_f  = hvx_vec_splat_f32(seen ? 32768.0f / ddr->norm[r] : 0.0f);
        HVX_Vector *     dst  = (HVX_Vector *) (rows + (size_t) r * o_size);
        if (o_f16) {
            for (uint32_t b = 0; b < n_b; b += 2) {
                dst[b / 2] = hvx_vec_f32_to_f16(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(out[r * n_b + b]), v_f),
                                                hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(out[r * n_b + b + 1]), v_f));
            }
        } else {
            for (uint32_t b = 0; b < n_b; b++) {
                dst[b] = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(out[r * n_b + b]), v_f);
            }
        }
    }
    for (uint32_t t = 0; t < n_t; t++) {
        const dma_addr_t dst = (dma_addr_t) ctx->dst->data + (dma_addr_t) kh * n_h * ctx->dst->nb[1] + (dma_addr_t) t * ctx->dst->nb[2];
        dma_queue_push(dma_q, dma_make_data(dst, rows + (size_t) t * o_size), ctx->dst->nb[1], n_t * o_size, o_size, n_h);
    }
    dma_queue_flush(dma_q);
}

// Mask rows in VTCM -> v_cap (see fa_few_score_rows()). Returns false if the mask is not made of 0 and -inf.
static bool fa_few_prep_mask(HVX_Vector * v_cap, uint32_t n_tokens, uint32_t n64, uint32_t n_kv) {
    const HVX_Vector v_abs = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_bad = Q6_V_vzero();
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t i = 0; i < n64; i++) {
            const uint32_t   n   = n_kv > i * 64 ? MIN(64, n_kv - i * 64) : 0;
            HVX_VectorPred   q   = n == 64 ? Q6_Q_vcmp_eq_VbVb(v_abs, v_abs) : Q6_Q_vsetq_R(n * 2);
            const HVX_Vector m   = Q6_V_vmux_QVV(q, v_cap[t * n64 + i], Q6_Vh_vsplat_R(0xfc00));
            q     = Q6_Q_vcmp_gt_VhfVhf(m, Q6_Vh_vsplat_R(0xcc00));  // > -16: may be seen
            v_bad = Q6_V_vor_VV(v_bad, Q6_V_vmux_QVV(q, Q6_V_vand_VV(m, v_abs), Q6_V_vzero()));
            v_cap[t * n64 + i] = Q6_Vh_vshuff_Vh(Q6_V_vmux_QVV(q, Q6_Vh_vsplat_R(0x7bff), Q6_Vh_vsplat_R(FA_FEW_MASKED)));
        }
    }
    return !fa_few_any_negative(Q6_Vh_vsub_VhVh(Q6_V_vzero(), v_bad));  // v_bad has no sign bits: negative if not 0
}
#endif /* HVX_FA_FEW_H */

#ifndef HTP_COMPACT_K_H
#define HTP_COMPACT_K_H

// Q4_K, Q5_K and Q6_K weights are stored in DDR without the fp16 scales per tile: a tile-row (32 rows x K) has the size of
// the GGUF blocks (576, 704 and 840 bytes per 32x32 tile, not 640, 768 and 896), which is less to stream and less memory.
// The kernels keep their tiles: the parts of a tile-row are fetched to their places in the padded VTCM tiles, then
// compact_k_expand() computes the fp16 scales from the bytes of the super-blocks. They are the ones the host used to store.
//
// A tile-row in DDR, T = K / 32 tiles, S = K / 256 super-blocks:
//   T x nibbles (512), Q6_K: with the high bit pairs (768)
//   T x plane of the 5th bits (128), Q5_K only
//   S x 4 vectors with the scales of a super-block. Q4_K / Q5_K: one word per row, the 12 bytes of ggml, then d and -dmin
//       (fp16). Q6_K: 32 rows of the first int8 scale, 32 rows of the second one, .. (16 scales)
//   S x 32 d (fp16), Q6_K only

#include "dma-queue.h"
#include "htp-ops.h"
#include "htp-tensor.h"

// Fetch height tiles (whole tile-rows) of weights. For the queue this is one entry: one pop waits for all parts.
static inline bool htp_mm_push_weight(dma_queue * q, dma_data d, uint32_t aligned_tile_size, uint32_t tile_size,
                                      uint32_t height, int type, uint32_t n_k_tiles) {
    if (height == 0 || !htp_type_is_compact_k(type)) {
        return dma_queue_push(q, d, aligned_tile_size, tile_size, tile_size, height);
    }

    const uint32_t n_sb   = n_k_tiles / 8;
    const uint32_t n_quant = type == HTP_TYPE_Q6_K ? 768 : 512;
    const uint32_t sc_off = type == HTP_TYPE_Q6_K ? 768 : 512; // the scales of the padded tile

    dma_addr_t src = d.src;
    dma_addr_t dst = d.dst;
    bool ok = true;
    for (uint32_t t = 0; t < height; t += n_k_tiles) {
        dma_addr_t s = src + (dma_addr_t) n_k_tiles * n_quant;
        if (type == HTP_TYPE_Q5_K) {
            ok &= dma_queue_push_part(q, dma_make_data(dst + 640, s), aligned_tile_size, 128, 128, n_k_tiles);
            s += (dma_addr_t) n_k_tiles * 128;
        }
        // into the scales of tiles 0, 2, 4 and 6 of the super-block
        ok &= dma_queue_push_part(q, dma_make_data(dst + sc_off, s), 2 * aligned_tile_size, 128, 128, 4 * n_sb);
        if (type == HTP_TYPE_Q6_K) {
            s += (dma_addr_t) n_sb * 512;
            ok &= dma_queue_push_part(q, dma_make_data(dst + aligned_tile_size + sc_off, s), 8 * aligned_tile_size, 64, 64, n_sb);
        }
        if (t + n_k_tiles < height) {
            ok &= dma_queue_push_part(q, dma_make_data(dst, src), aligned_tile_size, n_quant, n_quant, n_k_tiles);
        } else {
            ok &= dma_queue_push_last(q, dma_make_data(dst, src), aligned_tile_size, n_quant, n_quant, n_k_tiles, d);
        }
        src += (dma_addr_t) n_k_tiles * tile_size;
        dst += (dma_addr_t) n_k_tiles * aligned_tile_size;
    }
    return ok;
}

#ifdef __HVX_ARCH__
#include "hvx-base.h"

// fp16 products of small integers and v_dm with exactly the bits of GGML_FP32_TO_FP16((float) x * dm): the IEEE conversion
// rounds to nearest even, the one from qf32 does not always
static inline HVX_Vector compact_k_mul(HVX_Vector v_x, HVX_Vector v_dm) {
    const HVX_VectorPair v_p = Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_x), v_dm);
    return Q6_Vhf_vcvt_VsfVsf(Q6_V_hi_W(v_p), Q6_V_lo_W(v_p));
}

// Super-blocks [sb, sb_end) of a tile-row in VTCM: bytes as fetched by htp_mm_push_weight() -> [scale, offset] pairs of each tile
static inline void compact_k_expand_q4_q5(uint8_t * restrict tiles, uint32_t stride, uint32_t sb, uint32_t sb_end) {
    const HVX_Vector v_3f = Q6_Vb_vsplat_R(0x3f);
    const HVX_Vector v_30 = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_ff = Q6_V_vsplat_R(0x00ff00ff);

    for (uint8_t * restrict p = tiles + (size_t) sb * 8 * stride + 512; sb < sb_end; sb++, p += (size_t) 8 * stride) {
        const HVX_Vector w0   = hvx_vmem(p);
        const HVX_Vector w1   = hvx_vmem(p + 2 * stride);
        const HVX_Vector w2   = hvx_vmem(p + 4 * stride);
        const HVX_Vector v_dm = hvx_vmem(p + 6 * stride);

        // bytes j of the words: scale and min of k-tile j and 4 + j (what the word shifts drag in is masked out)
        const HVX_Vector s[2] = { Q6_V_vand_VV(w0, v_3f),
                                  Q6_V_vor_VV(Q6_V_vand_VV(w2, v_0f), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), v_30)) };
        const HVX_Vector m[2] = { Q6_V_vand_VV(w1, v_3f),
                                  Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), v_0f), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 2), v_30)) };
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            const HVX_Vector se = Q6_V_vand_VV(s[h], v_ff), so = Q6_Vuh_vlsr_VuhR(s[h], 8);
            const HVX_Vector me = Q6_V_vand_VV(m[h], v_ff), mo = Q6_Vuh_vlsr_VuhR(m[h], 8);
            uint8_t * restrict o = p + (size_t) h * 4 * stride;
            hvx_vmem(o)              = compact_k_mul(Q6_Vh_vshuffe_VhVh(me, se), v_dm);
            hvx_vmem(o + 1 * stride) = compact_k_mul(Q6_Vh_vshuffe_VhVh(mo, so), v_dm);
            hvx_vmem(o + 2 * stride) = compact_k_mul(Q6_Vh_vshuffo_VhVh(me, se), v_dm);
            hvx_vmem(o + 3 * stride) = compact_k_mul(Q6_Vh_vshuffo_VhVh(mo, so), v_dm);
        }
    }
}

static inline void compact_k_expand_q6(uint8_t * restrict tiles, uint32_t stride, uint32_t sb, uint32_t sb_end) {
    const HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);

    for (uint8_t * restrict p = tiles + (size_t) sb * 8 * stride + 768; sb < sb_end; sb++, p += (size_t) 8 * stride) {
        const HVX_Vector v_d0 = hvx_vmem(p + stride);
        const HVX_Vector v_d  = Q6_V_vmux_QVV(q_lo, v_d0, Q6_V_vror_VR(v_d0, 64));
        // k 0..15 and k 16..31 of two tiles each. All loads come first, so that the compiler can overlap the rest.
        const HVX_VectorPair v_x[4] = { Q6_Wh_vunpack_Vb(hvx_vmem(p + 0 * stride)), Q6_Wh_vunpack_Vb(hvx_vmem(p + 2 * stride)),
                                        Q6_Wh_vunpack_Vb(hvx_vmem(p + 4 * stride)), Q6_Wh_vunpack_Vb(hvx_vmem(p + 6 * stride)) };
        #pragma unroll
        for (uint32_t w = 0; w < 4; w++) {
            hvx_vmem(p + (size_t) (2 * w + 0) * stride) = compact_k_mul(Q6_V_lo_W(v_x[w]), v_d);
            hvx_vmem(p + (size_t) (2 * w + 1) * stride) = compact_k_mul(Q6_V_hi_W(v_x[w]), v_d);
        }
    }
}

static inline void compact_k_expand(int type, uint8_t * tiles, uint32_t stride, uint32_t sb, uint32_t sb_end) {
    if (type == HTP_TYPE_Q6_K) {
        compact_k_expand_q6(tiles, stride, sb, sb_end);
    } else {
        compact_k_expand_q4_q5(tiles, stride, sb, sb_end);
    }
}

// Wait for a tile-row of weights
static inline uint8_t * htp_mm_pop_weight(dma_queue * q, int type, uint32_t aligned_tile_size, uint32_t n_k_tiles) {
    uint8_t * tiles = (uint8_t *) (uintptr_t) dma_queue_pop(q).dst;
    if (htp_type_is_compact_k(type)) {
        compact_k_expand(type, tiles, aligned_tile_size, 0, n_k_tiles / 8);
    }
    return tiles;
}
#endif

#endif /* HTP_COMPACT_K_H */

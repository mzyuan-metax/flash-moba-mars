/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 * Adapted by Junxian Guo from https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/dropout.h
 * Copyright (c) 2025, FlashMoBA Team.
 *
 * Mars HTHPCC (hpcc) port:
 *  - The NVIDIA implementation keys the philox block per 16x32 column group and uses
 *    the f16x2 `set.le.u32.f16x2` comparison (unsupported by htcore) plus a per-thread
 *    term in the philox offset. Both are replaced by a layout-independent, bit-exact
 *    portable scheme (same design as the block-sparse-attn-mars port):
 *      - one philox random block per 16x16 MMA tile, keyed by (row_block, col_block);
 *      - the keep/drop byte for an element is rnd_8[col % 16] (the element's column
 *        position within the tile), so the pattern depends only on the element's global
 *        position and the seed — never on which thread/fragment layout computes it;
 *      - the offset carries NO per-thread term, so forward and backward reproduce
 *        identical dropout patterns.
 *    Rows within a 16-row tile share the pattern (row-correlated dropout), matching
 *    the reference behavior of the 16x32-block variant.
 ******************************************************************************/

#pragma once

#include "namespace_config.h"
#include "philox.cuh"
#include "utils.h"

namespace FLASH_MOBA_NAMESPACE {

struct Dropout {

    const unsigned long long seed, offset;
    const uint8_t p_dropout_in_uint8_t;

    __forceinline__ __device__ Dropout(const unsigned long long seed, const unsigned long long offset,
                              const uint8_t p_dropout_in_uint8_t,
                              const int bid, const int hid, const int tid, const int nheads)
            : seed(seed)
            // htcore: layout-independent offset — no per-thread term (tid unused), so
            // fwd and bwd generate identical dropout patterns regardless of thread layout.
            , offset(offset + (bid * nheads + hid) * 64)
            , p_dropout_in_uint8_t(p_dropout_in_uint8_t) {
    }

    template <bool encode_dropout_in_sign_bit=false, typename Engine, typename Layout>
    __forceinline__ __device__ void apply_dropout(Tensor<Engine, Layout> &tensor_,
                                         int block_row_start, int block_col_start, int block_row_stride) {
        // tensor_ has shape (MMA=4, MMA_M, MMA_N): htcore 16x16x16 accumulator fragment.
        // Each thread holds 4 columns of one row per (MMA_M, MMA_N) tile; the 4 columns are
        // the thread's column segment (lane % 64) / 16 within each 16-column tile.
        using T = typename Engine::value_type;
        auto encode_dropout = [](bool keep, T val) {
            return keep ? val : (encode_dropout_in_sign_bit ? -val : T(0));
        };
        const int col_seg = (threadIdx.x % 64) / 16;  // 0..3: this thread's 4-column segment
        #pragma unroll
        for (int m = 0; m < size<1>(tensor_); ++m, block_row_start += block_row_stride) {
            #pragma unroll
            for (int n = 0; n < size<2>(tensor_); ++n) {
                uint2 rowcol = make_uint2(block_row_start, block_col_start + n);
                uint4 random_uint4 = FLASH_MOBA_NAMESPACE::philox(seed, reinterpret_cast<unsigned long long&>(rowcol), offset);
                uint8_t (&rnd_8)[16] = reinterpret_cast<uint8_t (&)[16]>(random_uint4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rng_idx = col_seg * 4 + i;  // == column within the 16-col tile
                    tensor_(i, m, n) = encode_dropout(rnd_8[rng_idx] <= p_dropout_in_uint8_t, tensor_(i, m, n));
                }
            }
        }
    }

};

} // namespace FLASH_MOBA_NAMESPACE
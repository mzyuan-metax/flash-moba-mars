/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 * Adapted by Junxian Guo from https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/utils.h
 * Copyright (c) 2025, FlashMoBA Team.
 ******************************************************************************/

#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
#endif

#include <cute/tensor.hpp>

#include <hctlass/array.h>
#include <hctlass/hctlass.h>
#include <hctlass/numeric_conversion.h>
#include <hctlass/numeric_types.h>

#include "namespace_config.h"

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace FLASH_MOBA_NAMESPACE {

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
__forceinline__ __device__ uint32_t relu2(const uint32_t x);

template<>
__forceinline__ __device__ uint32_t relu2<hctlass::half_t>(const uint32_t x) {
    uint32_t res;
    const uint32_t zero = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("max.f16x2 %0, %1, %2;\n" : "=r"(res) : "r"(x), "r"(zero));
#else
    asm volatile( \
        "{\n" \
        "\t .reg .f16x2 sela;\n" \
        "\t set.gtu.u32.f16x2 sela, %1, %2;\n" \
        "\t and.b32 %0, sela, %1;\n" 
        "}\n" : "=r"(res) : "r"(x), "r"(zero));
#endif
    return res;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template<>
__forceinline__ __device__ uint32_t relu2<hctlass::bfloat16_t>(const uint32_t x) {
    uint32_t res;
    const uint32_t zero = 0u;
    asm volatile("max.bf16x2 %0, %1, %2;\n" : "=r"(res) : "r"(x), "r"(zero));
    return res;
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template<typename T>
__forceinline__ __device__ uint32_t convert_relu2(const float2 x);

template<>
__forceinline__ __device__ uint32_t convert_relu2<hctlass::half_t>(const float2 x) {
    // Portable replacement for PTX cvt.rn.relu.f16x2.f32 (unsupported by htcore):
    // ReLU each f32, convert to f16 (round-to-nearest), pack lo=x.x, hi=x.y.
    hctlass::half_t hx(x.x > 0.f ? x.x : 0.f);
    hctlass::half_t hy(x.y > 0.f ? x.y : 0.f);
    uint16_t lo, hi;
    __builtin_memcpy(&lo, &hx, 2);
    __builtin_memcpy(&hi, &hy, 2);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

template<>
__forceinline__ __device__ uint32_t convert_relu2<hctlass::bfloat16_t>(const float2 x) {
    // Portable replacement for PTX cvt.rn.relu.bf16x2.f32 (unsupported by htcore):
    // ReLU each f32, convert to bf16 (round-to-nearest), pack lo=x.x, hi=x.y.
    hctlass::bfloat16_t hx(x.x > 0.f ? x.x : 0.f);
    hctlass::bfloat16_t hy(x.y > 0.f ? x.y : 0.f);
    uint16_t lo, hi;
    __builtin_memcpy(&lo, &hx, 2);
    __builtin_memcpy(&hi, &hy, 2);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
// This is slightly faster
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<int THREADS>
struct Allreduce {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
    template<typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator &op) {
        constexpr int OFFSET = THREADS / 2;
        x = op(x, __shfl_xor_sync(uint64_t(-1), x, OFFSET));
        return Allreduce<OFFSET>::run(x, op);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<>
struct Allreduce<2> {
template<typename T, typename Operator> 
static __device__ __forceinline__ T run(T x, Operator &op) {
    x = op(x, __shfl_xor_sync(uint64_t(-1), x, 1));
    return x;
}
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// htcore 64-lane warp row reduction: in the 16x16x16 MMA fragment each row is spread
// across lanes {r, r+16, r+32, r+48} (4 column segments of 4 values each). Reduce
// across those lanes. (NVIDIA's Allreduce<4> xor-1/xor-2 pattern belongs to the 32-lane
// m16n8 fragment and does not apply here.)
struct Partialreduce64 {
    template<typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator &op) {
        auto x1 = __shfl_xor_sync(uint64_t(-1), x, 48);
        auto x2 = __shfl_xor_sync(uint64_t(-1), x, 32);
        auto x3 = __shfl_xor_sync(uint64_t(-1), x, 16);
        return op(op(op(x, x1), x2), x3);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool A_in_regs=false, bool B_in_regs=false, typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
    if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
            if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
__forceinline__ __device__ void gemm_rs(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
                               TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                               ThrCopy smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc_layout from (MMA=4, MMA_M, MMA_N) to (nrow=(1, MMA_M), ncol=(4, MMA_N))
// htcore 16x16x16 fragment: each thread holds 4 columns of a single row
// (row = lane % 16 within the warp tile, column segment = lane / 16).
template<typename Layout>
__forceinline__ __device__ auto convert_layout_acc_rowcol(Layout acc_layout) {
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    return make_layout(make_layout(cute::Layout<_1>{}, get<1>(acc_layout)),
                       make_layout(get<0>(acc_layout), get<2>(acc_layout)));
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc_layout from (MMA=4, MMA_M, MMA_N) to the A-operand fragment layout.
// htcore 16x16x16: ALayout == CLayout, so the accumulator fragment is directly usable
// as the A-operand (the NVIDIA m16n8k16 (4, MMA_M, (2, MMA_N/2)) reshape does not apply).
template<typename MMA_traits, typename Layout>
__forceinline__ __device__ auto convert_layout_acc_Aregs(Layout acc_layout) {
    (void)acc_layout;
    return acc_layout;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc_layout from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
template<typename Layout>
__forceinline__ __device__ auto convert_layout_acc_dropout(Layout acc_layout) {
    using X = Underscore;
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<X, X, _2>{});  // (4, MMA_M, (2, MMA_N / 2)))
    return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename To_type, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_type(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    hctlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
    // HACK: this requires tensor to be "contiguous"
    auto frag = convert_op(*reinterpret_cast<const hctlass::Array<From_type, numel> *>(tensor.data()));
    // htcore/clang fix: upstream returns a view into THIS function's local `frag`,
    // which dangles once the stack frame is reused by later code (NVIDIA nvcc happens
    // to promote the local to registers, hiding the UB). Allocate an OWNING tensor
    // with the source layout and copy the converter output into its buffer positionally
    // (raw-memory 1:1, identical semantics to upstream's frag view).
    Tensor owned = make_tensor<To_type>(tensor.layout());
    To_type* owned_buf = owned.data();
    CUTE_UNROLL for (int i = 0; i < numel; ++i) { owned_buf[i] = frag[i]; }
    return owned;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout>
__forceinline__ __device__ void relu_(Tensor<Engine, Layout> &tensor) {
    constexpr int numel = decltype(size(tensor))::value;
    static_assert(numel % 2 == 0);
    using value_t = typename Engine::value_type;
    // HACK: this requires tensor to be "contiguous"
    Tensor tensor_uint32 = recast<uint32_t>(tensor);
    #pragma unroll
    for (int i = 0; i < size(tensor_uint32); ++i) {
        tensor_uint32(i) = relu2<value_t>(tensor_uint32(i));
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// On SM80 and above, we can fuse fp32 -> fp16/bf16 conversion and relu into 1 instruction
template <typename To_type, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_type_relu(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    static_assert(std::is_same_v<To_type, hctlass::half_t> || std::is_same_v<To_type, hctlass::bfloat16_t>);
    static_assert(std::is_same_v<float, From_type>);
    constexpr int numel = decltype(size(tensor))::value;
    static_assert(numel % 2 == 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // HACK: this requires tensor to be "contiguous"
    Tensor tensor_float2 = recast<float2>(tensor);
    // htcore/clang fix: upstream returns a view into the local `out_uint32` (dangles
    // once the frame is reused). Use owning tensors and fill their buffers positionally
    // (raw-memory 1:1), so all caller views/relayouts behave exactly like upstream.
    Tensor out_uint32 = make_tensor<uint32_t>(tensor_float2.layout());
    uint32_t* out_u32_buf = out_uint32.data();
    const float2* src_f2 = tensor_float2.data();
    #pragma unroll
    for (int i = 0; i < size(out_uint32); ++i) {
        out_u32_buf[i] = convert_relu2<To_type>(src_f2[i]);
    }
    Tensor out = make_tensor<To_type>(tensor.layout());
    To_type* out_buf = out.data();
    CUTE_UNROLL for (int i = 0; i < size(out_uint32); ++i) {
        const uint32_t packed = out_u32_buf[i];
        const To_type* vals = reinterpret_cast<const To_type*>(&packed);
        out_buf[2 * i] = vals[0];
        out_buf[2 * i + 1] = vals[1];
    }
#else
    Tensor out = FLASH_MOBA_NAMESPACE::convert_type<To_type>(tensor);
    FLASH_MOBA_NAMESPACE::relu_(out);
#endif
    return out;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Blocks until all but N previous cp.async.commit_group operations have committed.
// This differs from cute::cp_async_wait in that when N = 0 we don't call cp.async.wait_all
// (which is equivalent to commit_group then wait_group 0).
// Instead we just call cp.async.wait_group 0, which is slightly faster.
// https://github.com/NVIDIA/cutlass/blob/master/include/cute/arch/copy_sm80.hpp#L113
template <int N>
CUTE_HOST_DEVICE
void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
          typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
__forceinline__ __device__ void copy(TiledCopy tiled_copy, Tensor<Engine0, Layout0> const &S,
                            Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                            Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));                     // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));                     // MMA_K
    // There's no case where !Clear_OOB_K && Clear_OOB_MN
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    cute::copy(tiled_copy, S(_, m, k), D(_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(D(_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(D(_, m, _));
        }
    }
    // TD [2023-04-13]: Strange that the code below can cause race condition.
    // I think it's because the copies are under an if statement.
    // if (Is_even_K) {
    //     #pragma unroll
    //     for (int m = 0; m < size<1>(S); ++m) {
    //         if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
    //             copy(tiled_copy, S(_, m, _), D(_, m, _));
    //         } else if (Clear_OOB_MN) {
    //             clear(D(_, m, _));
    //         }
    //     }
    // } else {  // It's slightly faster in this case if iterate over K first
    //     #pragma unroll
    //     for (int k = 0; k < size<2>(S); ++k) {
    //         if (predicate_K(k)) {
    //             #pragma unroll
    //             for (int m = 0; m < size<1>(S); ++m) {
    //                 if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
    //                     copy(tiled_copy, S(_, m, k), D(_, m, k));
    //                 } else if (Clear_OOB_MN) {
    //                     clear(D(_, m, k));
    //                 }
    //             }
    //         } else if (Clear_OOB_K) {  // There's no case where !Clear_OOB_K && Clear_OOB_MN
    //             if (Clear_OOB_MN || Is_even_MN) {
    //                 clear(D(_, _, k));
    //             } else {
    //                 #pragma unroll
    //                 for (int m = 0; m < size<1>(S); ++m) {
    //                     if (!(Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN)) {
    //                         clear(D(_, m, k));
    //                     }
    //                 }
    //             }
    //         }
    //     }
    // }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool Is_even_K=true,
          typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
__forceinline__ __device__ void copy_w_min_idx(Tensor<Engine0, Layout0> const &S,
                                      Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                                      Tensor<Engine3, Layout3> const &predicate_K,
                                      const int max_MN=0, const int min_MN=0) {
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));                     // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));                     // MMA_K
    // if (threadIdx.x == 0 && blockIdx.z == 0) { printf("blockIdx.y = %d, max_MN = %d, min_MN = %d\n", blockIdx.y, max_MN, min_MN); }
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        // if (threadIdx.x == 0 && blockIdx.z == 0) { printf("blockIdx.y = %d, m = %d\n", blockIdx.y, get<0>(identity_MN(0, m, 0))); }
        if (get<0>(identity_MN(0, m, 0)) >= min_MN && get<0>(identity_MN(0, m, 0)) < max_MN) {
            // if (threadIdx.x == 0 && blockIdx.z == 0) { printf("Inner loop, blockIdx.y = %d, m = %d\n", blockIdx.y, get<0>(identity_MN(0, m, 0))); }
            #pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    cute::copy(S(_, m, k), D(_, m, k));
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout>
__forceinline__ __device__ void apply_softcap(Tensor<Engine, Layout> &tensor, const float softcap){
    #pragma unroll
    for (int i = 0; i < size(tensor); ++i) {
        tensor(i) = hctlass::fast_tanh(tensor(i) * softcap);
    }
}

template <typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void calculate_dtanh(Tensor<Engine0, Layout0> &src_tensor, Tensor<Engine1, Layout1> &dst_tensor, const float softcap){
    #pragma unroll
    for (int i = 0; i < size(src_tensor); ++i) {
        dst_tensor(i) = (1.f - (src_tensor(i) * src_tensor(i))) * softcap;
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////////////////////////

// htcore port: the SDK's cute lacks make_gather_tensor/IndexedGather (a CUTLASS 3.5+
// feature), which the MoBA kernels use to gather Q/dO/Otmp/dQaccum rows through a
// cached index list. The helpers below reproduce the needed semantics: logical tile
// row r is read from / written to gmem row row_indices[idx_offset + r] (row stride in
// ELEMENTS). They mirror FLASH_MOBA_NAMESPACE::copy's predication (Is_even_K /
// predicate_K / Clear_OOB_K) but address the source per row.
//
// `dst`/`src` are the partitioned tensors (atom-value mode, ATOM_M, ATOM_K); `identity_MN`
// is the same partitioning of the identity tensor (provides per-chunk (row, col) coords).

template <bool Is_even_K=true, bool Clear_OOB_K=true, bool Clear_OOB_MN=false,
          typename EngineS, typename LayoutS,
          typename EngineC, typename LayoutC,
          typename EngineP, typename LayoutP>
__forceinline__ __device__ void gather_copy_to(
        const void* gmem_base, int64_t row_stride,
        const int* row_indices, const int idx_offset, const int count,
        Tensor<EngineS, LayoutS> &dst,               // (AtomVal, ATOM_M, ATOM_K) smem/reg dst
        Tensor<EngineC, LayoutC> const &identity_MN, // partitioned identity tensor
        Tensor<EngineP, LayoutP> const &predicate_K) {
    using Element = typename EngineS::value_type;
    #pragma unroll
    for (int m = 0; m < size<1>(dst); ++m) {
        const int row = get<0>(identity_MN(0, m, 0));
        if (row < count) {
            const Element* src_row = reinterpret_cast<const Element*>(gmem_base)
                                    + int64_t(row_indices[idx_offset + row]) * row_stride;
            #pragma unroll
            for (int k = 0; k < size<2>(dst); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    const int col = get<1>(identity_MN(0, 0, k));
                    Tensor src_chunk = make_tensor(make_gmem_ptr(src_row + col),
                                                   make_layout(shape(dst(_, m, k))));
                    cute::copy(src_chunk, dst(_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(dst(_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(dst(_, m, _));
        }
        // Rows beyond `count` are left untouched when Clear_OOB_MN=false, mirroring
        // upstream's predication (the kernels mask/ignore those rows).
    }
}

template <bool Is_even_K=true, bool Clear_OOB_K=true,
          typename EngineS, typename LayoutS,
          typename EngineC, typename LayoutC,
          typename EngineP, typename LayoutP>
__forceinline__ __device__ void gather_copy_from(
        void* gmem_base, int64_t row_stride,
        const int* row_indices, const int idx_offset, const int count,
        Tensor<EngineS, LayoutS> const &src,         // (AtomVal, ATOM_M, ATOM_K) smem/reg src
        Tensor<EngineC, LayoutC> const &identity_MN, // partitioned identity tensor
        Tensor<EngineP, LayoutP> const &predicate_K) {
    using Element = typename EngineS::value_type;
    #pragma unroll
    for (int m = 0; m < size<1>(src); ++m) {
        const int row = get<0>(identity_MN(0, m, 0));
        if (row < count) {
            Element* dst_row = reinterpret_cast<Element*>(gmem_base)
                             + int64_t(row_indices[idx_offset + row]) * row_stride;
            #pragma unroll
            for (int k = 0; k < size<2>(src); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    const int col = get<1>(identity_MN(0, 0, k));
                    Tensor dst_chunk = make_tensor(make_gmem_ptr(dst_row + col),
                                                   make_layout(shape(src(_, m, k))));
                    cute::copy(src(_, m, k), dst_chunk);
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace FLASH_MOBA_NAMESPACE

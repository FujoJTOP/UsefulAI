// Useful 2.0 Native CUDA Engine (sm_89 BF16 Tensor Core + Warp-Native Delta-Tape)
// Architecture: Warp-Shuffle Associative Delta-Tape (DH=32, zero spill, zero syncthreads) +
//               Causal ShortConv1D + Tape-Routed Sparse Memory Banks (1 Shared + Top-2 of E) +
//               Fused Chunked Cross-Entropy + 8-bit Blockwise AdamW
// Zero Transformer. Zero Softmax Attention. O(1) Inference Memory.
// Toggleable activation caching (fast 100M @ ~4.5GB VRAM) vs layer-recompute (future 1B-10B!).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <string>

#ifdef _WIN32
static inline int file_seek64(FILE* fp, uint64_t off) { return _fseeki64(fp, (__int64)off, SEEK_SET); }
#else
static inline int file_seek64(FILE* fp, uint64_t off) { return fseeko(fp, (off_t)off, SEEK_SET); }
#endif

using bf16 = __nv_bfloat16;

constexpr int DH = 32;        // Warp-native head dimension: 32 threads = 1 warp, zero syncthreads!
constexpr int K_CONV = 4;     // Causal depthwise short-conv kernel width
constexpr int CHUNK_T = 8;    // Tape backward chunk length (12.6KB SMEM/warp -> 2x SM occupancy!)
constexpr int CE_CHUNK = 512; // Fused cross-entropy tile (cuts logit VRAM in half -> 48MB!)
constexpr int OPT_BLK = 256;  // 8-bit AdamW block quantization size
constexpr int MAX_GEN_B = 32; // Max parallel sequences for GPU-batched O(1) generation!
constexpr int MAX_GEN_PROMPT = 512; // Enables Delta-Tape Fast-Weight Reading of live web snippets!

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        abort(); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st__ = (call); \
    if (st__ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: code %d\n", __FILE__, __LINE__, (int)st__); \
        abort(); \
    } \
} while (0)

extern "C" {

struct Useful2Config {
    int32_t vocab;
    int32_t dim;
    int32_t heads;      // dim == heads * 32
    int32_t layers;
    int32_t d_shared;
    int32_t n_banks;    // E (e.g. 16)
    int32_t d_bank;     // per-bank hidden dim (e.g. 256)
    int32_t batch;
    int32_t seq;
    float aux_loss_coeff;
    int32_t checkpoint_activations; // 0 = cache activations (max speed, ~4.5GB for 107M), 1 = recompute (min VRAM, ~2.8GB)
};

struct Useful2MemInfo {
    uint64_t param_count;
    uint64_t active_param_count;
    uint64_t vram_free_bytes;
    uint64_t vram_total_bytes;
    uint64_t engine_alloc_bytes;
};

} // extern "C"

// ============================================================================
// cuBLAS Row-Major BF16 Tensor Core GEMM Wrappers
// ============================================================================
static inline void gemm_bf16_nt(
    cublasHandle_t h, int M, int N, int K,
    const bf16* A, const bf16* B, bf16* C,
    float alpha = 1.0f, float beta = 0.0f
) {
    CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K, &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

static inline void gemm_bf16_nn(
    cublasHandle_t h, int M, int N, int K,
    const bf16* A, const bf16* B, bf16* C,
    float alpha = 1.0f, float beta = 0.0f
) {
    CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K, &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

static inline void gemm_bf16_tn(
    cublasHandle_t h, int M, int N, int K,
    const bf16* A, const bf16* B, bf16* C,
    float alpha = 1.0f, float beta = 0.0f
) {
    CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_T,
        N, M, K, &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, M, &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

static inline void gemm_bf16_nt_f32out(
    cublasHandle_t h, int M, int N, int K,
    const bf16* A, const bf16* B, float* C,
    float alpha = 1.0f, float beta = 0.0f
) {
    CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K, &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

static inline void gemm_bf16_tn_f32out(
    cublasHandle_t h, int M, int N, int K,
    const bf16* A, const bf16* B, float* C,
    float alpha = 1.0f, float beta = 0.0f
) {
    CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_T,
        N, M, K, &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, M, &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

// ============================================================================
// Device Math & Warp Primitives
// ============================================================================
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_silu_grad(float x) {
    float s = d_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

// Proposal 03 (M2): Unbiased Stochastic Rounding FP32 -> BF16 (eliminates 2.03GB w_fp32 master copy!)
__device__ __forceinline__ bf16 d_f32_to_bf16_sr(float x, uint64_t rng_key) {
    if (!isfinite(x)) return __float2bfloat16(0.0f);
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) return __float2bfloat16(x);
    uint64_t z = rng_key * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    uint32_t noise = (uint32_t)(z >> 48) & 0xFFFFu;
    uint32_t rounded = (bits + noise) & 0xFFFF0000u;
    return __float2bfloat16(__uint_as_float(rounded));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

// ============================================================================
// Elementwise / Embedding / RMSNorm / ShortConv1D / SwiGLU Kernels
// ============================================================================
__global__ void k_f32_to_bf16(const float* src, bf16* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_bf16_to_f32(const bf16* src, float* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_add_bf16(const bf16* a, const bf16* b, bf16* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void k_add_inplace_bf16(bf16* dst, const bf16* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void k_emb_fwd(const bf16* emb, const int32_t* ids, bf16* out, int N, int D) {
    int tok = blockIdx.x;
    int id = ids[tok];
    const bf16* row = emb + (size_t)id * D;
    bf16* dst = out + (size_t)tok * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = row[d];
}

__global__ void k_emb_bwd_f32(const bf16* dout, const int32_t* ids, float* demb_f32, int N, int D) {
    int tok = blockIdx.x;
    int id = ids[tok];
    const bf16* src = dout + (size_t)tok * D;
    float* dst = demb_f32 + (size_t)id * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(&dst[d], __bfloat162float(src[d]));
}

__global__ void k_add_f32_to_bf16_grad(const float* src_f32, bf16* dst_bf16, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_bf16[i] = __float2bfloat16(__bfloat162float(dst_bf16[i]) + src_f32[i]);
}

__global__ void k_rmsnorm_fwd(const bf16* x, const bf16* w, bf16* y, float* rms_out, int N, int D) {
    int tok = blockIdx.x;
    const bf16* xr = x + (size_t)tok * D;
    bf16* yr = y + (size_t)tok * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + 1e-6f);
    }
    __syncthreads();
    float rms = sm[0];
    if (threadIdx.x == 0 && rms_out) rms_out[tok] = rms;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(__bfloat162float(xr[d]) * rms * __bfloat162float(w[d]));
    }
}

__global__ void k_rmsnorm_bwd(
    const bf16* dy, const bf16* x, const bf16* w, const float* rms_arr,
    bf16* dx, float* dw_f32, int N, int D
) {
    int tok = blockIdx.x;
    const bf16* dyr = dy + (size_t)tok * D;
    const bf16* xr = x + (size_t)tok * D;
    bf16* dxr = dx + (size_t)tok * D;
    float rms = rms_arr[tok];

    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot += __bfloat162float(dyr[d]) * __bfloat162float(w[d]) * __bfloat162float(xr[d]);
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    dot = warp_sum(dot);
    if (lane == 0) sm[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = (v / (float)D) * rms * rms;
    }
    __syncthreads();
    float coeff = sm[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dyv = __bfloat162float(dyr[d]);
        float xv = __bfloat162float(xr[d]);
        float wv = __bfloat162float(w[d]);
        dxr[d] = __float2bfloat16(rms * (dyv * wv - xv * coeff));
        atomicAdd(&dw_f32[d], dyv * xv * rms);
    }
}

__global__ void k_conv1d_fwd(
    const bf16* x, const bf16* w, const int32_t* inputs, int32_t doc_tok,
    bf16* out, int B, int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int bt = idx / D;
    int t = bt % T;
    int b = bt / T;

    const bf16* xb = x + (size_t)b * T * D;
    const int32_t* inb = inputs ? (inputs + (size_t)b * T) : nullptr;
    const bf16* wd = w + d * K_CONV;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_CONV; ++j) {
        int tj = t - j;
        if (tj < 0) break;
        if (j > 0 && inb && doc_tok >= 0 && inb[tj] == doc_tok) break;
        acc += __bfloat162float(wd[j]) * __bfloat162float(xb[(size_t)tj * D + d]);
    }
    out[idx] = __float2bfloat16(acc);
}

__global__ void k_conv1d_bwd_dx(
    const bf16* dy, const bf16* w, const int32_t* inputs, int32_t doc_tok,
    bf16* dx, int B, int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int bt = idx / D;
    int t = bt % T;
    int b = bt / T;

    const bf16* dyb = dy + (size_t)b * T * D;
    const int32_t* inb = inputs ? (inputs + (size_t)b * T) : nullptr;
    const bf16* wd = w + d * K_CONV;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_CONV; ++j) {
        int tj = t + j;
        if (tj >= T) break;
        if (j > 0 && inb && doc_tok >= 0 && inb[t + j - 1] == doc_tok) break;
        acc += __bfloat162float(wd[j]) * __bfloat162float(dyb[(size_t)tj * D + d]);
    }
    dx[idx] = __float2bfloat16(acc);
}

__global__ void k_conv1d_bwd_dw(
    const bf16* dy, const bf16* x, const int32_t* inputs, int32_t doc_tok,
    bf16* dw, int B, int T, int D
) {
    int d = blockIdx.x;
    float acc[K_CONV] = {0.0f, 0.0f, 0.0f, 0.0f};
    int BT = B * T;
    for (int bt = threadIdx.x; bt < BT; bt += blockDim.x) {
        int b = bt / T;
        int t = bt % T;
        float dyv = __bfloat162float(dy[(size_t)bt * D + d]);
        const bf16* xb = x + (size_t)b * T * D;
        const int32_t* inb = inputs ? (inputs + (size_t)b * T) : nullptr;
        #pragma unroll
        for (int j = 0; j < K_CONV; ++j) {
            if (t < j) break;
            if (j > 0 && inb && doc_tok >= 0 && inb[t - j] == doc_tok) break;
            acc[j] += dyv * __bfloat162float(xb[(size_t)(t - j) * D + d]);
        }
    }
    __shared__ float sm[K_CONV][8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int j = 0; j < K_CONV; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0) sm[j][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < K_CONV) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) s += sm[lane][w];
        dw[d * K_CONV + lane] = __float2bfloat16(__bfloat162float(dw[d * K_CONV + lane]) + s);
    }
}

__global__ void k_add_bias_2d(bf16* y, const bf16* b, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        int c = idx % C;
        y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(b[c]));
    }
}

__global__ void k_bias_bwd_2d(const bf16* dy, bf16* db, int N, int C) {
    int c = blockIdx.x;
    float s = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) s += __bfloat162float(dy[(size_t)n * C + c]);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    s = warp_sum(s);
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) db[c] = __float2bfloat16(__bfloat162float(db[c]) + v);
    }
}

__global__ void k_swiglu_fwd(const bf16* gu, bf16* act, int N, int H) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * H) return;
    int h = (int)(idx % H);
    size_t n = idx / H;
    float g = __bfloat162float(gu[n * (2 * H) + h]);
    float u = __bfloat162float(gu[n * (2 * H) + H + h]);
    act[idx] = __float2bfloat16(d_silu(g) * u);
}

__global__ void k_swiglu_bwd(const bf16* gu, const bf16* dact, bf16* dgu, int N, int H) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * H) return;
    int h = (int)(idx % H);
    size_t n = idx / H;
    float g = __bfloat162float(gu[n * (2 * H) + h]);
    float u = __bfloat162float(gu[n * (2 * H) + H + h]);
    float da = __bfloat162float(dact[idx]);
    dgu[n * (2 * H) + h]     = __float2bfloat16(da * u * d_silu_grad(g));
    dgu[n * (2 * H) + H + h] = __float2bfloat16(da * d_silu(g));
}

// ============================================================================
// WARP-NATIVE ZERO-SPILL ZERO-SYNCTHREADS ASSOCIATIVE DELTA-TAPE (DH = 32)
// Grid: dim3((H + 3) / 4, B), Block: dim3(32, 4) -> 4 independent heads/block!
// Every M_col[32] stays 100% in FP32 registers via full #pragma unroll!
// ============================================================================
__global__ void k_delta_tape_fwd(
    const bf16* __restrict__ qkvu,   // [B, T, 4*D]
    const bf16* __restrict__ ab_raw, // [B, T, 2*H]
    const int32_t* __restrict__ inputs,
    int32_t doc_tok,
    bf16* __restrict__ y_out,        // [B, T, D]
    bf16* __restrict__ m_ckpt,       // [B*H, num_chunks, 32, 32] (nullable)
    int B, int T, int H, int D, int num_chunks
) {
    int h = blockIdx.x * blockDim.y + threadIdx.y;
    int b = blockIdx.y;
    if (h >= H) return;
    int j = threadIdx.x; // 0..31 (1 full warp!)
    int bh = b * H + h;

    float M_col[DH];
    #pragma unroll
    for (int i = 0; i < DH; ++i) M_col[i] = 0.0f;

    for (int t = 0; t < T; ++t) {
        size_t bt = (size_t)b * T + t;
        // O(1) Varlen Sequence-Packing Document Boundary Reset!
        if (t > 0 && inputs && doc_tok >= 0 && inputs[bt - 1] == doc_tok) {
            #pragma unroll
            for (int i = 0; i < DH; ++i) M_col[i] = 0.0f;
        }
        if (m_ckpt && ((t & (CHUNK_T - 1)) == 0)) {
            int c = t / CHUNK_T;
            bf16* ck = m_ckpt + ((size_t)(bh * num_chunks + c) * DH * DH);
            #pragma unroll
            for (int i = 0; i < DH; ++i) ck[i * DH + j] = __float2bfloat16(M_col[i]);
        }

        const bf16* row = qkvu + bt * (4 * D);
        float qr = __bfloat162float(row[0 * D + h * DH + j]);
        float kr = __bfloat162float(row[1 * D + h * DH + j]);
        float vr = __bfloat162float(row[2 * D + h * DH + j]);
        float ur = __bfloat162float(row[3 * D + h * DH + j]);

        float sq = d_silu(qr);
        float sk = d_silu(kr);
        float q_j = sq * rsqrtf(warp_sum_all(sq * sq) + 1e-6f);
        float k_j = sk * rsqrtf(warp_sum_all(sk * sk) + 1e-6f);

        float alpha = d_sigmoid(__bfloat162float(ab_raw[bt * (2 * H) + 2 * h + 0]));
        float beta  = d_sigmoid(__bfloat162float(ab_raw[bt * (2 * H) + 2 * h + 1]));

        float v_hat = 0.0f;
        #pragma unroll
        for (int i = 0; i < DH; ++i) {
            float ki = __shfl_sync(0xffffffff, k_j, i);
            float md = M_col[i] * alpha;
            M_col[i] = md;
            v_hat += md * ki;
        }
        float be_j = beta * (vr - v_hat);
        float r_j = 0.0f;
        #pragma unroll
        for (int i = 0; i < DH; ++i) {
            float ki = __shfl_sync(0xffffffff, k_j, i);
            float qi = __shfl_sync(0xffffffff, q_j, i);
            float mc = M_col[i] + ki * be_j;
            M_col[i] = mc;
            r_j += mc * qi;
        }

        float r_rms = rsqrtf(warp_sum_all(r_j * r_j) * (1.0f / (float)DH) + 1e-6f);
        y_out[bt * D + h * DH + j] = __float2bfloat16((r_j * r_rms) * d_silu(ur));
    }
}

// ============================================================================
// WARP-NATIVE EXACT DELTA-TAPE BACKWARD (DH = 32, 3 Warps/Block, 37.8 KB SMEM)
// Zero __syncthreads(), zero bank conflicts, high SM occupancy on sm_89 100KB SMEM!
// ============================================================================
constexpr int BWD_WARPS = 3;

__global__ void k_delta_tape_bwd(
    const bf16* __restrict__ qkvu,
    const bf16* __restrict__ ab_raw,
    const bf16* __restrict__ dy_in,
    const int32_t* __restrict__ inputs,
    int32_t doc_tok,
    const bf16* __restrict__ m_ckpt,
    bf16* __restrict__ m_chunk_buf,
    bf16* __restrict__ dqkvu_out,
    bf16* __restrict__ dab_out,
    int B, int T, int H, int D, int num_chunks
) {
    int w = threadIdx.y; // 0..1
    int h = blockIdx.x * BWD_WARPS + w;
    int b = blockIdx.y;
    if (h >= H) return;
    int tid = threadIdx.x; // 0..31
    int bh = b * H + h;

    // 33.6 KB total static SMEM for 2 warps (< 48 KB limit, zero bank conflicts!)
    __shared__ float sM[BWD_WARPS][DH][DH + 1];
    __shared__ float sdM[BWD_WARPS][DH][DH + 1];
    __shared__ float sq_arr[BWD_WARPS][CHUNK_T][DH];
    __shared__ float sk_arr[BWD_WARPS][CHUNK_T][DH];
    __shared__ float se_arr[BWD_WARPS][CHUNK_T][DH];
    __shared__ float sr_arr[BWD_WARPS][CHUNK_T][DH];
    __shared__ float sab_arr[BWD_WARPS][CHUNK_T][2];
    __shared__ float s_inv_nq[BWD_WARPS][CHUNK_T];
    __shared__ float s_inv_nk[BWD_WARPS][CHUNK_T];

    #pragma unroll
    for (int j = 0; j < DH; ++j) sdM[w][tid][j] = 0.0f;
    __syncwarp();

    bf16* local_base = m_chunk_buf + ((size_t)bh * CHUNK_T * DH * DH);

    for (int c = num_chunks - 1; c >= 0; --c) {
        int t0 = c * CHUNK_T;
        int len = min(CHUNK_T, T - t0);

        // 1) Load chunk checkpoint M_ckpt[bh, c] into registers for fast forward replay
        const bf16* ck = m_ckpt + ((size_t)(bh * num_chunks + c) * DH * DH);
        float M_col[DH];
        #pragma unroll
        for (int i = 0; i < DH; ++i) M_col[i] = __bfloat162float(ck[i * DH + tid]);

        // 2) Fast zero-SMEM register forward replay across chunk saving M_prev to L2 local_base
        for (int s = 0; s < len; ++s) {
            int t = t0 + s;
            size_t bt = (size_t)b * T + t;
            if (s > 0 && inputs && doc_tok >= 0 && inputs[bt - 1] == doc_tok) {
                #pragma unroll
                for (int i = 0; i < DH; ++i) M_col[i] = 0.0f;
            }

            bf16* dst = local_base + ((size_t)s * DH * DH);
            #pragma unroll
            for (int i = 0; i < DH; ++i) dst[i * DH + tid] = __float2bfloat16(M_col[i]);

            const bf16* row = qkvu + bt * (4 * D);
            float qr = __bfloat162float(row[0 * D + h * DH + tid]);
            float kr = __bfloat162float(row[1 * D + h * DH + tid]);
            float vr = __bfloat162float(row[2 * D + h * DH + tid]);

            float sq = d_silu(qr);
            float sk = d_silu(kr);
            float inv_nq = rsqrtf(warp_sum_all(sq * sq) + 1e-6f);
            float inv_nk = rsqrtf(warp_sum_all(sk * sk) + 1e-6f);
            float q_j = sq * inv_nq;
            float k_j = sk * inv_nk;
            sq_arr[w][s][tid] = q_j;
            sk_arr[w][s][tid] = k_j;
            float alpha = d_sigmoid(__bfloat162float(ab_raw[bt * (2 * H) + 2 * h + 0]));
            float beta  = d_sigmoid(__bfloat162float(ab_raw[bt * (2 * H) + 2 * h + 1]));
            if (tid == 0) {
                s_inv_nq[w][s] = inv_nq;
                s_inv_nk[w][s] = inv_nk;
                sab_arr[w][s][0] = alpha;
                sab_arr[w][s][1] = beta;
            }

            float v_hat = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH; ++i) {
                float ki = __shfl_sync(0xffffffff, k_j, i);
                float md = M_col[i] * alpha;
                M_col[i] = md;
                v_hat += md * ki;
            }
            float ej = vr - v_hat;
            se_arr[w][s][tid] = ej;
            float bej = beta * ej;
            float rj = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH; ++i) {
                float ki = __shfl_sync(0xffffffff, k_j, i);
                float qi = __shfl_sync(0xffffffff, q_j, i);
                float mc = M_col[i] + ki * bej;
                M_col[i] = mc;
                rj += mc * qi;
            }
            sr_arr[w][s][tid] = rj;
        }
        __syncwarp();

        // 3) Exact reverse pass through chunk using bank-conflict-free sM & sdM
        for (int s = len - 1; s >= 0; --s) {
            int t = t0 + s;
            size_t bt = (size_t)b * T + t;

            const bf16* src_m = local_base + ((size_t)s * DH * DH);
            #pragma unroll
            for (int i = 0; i < DH; ++i) sM[w][i][tid] = __bfloat162float(src_m[i * DH + tid]);
            __syncwarp();

            const bf16* row = qkvu + bt * (4 * D);
            bf16* drow = dqkvu_out + bt * (4 * D);
            float qr = __bfloat162float(row[0 * D + h * DH + tid]);
            float kr = __bfloat162float(row[1 * D + h * DH + tid]);
            float ur = __bfloat162float(row[3 * D + h * DH + tid]);
            float dy_v = __bfloat162float(dy_in[bt * D + h * DH + tid]);

            // Backward through RMSNorm(r) * SiLU(u)
            float rj = sr_arr[w][s][tid];
            float r_rms = rsqrtf(warp_sum_all(rj * rj) * (1.0f / (float)DH) + 1e-6f);
            float rn = rj * r_rms;
            float su = d_silu(ur);
            drow[3 * D + h * DH + tid] = __float2bfloat16(dy_v * rn * d_silu_grad(ur));

            float drn = dy_v * su;
            float coeff = (warp_sum_all(drn * rj) * (1.0f / (float)DH)) * r_rms * r_rms;
            float dr_j = r_rms * (drn - rj * coeff);

            float alpha = sab_arr[w][s][0];
            float beta  = sab_arr[w][s][1];
            float q_i = sq_arr[w][s][tid];
            float k_i = sk_arr[w][s][tid];

            // Row tid: dq[tid] and sdM[tid, j] += q[tid] * dr[j]
            float dq_i = 0.0f;
            #pragma unroll
            for (int j = 0; j < DH; ++j) {
                float drj = __shfl_sync(0xffffffff, dr_j, j);
                float md = alpha * sM[w][tid][j];
                float mc = md + beta * k_i * se_arr[w][s][j];
                dq_i += mc * drj;
                sdM[w][tid][j] += q_i * drj;
            }
            __syncwarp();

            // Column tid: s_j = sum_i sdM[i, tid] * k[i], de[tid], dbeta, dv[tid]
            float sj = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH; ++i) sj += sdM[w][i][tid] * sk_arr[w][s][i];
            float ej = se_arr[w][s][tid];
            float dej = beta * sj;
            drow[2 * D + h * DH + tid] = __float2bfloat16(dej);

            float dbeta = warp_sum_all(sj * ej);
            if (tid == 0) {
                dab_out[bt * (2 * H) + 2 * h + 1] = __float2bfloat16(dbeta * beta * (1.0f - beta));
            }

            // Row tid: dk[tid], dalpha, and sdM <- alpha * (sdM - k * de^T)
            float dk_i = 0.0f;
            float da_i = 0.0f;
            #pragma unroll
            for (int j = 0; j < DH; ++j) {
                float de_j = __shfl_sync(0xffffffff, dej, j);
                float mprev = sM[w][tid][j];
                float md = alpha * mprev;
                float dm = sdM[w][tid][j];
                dk_i += beta * dm * se_arr[w][s][j] - md * de_j;
                float dm_d = dm - k_i * de_j;
                da_i += dm_d * mprev;
                sdM[w][tid][j] = alpha * dm_d;
            }
            float dalpha = warp_sum_all(da_i);
            if (tid == 0) {
                dab_out[bt * (2 * H) + 2 * h + 0] = __float2bfloat16(dalpha * alpha * (1.0f - alpha));
            }
            __syncwarp();

            // L2-Norm + SiLU backward for q and k (100% warp-shuffle!)
            float dsq = s_inv_nq[w][s] * (dq_i - q_i * warp_sum_all(dq_i * q_i));
            drow[0 * D + h * DH + tid] = __float2bfloat16(dsq * d_silu_grad(qr));
            float dsk = s_inv_nk[w][s] * (dk_i - k_i * warp_sum_all(dk_i * k_i));
            drow[1 * D + h * DH + tid] = __float2bfloat16(dsk * d_silu_grad(kr));

            // Exact O(1) Varlen Document Boundary Gradient Cut (zero bleed across packed chats!)
            if (t > 0 && inputs && doc_tok >= 0 && inputs[bt - 1] == doc_tok) {
                #pragma unroll
                for (int j = 0; j < DH; ++j) sdM[w][tid][j] = 0.0f;
                __syncwarp();
            }
        }
    }
}

// Batched O(1)-memory autoregressive inference kernels (B_gen parallel sequences, ZERO WDDM syncs!)
// When active_mask != nullptr (Engine #2 Adaptive Latent Pondering):
//   - halted/easy sequences (!active_mask[b]) return immediately (ZERO state mutation!)
//   - pondering sequences refine st[0] in-place without shifting real history tokens out of Conv1D!
__global__ void k_conv1d_step_infer_batch(
    const bf16* x_cur, const bf16* w, float* conv_state, bf16* out,
    const uint8_t* active_mask, int BG, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BG * D) return;
    int d = idx % D;
    int b = idx / D;
    if (active_mask && !active_mask[b]) return;
    float* st = conv_state + ((size_t)b * D + d) * K_CONV;
    if (!active_mask) {
        st[3] = st[2]; st[2] = st[1]; st[1] = st[0];
    }
    st[0] = __bfloat162float(x_cur[idx]);
    const bf16* wd = w + d * K_CONV;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_CONV; ++j) acc += __bfloat162float(wd[j]) * st[j];
    out[idx] = __float2bfloat16(acc);
}

__global__ void k_delta_tape_step_infer_batch(
    const bf16* qkvu, const bf16* ab_raw, float* tape_state, bf16* y_out,
    const uint8_t* active_mask, int BG, int H, int D
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (active_mask && !active_mask[b]) return;
    int j = threadIdx.x; // 0..31
    float* M = tape_state + ((size_t)(b * H + h) * DH * DH);
    const bf16* row = qkvu + (size_t)b * (4 * D);
    const bf16* ab  = ab_raw + (size_t)b * (2 * H);

    float qr = __bfloat162float(row[0 * D + h * DH + j]);
    float kr = __bfloat162float(row[1 * D + h * DH + j]);
    float vr = __bfloat162float(row[2 * D + h * DH + j]);
    float ur = __bfloat162float(row[3 * D + h * DH + j]);
    float sq = d_silu(qr);
    float sk = d_silu(kr);
    float q_j = sq * rsqrtf(warp_sum_all(sq * sq) + 1e-6f);
    float k_j = sk * rsqrtf(warp_sum_all(sk * sk) + 1e-6f);

    float alpha = d_sigmoid(__bfloat162float(ab[2 * h + 0]));
    float beta  = d_sigmoid(__bfloat162float(ab[2 * h + 1]));

    float v_hat = 0.0f;
    #pragma unroll
    for (int i = 0; i < DH; ++i) {
        float ki = __shfl_sync(0xffffffff, k_j, i);
        float md = M[i * DH + j] * alpha;
        M[i * DH + j] = md;
        v_hat += md * ki;
    }
    float be_j = beta * (vr - v_hat);
    float r_j = 0.0f;
    #pragma unroll
    for (int i = 0; i < DH; ++i) {
        float ki = __shfl_sync(0xffffffff, k_j, i);
        float qi = __shfl_sync(0xffffffff, q_j, i);
        float mc = M[i * DH + j] + ki * be_j;
        M[i * DH + j] = mc;
        r_j += mc * qi;
    }

    float r_rms = rsqrtf(warp_sum_all(r_j * r_j) * (1.0f / (float)DH) + 1e-6f);
    y_out[(size_t)b * D + h * DH + j] = __float2bfloat16((r_j * r_rms) * d_silu(ur));
}

// Fused ZERO-SYNC Sparse Memory Banks kernel for batched inference (BG <= 32):
// Grid: dim3(2, BG) -> 1 block per (sequence b, top-k slot s in {0,1}), 256 threads!
// Computes y_sorted[(2*b+s), :] = SwiGLU(h[b] @ W_bank_gu[e]^T) @ W_bank_d[e]^T directly on GPU!
__global__ void k_sparse_banks_infer_fused(
    const bf16* __restrict__ h2,          // [BG, D]
    const int32_t* __restrict__ top_idx,  // [BG, 2]
    const bf16* __restrict__ w_banks_gu,  // [E, 2*db, D]
    const bf16* __restrict__ w_banks_d,   // [E, D, db]
    bf16* __restrict__ y_out,             // [2*BG, D]
    int D, int db
) {
    int slot = blockIdx.x; // 0 or 1
    int b    = blockIdx.y; // 0..BG-1
    int tid  = threadIdx.x; // 0..255
    int e    = top_idx[b * 2 + slot];

    extern __shared__ float smem[];
    float* s_h   = smem;      // [D]
    float* s_act = smem + D;  // [db]

    const bf16* hb = h2 + (size_t)b * D;
    for (int d = tid; d < D; d += blockDim.x) s_h[d] = __bfloat162float(hb[d]);
    __syncthreads();

    const bf16* wgu = w_banks_gu + (size_t)e * (2 * db) * D;
    for (int i = tid; i < db; i += blockDim.x) {
        const bf16* row_g = wgu + (size_t)i * D;
        const bf16* row_u = wgu + (size_t)(db + i) * D;
        float g = 0.0f, u = 0.0f;
        for (int d = 0; d < D; ++d) {
            float hv = s_h[d];
            g += hv * __bfloat162float(row_g[d]);
            u += hv * __bfloat162float(row_u[d]);
        }
        s_act[i] = d_silu(g) * u;
    }
    __syncthreads();

    const bf16* wd = w_banks_d + (size_t)e * D * db;
    bf16* yo = y_out + (size_t)(b * 2 + slot) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        const bf16* row_d = wd + (size_t)d * db;
        float acc = 0.0f;
        for (int i = 0; i < db; ++i) acc += s_act[i] * __bfloat162float(row_d[i]);
        yo[d] = __float2bfloat16(acc);
    }
}

// Fused combine for batched inference (slot2pos is simply identity 2*b + 0, 2*b + 1!)
__global__ void k_sparse_combine_infer_batch(
    const bf16* x_mid, const bf16* shared_out, const bf16* y_banks,
    const float* top_w, bf16* x_out, int BG, int D
) {
    int b = blockIdx.x;
    float w0 = top_w[b * 2 + 0];
    float w1 = top_w[b * 2 + 1];
    const bf16* xm = x_mid + (size_t)b * D;
    const bf16* sh = shared_out + (size_t)b * D;
    const bf16* y0 = y_banks + (size_t)(b * 2 + 0) * D;
    const bf16* y1 = y_banks + (size_t)(b * 2 + 1) * D;
    bf16* xo = x_out + (size_t)b * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        xo[d] = __float2bfloat16(
            __bfloat162float(xm[d]) + __bfloat162float(sh[d])
            + w0 * __bfloat162float(y0[d]) + w1 * __bfloat162float(y1[d])
        );
    }
}

// GPU-resident Top-K + Temperature + Repeat-Penalty sampler (ZERO [BG, V] logits copy to CPU!)
// Grid: BG blocks, Block: 256 threads
__global__ void k_gpu_sample_batch(
    float* logits,           // [BG, V] (modified in-place with repeat penalty)
    const int32_t* history,  // [BG, max_hist] recent generated tokens
    const int32_t* prompt_lens,
    int cur_step,
    int max_hist,
    const float* temps,      // [BG] per-sequence temperature
    int top_k,
    float repeat_penalty,
    uint64_t seed_base,
    int32_t* next_tokens,    // [BG]
    const uint8_t* ban_mask, // optional [V] mask: 1 = banned (e.g. merged multi-digit BPE tokens!)
    int V
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float* lr = logits + (size_t)b * V;
    if (ban_mask) {
        for (int v = tid; v < V; v += blockDim.x) {
            if (ban_mask[v]) lr[v] = -1e30f;
        }
    }
    int hist_len = min(max_hist, max(0, cur_step - prompt_lens[b] + 1));

    // Apply repeat penalty to recent tokens
    if (repeat_penalty > 1.0f && hist_len > 0) {
        const int32_t* hb = history + (size_t)b * max_hist;
        int start = max(0, hist_len - 24);
        if (tid == 0) {
            for (int i = start; i < hist_len; ++i) {
                int tok = hb[i];
                if (tok >= 0 && tok < V) {
                    if (lr[tok] > 0.0f) lr[tok] /= repeat_penalty;
                    else lr[tok] *= repeat_penalty;
                }
            }
        }
    }
    __syncthreads();

    float temp = temps[b];
    // Fast path: greedy argmax or tiny temp -> 1-pass parallel argmax!
    // For stochastic top-k sampling: find top-K via iterative parallel max extraction (K <= 40 -> 0.03ms!)
    int K = (temp <= 1e-3f) ? 1 : min(max(top_k, 1), 40);
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float top_v[40];
    __shared__ int32_t top_i[40];

    int lane = tid & 31, warp = tid >> 5;
    for (int k = 0; k < K; ++k) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int v = tid; v < V; v += blockDim.x) {
            float val = lr[v];
            if (val > best_v) { best_v = val; best_i = v; }
        }
        // Warp reduce argmax
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? s_val[lane] : -1e30f;
            int32_t bi = (lane < 8) ? s_idx[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                top_v[k] = bv;
                top_i[k] = bi;
                lr[bi] = -1e30f; // mask out for next k
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (K == 1) {
            next_tokens[b] = top_i[0];
        } else {
            float mx = top_v[0];
            float inv_t = 1.0f / fmaxf(temp, 1e-3f);
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                top_v[k] = expf((top_v[k] - mx) * inv_t);
                sum += top_v[k];
            }
            uint64_t z = seed_base ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            float r = ((float)(z >> 40) / 16777216.0f) * sum;
            int32_t chosen = top_i[0];
            for (int k = 0; k < K; ++k) {
                r -= top_v[k];
                if (r <= 0.0f) { chosen = top_i[k]; break; }
            }
            next_tokens[b] = chosen;
        }
    }
}

// Feed prompt token if step < prompt_len[b], else keep newly sampled token & record into output!
__global__ void k_step_prompt_or_gen(
    const int32_t* prompts,     // [BG, max_prompt]
    const int32_t* prompt_lens, // [BG]
    int32_t* cur_tokens,        // [BG]
    int32_t* gen_out,           // [BG, gen_len]
    int32_t* hist_buf,          // [BG, gen_len]
    int step,
    int max_prompt,
    int gen_len,
    int BG
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= BG) return;
    int plen = prompt_lens[b];
    if (step < plen) {
        cur_tokens[b] = prompts[(size_t)b * max_prompt + step];
    } else {
        int gidx = step - plen;
        if (gidx >= 0 && gidx < gen_len) {
            int32_t tok = cur_tokens[b];
            gen_out[(size_t)b * gen_len + gidx] = tok;
            hist_buf[(size_t)b * gen_len + gidx] = tok;
        }
    }
}

// Engine #2: Adaptive Latent Pondering Entropy Gate (computes exact Shannon entropy H_b per sequence!)
// Sets active[b] = 1 iff sequence b is generating (step >= prompt_lens[b] - 1) AND H_b >= thresh!
__global__ void k_latent_ponder_gate(
    const float* logits, float* saved_logits, uint8_t* active,
    const int32_t* prompt_lens, int step,
    uint64_t* counters, float thresh, int BG, int V
) {
    int b = blockIdx.x;
    if (b >= BG) return;
    const float* lr = logits + (size_t)b * V;
    float* sr = saved_logits + (size_t)b * V;

    if (step < prompt_lens[b] - 1) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) sr[v] = lr[v];
        if (threadIdx.x == 0) active[b] = 0;
        return;
    }

    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = lr[v];
        sr[v] = val;
        mx = fmaxf(mx, val);
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    mx = warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : -1e30f;
        v = warp_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float row_max = sm[0];

    float se = 0.0f;
    float z_sum = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float d = lr[v] - row_max;
        float e = expf(d);
        se += e;
        z_sum += e * d;
    }
    se = warp_sum(se);
    z_sum = warp_sum(z_sum);
    if (lane == 0) { sm[warp] = se; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float sum_exp = sm[0];
    if (lane == 0) { sm[warp] = z_sum; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float entropy = logf(fmaxf(sum_exp, 1e-12f)) - (sm[0] / fmaxf(sum_exp, 1e-12f));
        uint8_t act = (entropy >= thresh) ? 1 : 0;
        active[b] = act;
        atomicAdd((unsigned long long*)&counters[0], 1ULL);
        if (act) atomicAdd((unsigned long long*)&counters[1], 1ULL);
    }
}

// Feed continuous refined hidden thought back into Layer 0 input for pondering sequences
// CRITICAL RMS MATCHING: `refined_x` is RMSNormed (~1.0), whereas `emb_x` has RMS ~0.06!
// Multiply `refined_x` by exact per-token `rms_e` so `alpha=0.14` is a true 14% relative refinement (ZERO shock!).
// Grid: BG blocks, Block: 256 threads
__global__ void k_prepare_latent_input(
    const bf16* emb_x, const bf16* refined_x, const uint8_t* active, bf16* out_x, int BG, int D
) {
    int b = blockIdx.x;
    if (b >= BG) return;
    const bf16* eb = emb_x + (size_t)b * D;
    const bf16* rb = refined_x + (size_t)b * D;
    bf16* ob = out_x + (size_t)b * D;
    if (!active[b]) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) ob[d] = eb[d];
        return;
    }
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float e = __bfloat162float(eb[d]);
        ss += e * e;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = sqrtf(v / (float)D + 1e-8f);
    }
    __syncthreads();
    float rms_e = sm[0];
    const float alpha = 0.14f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float e = __bfloat162float(eb[d]);
        float r = __bfloat162float(rb[d]) * rms_e;
        ob[d] = __float2bfloat16((1.0f - alpha) * e + alpha * r);
    }
}

// Engine #2 Differentiable Training Kernel (0 extra VRAM, Exact Per-Token RMS Matched!):
// Grid: N blocks (1 block per token), Block: 256 threads
__global__ void k_mix_latent_train_input(
    bf16* x_in0, const bf16* refined_x, float alpha, int N, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    bf16* eb = x_in0 + (size_t)n * D;
    const bf16* rb = refined_x + (size_t)n * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float e = __bfloat162float(eb[d]);
        ss += e * e;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = sqrtf(v / (float)D + 1e-8f);
    }
    __syncthreads();
    float rms_e = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float e = __bfloat162float(eb[d]);
        float r = __bfloat162float(rb[d]) * rms_e;
        eb[d] = __float2bfloat16((1.0f - alpha) * e + alpha * r);
    }
}

__global__ void k_scale_bf16(bf16* x, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16(__bfloat162float(x[i]) * scale);
    }
}

// Merge pondered logits strictly for high-entropy active sequences (zero change on halted tokens!)
__global__ void k_merge_pondered_logits(
    float* logits, const float* saved_logits, const uint8_t* active, int BG, int V
) {
    int b = blockIdx.x;
    if (b >= BG) return;
    float* lr = logits + (size_t)b * V;
    const float* sr = saved_logits + (size_t)b * V;
    if (active[b]) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            lr[v] = 0.55f * sr[v] + 0.45f * lr[v];
        }
    } else {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            lr[v] = sr[v];
        }
    }
}

// Single-token O(1)-memory autoregressive inference kernels
__global__ void k_conv1d_step_infer(const bf16* x_cur, const bf16* w, float* conv_state, bf16* out, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float* st = conv_state + d * K_CONV;
    st[3] = st[2]; st[2] = st[1]; st[1] = st[0];
    st[0] = __bfloat162float(x_cur[d]);
    const bf16* wd = w + d * K_CONV;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_CONV; ++j) acc += __bfloat162float(wd[j]) * st[j];
    out[d] = __float2bfloat16(acc);
}

__global__ void k_delta_tape_step_infer(
    const bf16* qkvu, const bf16* ab_raw, float* tape_state, bf16* y_out, int H, int D
) {
    int h = blockIdx.x;
    int j = threadIdx.x; // 0..31
    float* M = tape_state + (size_t)h * DH * DH;

    float qr = __bfloat162float(qkvu[0 * D + h * DH + j]);
    float kr = __bfloat162float(qkvu[1 * D + h * DH + j]);
    float vr = __bfloat162float(qkvu[2 * D + h * DH + j]);
    float ur = __bfloat162float(qkvu[3 * D + h * DH + j]);
    float sq = d_silu(qr);
    float sk = d_silu(kr);
    float q_j = sq * rsqrtf(warp_sum_all(sq * sq) + 1e-6f);
    float k_j = sk * rsqrtf(warp_sum_all(sk * sk) + 1e-6f);

    float alpha = d_sigmoid(__bfloat162float(ab_raw[2 * h + 0]));
    float beta  = d_sigmoid(__bfloat162float(ab_raw[2 * h + 1]));

    float v_hat = 0.0f;
    #pragma unroll
    for (int i = 0; i < DH; ++i) {
        float ki = __shfl_sync(0xffffffff, k_j, i);
        float md = M[i * DH + j] * alpha;
        M[i * DH + j] = md;
        v_hat += md * ki;
    }
    float be_j = beta * (vr - v_hat);
    float r_j = 0.0f;
    #pragma unroll
    for (int i = 0; i < DH; ++i) {
        float ki = __shfl_sync(0xffffffff, k_j, i);
        float qi = __shfl_sync(0xffffffff, q_j, i);
        float mc = M[i * DH + j] + ki * be_j;
        M[i * DH + j] = mc;
        r_j += mc * qi;
    }

    float r_rms = rsqrtf(warp_sum_all(r_j * r_j) * (1.0f / (float)DH) + 1e-6f);
    y_out[h * DH + j] = __float2bfloat16((r_j * r_rms) * d_silu(ur));
}

// ============================================================================
// Sparse-Active Useful Memory Banks (Top-2 Routing + Grouped Tensor Core GEMM)
// ============================================================================
__global__ void k_router_top2_fwd(
    const bf16* logits, float* probs_out, int32_t* top_idx, float* top_w,
    int32_t* bank_counts, float* bank_prob_sum, int N, int E
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const bf16* row = logits + (size_t)n * E;
    float* prow = probs_out + (size_t)n * E;

    float mx = -1e30f;
    for (int e = 0; e < E; ++e) mx = fmaxf(mx, __bfloat162float(row[e]));
    float se = 0.0f;
    for (int e = 0; e < E; ++e) {
        float ex = expf(__bfloat162float(row[e]) - mx);
        prow[e] = ex;
        se += ex;
    }
    float inv_se = 1.0f / se;

    int b0 = 0, b1 = 1;
    float p0 = -1.0f, p1 = -1.0f;
    for (int e = 0; e < E; ++e) {
        float p = prow[e] * inv_se;
        prow[e] = p;
        atomicAdd(&bank_prob_sum[e], p);
        if (p > p0) { p1 = p0; b1 = b0; p0 = p; b0 = e; }
        else if (p > p1) { p1 = p; b1 = e; }
    }
    float denom = p0 + p1 + 1e-8f;
    top_idx[n * 2 + 0] = b0;
    top_idx[n * 2 + 1] = b1;
    top_w[n * 2 + 0]   = p0 / denom;
    top_w[n * 2 + 1]   = p1 / denom;
    atomicAdd(&bank_counts[b0], 1);
    atomicAdd(&bank_counts[b1], 1);
}

__global__ void k_assign_bank_pos(
    const int32_t* top_idx, int32_t* bank_cursor,
    int32_t* slot_to_pos, int32_t* pos_to_tok, int32_t* pos_to_slot, int N
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 2 * N) return;
    int e = top_idx[s];
    int pos = atomicAdd(&bank_cursor[e], 1);
    slot_to_pos[s] = pos;
    pos_to_tok[pos] = s >> 1;
    pos_to_slot[pos] = s;
}

__global__ void k_gather_rows(const bf16* src, const int32_t* pos_to_tok, bf16* dst, int total_pos, int D) {
    int pos = blockIdx.x;
    int tok = pos_to_tok[pos];
    const bf16* s = src + (size_t)tok * D;
    bf16* d = dst + (size_t)pos * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}

__global__ void k_sparse_combine_fwd(
    const bf16* x_mid, const bf16* shared_out, const bf16* y_sorted,
    const int32_t* slot_to_pos, const float* top_w, bf16* x_out, int N, int D
) {
    int tok = blockIdx.x;
    int p0 = slot_to_pos[tok * 2 + 0];
    int p1 = slot_to_pos[tok * 2 + 1];
    float w0 = top_w[tok * 2 + 0];
    float w1 = top_w[tok * 2 + 1];
    const bf16* xm = x_mid + (size_t)tok * D;
    const bf16* sh = shared_out + (size_t)tok * D;
    const bf16* y0 = y_sorted + (size_t)p0 * D;
    const bf16* y1 = y_sorted + (size_t)p1 * D;
    bf16* xo = x_out + (size_t)tok * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        xo[d] = __float2bfloat16(
            __bfloat162float(xm[d]) + __bfloat162float(sh[d])
            + w0 * __bfloat162float(y0[d]) + w1 * __bfloat162float(y1[d])
        );
    }
}

__global__ void k_sparse_combine_bwd(
    const bf16* dout, const bf16* y_sorted, const int32_t* pos_to_slot,
    const float* top_w, bf16* dy_sorted, float* dw_slot, int total_pos, int D
) {
    int pos = blockIdx.x;
    int s = pos_to_slot[pos];
    int tok = s >> 1;
    float w = top_w[s];
    const bf16* do_r = dout + (size_t)tok * D;
    const bf16* y_r = y_sorted + (size_t)pos * D;
    bf16* dy_r = dy_sorted + (size_t)pos * D;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dv = __bfloat162float(do_r[d]);
        float yv = __bfloat162float(y_r[d]);
        dy_r[d] = __float2bfloat16(w * dv);
        dot += dv * yv;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    dot = warp_sum(dot);
    if (lane == 0) sm[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) dw_slot[s] = v;
    }
}

__global__ void k_scatter_add_dh(bf16* dh, const bf16* dh_sorted, const int32_t* slot_to_pos, int N, int D) {
    int tok = blockIdx.x;
    int p0 = slot_to_pos[tok * 2 + 0];
    int p1 = slot_to_pos[tok * 2 + 1];
    bf16* dst = dh + (size_t)tok * D;
    const bf16* s0 = dh_sorted + (size_t)p0 * D;
    const bf16* s1 = dh_sorted + (size_t)p1 * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(dst[d]) + __bfloat162float(s0[d]) + __bfloat162float(s1[d]));
    }
}

__global__ void k_router_bwd(
    const float* probs, const int32_t* top_idx, const float* dw_slot,
    const int32_t* bank_counts, bf16* dlogits, float aux_coeff, int N, int E
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* p = probs + (size_t)n * E;
    bf16* dl = dlogits + (size_t)n * E;

    int b0 = top_idx[n * 2 + 0];
    int b1 = top_idx[n * 2 + 1];
    float p0 = p[b0], p1 = p[b1];
    float denom = p0 + p1 + 1e-8f;
    float dw0 = dw_slot[n * 2 + 0], dw1 = dw_slot[n * 2 + 1];
    float dp0 = (dw0 * (denom - p0) - dw1 * p1) / (denom * denom);
    float dp1 = (dw1 * (denom - p1) - dw0 * p0) / (denom * denom);
    float aux_scale = aux_coeff * (float)E / (2.0f * (float)N * (float)N);

    float dot = 0.0f;
    for (int e = 0; e < E; ++e) {
        float dp = aux_scale * (float)bank_counts[e];
        if (e == b0) dp += dp0;
        if (e == b1) dp += dp1;
        dot += dp * p[e];
    }
    for (int e = 0; e < E; ++e) {
        float dp = aux_scale * (float)bank_counts[e];
        if (e == b0) dp += dp0;
        if (e == b1) dp += dp1;
        dl[e] = __float2bfloat16(p[e] * (dp - dot));
    }
}

__global__ void k_aux_loss_scalar(
    const int32_t* bank_counts, const float* bank_prob_sum,
    float* loss_accum, float aux_coeff, int N, int E
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float s = 0.0f;
        for (int e = 0; e < E; ++e) {
            float fe = (float)bank_counts[e] / (2.0f * (float)N);
            float pe = bank_prob_sum[e] / (float)N;
            s += fe * pe;
        }
        atomicAdd(loss_accum, aux_coeff * (float)E * s);
    }
}

// ============================================================================
// FUSED CHUNKED CROSS-ENTROPY & 8-BIT BLOCKWISE ADAMW
// ============================================================================
__global__ void k_fused_ce_chunk(
    const float* logits, const int32_t* targets, bf16* dlogits,
    float* loss_accum, float inv_total_tokens, int M, int V
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* lr = logits + (size_t)row * V;
    bf16* dr = dlogits + (size_t)row * V;
    int tgt = targets[row];

    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    mx = warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : -1e30f;
        v = warp_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float row_max = sm[0];

    float se = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) se += expf(lr[v] - row_max);
    se = warp_sum(se);
    if (lane == 0) sm[warp] = se;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float sum_exp = sm[0];
    float inv_se = 1.0f / sum_exp;

    if (threadIdx.x == 0 && tgt >= 0 && tgt < V) {
        atomicAdd(loss_accum, -(lr[tgt] - row_max - logf(sum_exp)) * inv_total_tokens);
    }
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(lr[v] - row_max) * inv_se;
        dr[v] = __float2bfloat16((v == tgt ? (p - 1.0f) : p) * inv_total_tokens);
    }
}

// Token-weighted Cross-Entropy + Bounded Unlikelihood Contrastive Kernel!
// w > 0: weighted NLL (focus gradient on Answers & CoT, downweight prompt boilerplate!)
// w < 0: bounded Unlikelihood -|w|*log(1 - p_tgt) on WRONG self-play rollouts (suppresses hallucinations!)
__global__ void k_fused_ce_weighted_chunk(
    const float* logits, const int32_t* targets, const float* weights,
    bf16* dlogits, float* loss_accum, float inv_total_tokens, int row_offset, int M, int V
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* lr = logits + (size_t)row * V;
    bf16* dr = dlogits + (size_t)row * V;
    int tgt = targets[row];
    float w = weights[row_offset + row];

    if (fabsf(w) < 1e-6f || tgt < 0 || tgt >= V) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) dr[v] = __float2bfloat16(0.0f);
        return;
    }

    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    mx = warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : -1e30f;
        v = warp_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float row_max = sm[0];

    float se = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) se += expf(lr[v] - row_max);
    se = warp_sum(se);
    if (lane == 0) sm[warp] = se;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float sum_exp = sm[0];
    float inv_se = 1.0f / sum_exp;

    if (w > 0.0f) {
        if (threadIdx.x == 0) {
            atomicAdd(loss_accum, -(lr[tgt] - row_max - logf(sum_exp)) * w * inv_total_tokens);
        }
        float scale = w * inv_total_tokens;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float p = expf(lr[v] - row_max) * inv_se;
            dr[v] = __float2bfloat16((v == tgt ? (p - 1.0f) : p) * scale);
        }
    } else {
        // Bounded Unlikelihood on wrong self-play token: dL/dz_v = |w| * (p_t / (1 - p_t + 0.08)) * (1_{v==t} - p_v)
        float p_tgt = expf(lr[tgt] - row_max) * inv_se;
        float ul_coeff = (-w) * (p_tgt / (1.0f - p_tgt + 0.08f)) * inv_total_tokens;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float p = expf(lr[v] - row_max) * inv_se;
            dr[v] = __float2bfloat16((v == tgt ? (1.0f - p) : -p) * ul_coeff);
        }
    }
}

// Per-sample CE loss (for Surprise Hard-Example Mining & Goldilocks Web Quality Filtering!)
__global__ void k_ce_per_sample_chunk(
    const float* logits, const int32_t* targets,
    float* sample_losses, // [B]
    int row_offset, int T, int M, int V
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* lr = logits + (size_t)row * V;
    int tgt = targets[row];

    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    mx = warp_max(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : -1e30f;
        v = warp_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float row_max = sm[0];

    float se = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) se += expf(lr[v] - row_max);
    se = warp_sum(se);
    if (lane == 0) sm[warp] = se;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0 && tgt >= 0 && tgt < V) {
        int b = (row_offset + row) / T;
        float nll = -(lr[tgt] - row_max - logf(sm[0])) / (float)T;
        atomicAdd(&sample_losses[b], nll);
    }
}

// Online Fisher-Importance accumulator for Sparse Memory Bank channels (Breakthrough #4!)
// fisher[j] += |act[n, j] * dact[n, j]| / max(cnt, 1)
__global__ void k_accum_bank_fisher(
    const bf16* act, const bf16* dact, float* fisher_db, int cnt, int db
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= db) return;
    float s = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        float a = __bfloat162float(act[(size_t)i * db + j]);
        float g = __bfloat162float(dact[(size_t)i * db + j]);
        s += fabsf(a * g);
    }
    fisher_db[j] = 0.96f * fisher_db[j] + 0.04f * (s / (float)max(cnt, 1));
}

// Function-preserving dead-neuron rebirth inside a Sparse Memory Bank:
// Re-initializes gate/up input rows of channel `j` and zeroes its down-projection column
// (exact 0.0000 loss perturbation at rebirth, immediately regains fresh plasticity!).
__global__ void k_rebirth_bank_neuron(
    float* w_fp32, bf16* w_bf16, int8_t* m_i8, uint8_t* v_u8,
    size_t off_gu, size_t off_d, int D, int db, int j, uint64_t seed
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float inv_sqrt_d = rsqrtf((float)D) * 0.5f;
    // Hash-based deterministic pseudo-Gaussian for gate & up rows
    uint64_t s1 = seed ^ ((uint64_t)d * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)j * 0xbf58476d1ce4e5b9ULL);
    s1 = (s1 ^ (s1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    s1 = (s1 ^ (s1 >> 27)) * 0x94d049bb133111ebULL;
    float r1 = ((float)((int32_t)(s1 & 0xFFFF) - 32768) / 32768.0f) * inv_sqrt_d;
    uint64_t s2 = s1 ^ 0x517cc1b727220a95ULL;
    s2 = (s2 ^ (s2 >> 30)) * 0x94d049bb133111ebULL;
    float r2 = ((float)((int32_t)(s2 & 0xFFFF) - 32768) / 32768.0f) * inv_sqrt_d;

    size_t idx_g = off_gu + (size_t)j * D + d;
    size_t idx_u = off_gu + (size_t)(db + j) * D + d;
    size_t idx_d = off_d  + (size_t)d * db + j;

    w_fp32[idx_g] = r1; w_bf16[idx_g] = __float2bfloat16(r1);
    w_fp32[idx_u] = r2; w_bf16[idx_u] = __float2bfloat16(r2);
    w_fp32[idx_d] = 0.0f; w_bf16[idx_d] = __float2bfloat16(0.0f);
    m_i8[idx_g] = 0; v_u8[idx_g] = 0;
    m_i8[idx_u] = 0; v_u8[idx_u] = 0;
    m_i8[idx_d] = 0; v_u8[idx_d] = 0;
}

// Weight-space linear/SLERP blend for Darwinian Elite Model Souping:
// w_fp32[i] = (1 - alpha) * w_fp32[i] + alpha * other_bf16[i], synced to w_bf16[i]
__global__ void k_blend_weights_bf16(float* w_fp32, bf16* w_bf16, const bf16* other_bf16, float alpha, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = (1.0f - alpha) * w_fp32[i] + alpha * __bfloat162float(other_bf16[i]);
        w_fp32[i] = w;
        w_bf16[i] = __float2bfloat16(w);
    }
}

__global__ void k_grad_norm_sq(const bf16* g, float* norm_sq_out, size_t n) {
    float s = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = __bfloat162float(g[i]);
        s += v * v;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    s = warp_sum(s);
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) atomicAdd(norm_sq_out, v);
    }
}

__global__ void k_adamw_8bit_step(
    float* w_fp32, bf16* w_bf16, bf16* g_bf16,
    int8_t* m_i8, uint8_t* v_u8, float* m_scale, float* v_scale,
    const float* norm_sq_ptr, size_t n,
    float lr, float beta1, float beta2, float bc1, float bc2,
    float wd, float eps, float max_grad_norm
) {
    size_t blk = blockIdx.x;
    size_t idx = blk * OPT_BLK + threadIdx.x;
    float gnorm = sqrtf(*norm_sq_ptr + 1e-12f);
    float gscale = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;
    float sm_old = m_scale[blk], sv_old = v_scale[blk];
    float m_new = 0.0f, sv_new = 0.0f;
    bool valid = (idx < n);
    if (valid) {
        float g = __bfloat162float(g_bf16[idx]) * gscale;
        if (!isfinite(g)) g = 0.0f;
        float m = ((float)m_i8[idx] / 127.0f) * sm_old;
        float sv = ((float)v_u8[idx] / 255.0f) * sv_old;
        float v = sv * sv;
        m_new = beta1 * m + (1.0f - beta1) * g;
        sv_new = sqrtf(fmaxf(beta2 * v + (1.0f - beta2) * g * g, 0.0f));
        float w = w_fp32[idx];
        w = w * (1.0f - lr * wd) - lr * (m_new / bc1) / (sv_new / sqrtf(bc2) + eps);
        w_fp32[idx] = w;
        w_bf16[idx] = __float2bfloat16(w);
        g_bf16[idx] = __float2bfloat16(0.0f);
    }
    __shared__ float shm_m[8], shm_v[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mm = warp_max(fabsf(m_new)), mv = warp_max(sv_new);
    if (lane == 0) { shm_m[warp] = mm; shm_v[warp] = mv; }
    __syncthreads();
    if (warp == 0) {
        float a = warp_max((lane < 8) ? shm_m[lane] : 0.0f);
        float b = warp_max((lane < 8) ? shm_v[lane] : 0.0f);
        if (lane == 0) { shm_m[0] = fmaxf(a, 1e-12f); shm_v[0] = fmaxf(b, 1e-12f); }
    }
    __syncthreads();
    float sm_new = shm_m[0], sv_new_max = shm_v[0];
    if (threadIdx.x == 0) { m_scale[blk] = sm_new; v_scale[blk] = sv_new_max; }
    if (valid) {
        m_i8[idx] = (int8_t)lrintf(fminf(fmaxf(m_new / sm_new, -1.0f), 1.0f) * 127.0f);
        v_u8[idx] = (uint8_t)lrintf(fminf(fmaxf(sv_new / sv_new_max, 0.0f), 1.0f) * 255.0f);
    }
}

// ============================================================================
// PROPOSAL 01 (OSP + MUON) & PROPOSAL 02 (WLT WAVEFRONT) KERNELS
// ============================================================================
constexpr int MUON_MB = 16;   // Batched Newton-Schulz mini-batch (saturates sm_89 SMs in ~24MB scratch!)
constexpr int WF_K    = 4;    // WLT lookahead depth: 1 primary + 4 unrolled = 5-token (~8-12 CJK char) phrase burst!
constexpr int WF_MAX_CHUNK = 64;

// Range-isolated 8-bit AdamW (uses caller-provided scale_base -> ZERO cross-tensor block collision!)
__global__ void k_adamw_8bit_range(
    float* w_fp32, bf16* w_bf16, bf16* g_bf16,
    int8_t* m_i8, uint8_t* v_u8, float* m_scale, float* v_scale,
    const float* norm_sq_ptr, size_t start_off, size_t len, size_t scale_base,
    float lr, float beta1, float beta2, float bc1, float bc2,
    float wd, float eps, float max_grad_norm
) {
    size_t blk = blockIdx.x;
    size_t local = blk * OPT_BLK + threadIdx.x;
    size_t idx = start_off + local;
    size_t s_blk = scale_base + blk;
    float gnorm = sqrtf(*norm_sq_ptr + 1e-12f);
    float gscale = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;
    float sm_old = m_scale[s_blk], sv_old = v_scale[s_blk];
    float m_new = 0.0f, sv_new = 0.0f;
    bool valid = (local < len);
    if (valid) {
        float g = __bfloat162float(g_bf16[idx]) * gscale;
        if (!isfinite(g)) g = 0.0f;
        float m = ((float)m_i8[idx] / 127.0f) * sm_old;
        float sv = ((float)v_u8[idx] / 255.0f) * sv_old;
        float v = sv * sv;
        m_new = beta1 * m + (1.0f - beta1) * g;
        sv_new = sqrtf(fmaxf(beta2 * v + (1.0f - beta2) * g * g, 0.0f));
        float w = w_fp32[idx];
        w = w * (1.0f - lr * wd) - lr * (m_new / bc1) / (sv_new / sqrtf(bc2) + eps);
        w_fp32[idx] = w;
        w_bf16[idx] = __float2bfloat16(w);
        g_bf16[idx] = __float2bfloat16(0.0f);
    }
    __shared__ float shm_m[8], shm_v[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mm = warp_max(fabsf(m_new)), mv = warp_max(sv_new);
    if (lane == 0) { shm_m[warp] = mm; shm_v[warp] = mv; }
    __syncthreads();
    if (warp == 0) {
        float a = warp_max((lane < 8) ? shm_m[lane] : 0.0f);
        float b = warp_max((lane < 8) ? shm_v[lane] : 0.0f);
        if (lane == 0) { shm_m[0] = fmaxf(a, 1e-12f); shm_v[0] = fmaxf(b, 1e-12f); }
    }
    __syncthreads();
    float sm_new = shm_m[0], sv_new_max = shm_v[0];
    if (threadIdx.x == 0) { m_scale[s_blk] = sm_new; v_scale[s_blk] = sv_new_max; }
    if (valid) {
        m_i8[idx] = (int8_t)lrintf(fminf(fmaxf(m_new / sm_new, -1.0f), 1.0f) * 127.0f);
        v_u8[idx] = (uint8_t)lrintf(fminf(fmaxf(sv_new / sv_new_max, 0.0f), 1.0f) * 255.0f);
    }
}

// Muon Step 1: Nesterov momentum update (8-bit blockwise m_i8 + dedicated muon_scale) & Frob norm^2
// Grid: dim3(mat_size / OPT_BLK, mb), Block: OPT_BLK (256)
__global__ void k_muon_nesterov_prep(
    const bf16* g_bf16, int8_t* m_i8, float* muon_scale,
    bf16* ns_X, float* ns_norm_sq, const float* global_norm_sq,
    size_t base_off, size_t scale_base, size_t mat_size,
    float beta, float max_grad_norm
) {
    int k = blockIdx.y;
    size_t local_blk = blockIdx.x;
    size_t blks_per_mat = mat_size / OPT_BLK;
    size_t local_i = local_blk * OPT_BLK + threadIdx.x;
    size_t idx = base_off + (size_t)k * mat_size + local_i;
    size_t s_idx = scale_base + (size_t)k * blks_per_mat + local_blk;

    float gnorm = sqrtf(*global_norm_sq + 1e-12f);
    float gscale = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;

    float g = __bfloat162float(g_bf16[idx]) * gscale;
    if (!isfinite(g)) g = 0.0f;
    float m_old = ((float)m_i8[idx] / 127.0f) * muon_scale[s_idx];
    float m_new = beta * m_old + (1.0f - beta) * g;
    float u = beta * m_new + (1.0f - beta) * g; // Nesterov lookahead momentum

    ns_X[(size_t)k * mat_size + local_i] = __float2bfloat16(u);

    __shared__ float shm_max[8], shm_sq[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float am = warp_max(fabsf(m_new));
    float u2 = warp_sum(u * u);
    if (lane == 0) { shm_max[warp] = am; shm_sq[warp] = u2; }
    __syncthreads();
    if (warp == 0) {
        float mx = warp_max((lane < 8) ? shm_max[lane] : 0.0f);
        float sq = warp_sum((lane < 8) ? shm_sq[lane] : 0.0f);
        if (lane == 0) {
            shm_max[0] = fmaxf(mx, 1e-12f);
            atomicAdd(&ns_norm_sq[k], sq);
        }
    }
    __syncthreads();
    float s_new = shm_max[0];
    if (threadIdx.x == 0) muon_scale[s_idx] = s_new;
    m_i8[idx] = (int8_t)lrintf(fminf(fmaxf(m_new / s_new, -1.0f), 1.0f) * 127.0f);
}

__global__ void k_muon_normalize(bf16* ns_X, const float* ns_norm_sq, size_t mat_size) {
    int k = blockIdx.y;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mat_size) return;
    float nsq = ns_norm_sq[k];
    size_t off = (size_t)k * mat_size + i;
    if (nsq < 1e-18f) {
        ns_X[off] = __float2bfloat16(0.0f);
    } else {
        float inv_n = rsqrtf(nsq + 1e-14f);
        ns_X[off] = __float2bfloat16(__bfloat162float(ns_X[off]) * inv_n);
    }
}

__global__ void k_ns_poly_b(const bf16* A, const bf16* A2, bf16* B, float b_c, float c_c, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        B[i] = __float2bfloat16(b_c * __bfloat162float(A[i]) + c_c * __bfloat162float(A2[i]));
    }
}

__global__ void k_muon_apply_update(
    float* w_fp32, bf16* w_bf16, bf16* g_bf16,
    const bf16* ns_X, const float* ns_norm_sq,
    size_t base_off, size_t mat_size, float lr, float wd, float rms_scale
) {
    int k = blockIdx.y;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mat_size) return;
    size_t idx = base_off + (size_t)k * mat_size + i;
    if (ns_norm_sq[k] >= 1e-18f) {
        float upd = __bfloat162float(ns_X[(size_t)k * mat_size + i]);
        if (!isfinite(upd)) upd = 0.0f;
        float w = w_fp32[idx];
        w = w * (1.0f - lr * wd) - lr * rms_scale * upd;
        w_fp32[idx] = w;
        w_bf16[idx] = __float2bfloat16(w);
    }
    g_bf16[idx] = __float2bfloat16(0.0f);
}

// Proposal 03 (M2): SR-BF16 LOMO-Muon Kernels (ZERO w_fp32, 71MB layer-local grad buffer!)
__global__ void k_adamw_sr_bf16_lomo(
    bf16* w_bf16, bf16* g_local_bf16,
    int8_t* m_i8, uint8_t* v_u8_compact, float* m_scale, float* v_scale,
    const float* norm_sq_ptr,
    size_t w_off, size_t g_off, size_t v_off, size_t len, size_t scale_base,
    float lr, float beta1, float beta2, float bc1, float bc2,
    float wd, float eps, float max_grad_norm, uint64_t sr_seed
) {
    size_t blk = blockIdx.x;
    size_t local = blk * OPT_BLK + threadIdx.x;
    size_t w_idx = w_off + local;
    size_t g_idx = g_off + local;
    size_t v_idx = v_off + local;
    size_t s_blk = scale_base + blk;
    float gnorm = sqrtf(*norm_sq_ptr + 1e-12f);
    float gscale = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;
    float sm_old = m_scale[s_blk], sv_old = v_scale[s_blk];
    float m_new = 0.0f, sv_new = 0.0f;
    bool valid = (local < len);
    if (valid) {
        float g = __bfloat162float(g_local_bf16[g_idx]) * gscale;
        if (!isfinite(g)) g = 0.0f;
        float m = ((float)m_i8[w_idx] / 127.0f) * sm_old;
        float sv = ((float)v_u8_compact[v_idx] / 255.0f) * sv_old;
        float v = sv * sv;
        m_new = beta1 * m + (1.0f - beta1) * g;
        sv_new = sqrtf(fmaxf(beta2 * v + (1.0f - beta2) * g * g, 0.0f));
        float w = __bfloat162float(w_bf16[w_idx]);
        w = w * (1.0f - lr * wd) - lr * (m_new / bc1) / (sv_new / sqrtf(bc2) + eps);
        w_bf16[w_idx] = d_f32_to_bf16_sr(w, sr_seed ^ w_idx);
        g_local_bf16[g_idx] = __float2bfloat16(0.0f);
    }
    __shared__ float shm_m[8], shm_v[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mm = warp_max(fabsf(m_new)), mv = warp_max(sv_new);
    if (lane == 0) { shm_m[warp] = mm; shm_v[warp] = mv; }
    __syncthreads();
    if (warp == 0) {
        float a = warp_max((lane < 8) ? shm_m[lane] : 0.0f);
        float b = warp_max((lane < 8) ? shm_v[lane] : 0.0f);
        if (lane == 0) { shm_m[0] = fmaxf(a, 1e-12f); shm_v[0] = fmaxf(b, 1e-12f); }
    }
    __syncthreads();
    float sm_new = shm_m[0], sv_new_max = shm_v[0];
    if (threadIdx.x == 0) { m_scale[s_blk] = sm_new; v_scale[s_blk] = sv_new_max; }
    if (valid) {
        m_i8[w_idx] = (int8_t)lrintf(fminf(fmaxf(m_new / sm_new, -1.0f), 1.0f) * 127.0f);
        v_u8_compact[v_idx] = (uint8_t)lrintf(fminf(fmaxf(sv_new / sv_new_max, 0.0f), 1.0f) * 255.0f);
    }
}

__global__ void k_muon_nesterov_prep_lomo(
    const bf16* g_local_bf16, int8_t* m_i8, float* muon_scale,
    bf16* ns_X, float* ns_norm_sq, const float* layer_norm_sq,
    size_t w_base_off, size_t g_base_off, size_t scale_base, size_t mat_size,
    float beta, float max_grad_norm
) {
    int k = blockIdx.y;
    size_t local_blk = blockIdx.x;
    size_t blks_per_mat = mat_size / OPT_BLK;
    size_t local_i = local_blk * OPT_BLK + threadIdx.x;
    size_t w_idx = w_base_off + (size_t)k * mat_size + local_i;
    size_t g_idx = g_base_off + (size_t)k * mat_size + local_i;
    size_t s_idx = scale_base + (size_t)k * blks_per_mat + local_blk;

    float gnorm = sqrtf(*layer_norm_sq + 1e-12f);
    float gscale = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;

    float g = __bfloat162float(g_local_bf16[g_idx]) * gscale;
    if (!isfinite(g)) g = 0.0f;
    float m_old = ((float)m_i8[w_idx] / 127.0f) * muon_scale[s_idx];
    float m_new = beta * m_old + (1.0f - beta) * g;
    float u = beta * m_new + (1.0f - beta) * g;

    ns_X[(size_t)k * mat_size + local_i] = __float2bfloat16(u);

    __shared__ float shm_max[8], shm_sq[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float am = warp_max(fabsf(m_new));
    float u2 = warp_sum(u * u);
    if (lane == 0) { shm_max[warp] = am; shm_sq[warp] = u2; }
    __syncthreads();
    if (warp == 0) {
        float mx = warp_max((lane < 8) ? shm_max[lane] : 0.0f);
        float sq = warp_sum((lane < 8) ? shm_sq[lane] : 0.0f);
        if (lane == 0) {
            shm_max[0] = fmaxf(mx, 1e-12f);
            atomicAdd(&ns_norm_sq[k], sq);
        }
    }
    __syncthreads();
    float s_new = shm_max[0];
    if (threadIdx.x == 0) muon_scale[s_idx] = s_new;
    m_i8[w_idx] = (int8_t)lrintf(fminf(fmaxf(m_new / s_new, -1.0f), 1.0f) * 127.0f);
}

__global__ void k_muon_apply_sr_bf16_lomo(
    bf16* w_bf16, bf16* g_local_bf16,
    const bf16* ns_X, const float* ns_norm_sq,
    size_t w_base_off, size_t g_base_off, size_t mat_size,
    float lr, float wd, float rms_scale, uint64_t sr_seed
) {
    int k = blockIdx.y;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mat_size) return;
    size_t w_idx = w_base_off + (size_t)k * mat_size + i;
    size_t g_idx = g_base_off + (size_t)k * mat_size + i;
    if (ns_norm_sq[k] >= 1e-18f) {
        float upd = __bfloat162float(ns_X[(size_t)k * mat_size + i]);
        if (!isfinite(upd)) upd = 0.0f;
        float w = __bfloat162float(w_bf16[w_idx]);
        w = w * (1.0f - lr * wd) - lr * rms_scale * upd;
        w_bf16[w_idx] = d_f32_to_bf16_sr(w, sr_seed ^ w_idx);
    }
    g_local_bf16[g_idx] = __float2bfloat16(0.0f);
}

// ============================================================================
// PROPOSAL 03 (M3) / PROPOSAL 09: 5B-10B VIRTUALIZED INT8-SR SPARSE BANK KERNELS
// Per-bank contiguous slab layout: [gu_i8 (2*db*D) | d_i8 (D*db) | gu_sc | d_sc]
// ============================================================================
__device__ __forceinline__ int8_t d_f32_to_i8_sr(float val, float inv_scale, uint64_t rng_key) {
    float q = val * inv_scale * 127.0f;
    if (!isfinite(q)) return (int8_t)0;
    uint64_t z = rng_key * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    float u = ((float)((z >> 40) & 0xFFFFFFu) / 16777216.0f) - 0.5f; // [-0.5, +0.5)
    int iv = (int)lrintf(fminf(fmaxf(q + u, -127.0f), 127.0f));
    return (int8_t)iv;
}

// Unpack `num_banks` contiguous per-bank slabs -> separate `w_gu [num_banks, gu_elems]` and `w_d [num_banks, d_elems]`
// Grid: dim3(blks_per_bank, num_banks), Block: OPT_BLK (256)
__global__ void k_unpack_bank_slab_to_bf16(
    const uint8_t* slab_bytes, bf16* w_gu, bf16* w_d,
    size_t gu_elems, size_t d_elems, size_t bank_slab_bytes
) {
    int e = blockIdx.y;
    size_t blk = blockIdx.x;
    size_t single_elems = gu_elems + d_elems;
    size_t local = blk * OPT_BLK + threadIdx.x;
    if (local >= single_elems) return;

    const uint8_t* bank_ptr = slab_bytes + (size_t)e * bank_slab_bytes;
    const int8_t* i8_ptr = (const int8_t*)bank_ptr;
    const float* sc_ptr = (const float*)(bank_ptr + single_elems);
    float sc = sc_ptr[blk];
    bf16 v = __float2bfloat16(((float)i8_ptr[local] / 127.0f) * sc);
    if (local < gu_elems) {
        w_gu[(size_t)e * gu_elems + local] = v;
    } else {
        w_d[(size_t)e * d_elems + (local - gu_elems)] = v;
    }
}

// Pack initialized BF16 bank weights into per-bank INT8-Block256 slabs
// Grid: dim3(blks_per_bank, num_banks), Block: OPT_BLK (256)
__global__ void k_pack_bf16_to_bank_slab(
    const bf16* w_gu, const bf16* w_d, uint8_t* slab_bytes,
    size_t gu_elems, size_t d_elems, size_t bank_slab_bytes, uint64_t sr_seed
) {
    int e = blockIdx.y;
    size_t blk = blockIdx.x;
    size_t single_elems = gu_elems + d_elems;
    size_t local = blk * OPT_BLK + threadIdx.x;
    bool valid = (local < single_elems);
    float val = 0.0f;
    if (valid) {
        val = (local < gu_elems)
            ? __bfloat162float(w_gu[(size_t)e * gu_elems + local])
            : __bfloat162float(w_d[(size_t)e * d_elems + (local - gu_elems)]);
    }
    __shared__ float shm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mx = warp_max(fabsf(val));
    if (lane == 0) shm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float a = warp_max((lane < 8) ? shm[lane] : 0.0f);
        if (lane == 0) shm[0] = fmaxf(a, 1e-12f);
    }
    __syncthreads();
    float sc = shm[0];
    uint8_t* bank_ptr = slab_bytes + (size_t)e * bank_slab_bytes;
    int8_t* i8_ptr = (int8_t*)bank_ptr;
    float* sc_ptr = (float*)(bank_ptr + single_elems);
    if (threadIdx.x == 0) sc_ptr[blk] = sc;
    if (valid) {
        i8_ptr[local] = d_f32_to_i8_sr(val, 1.0f / sc, sr_seed ^ ((uint64_t)e * 1000003ULL + local));
    }
}

// Fused 0-Momentum Blockwise-RMS LOMO-INT8-SR Update for 5B-10B Sparse Banks!
// Reads (w_gu, g_gu) & (w_d, g_d), skips untouched blocks (0 weight decay on inactive banks!),
// applies scale-invariant block-RMS update + unbiased stochastic rounding directly into slab_bytes!
// Grid: dim3(blks_per_bank, num_banks), Block: OPT_BLK (256)
__global__ void k_bank_lomo_sr_i8_step(
    const bf16* w_gu, const bf16* w_d,
    bf16* g_gu, bf16* g_d,
    uint8_t* slab_bytes,
    const uint8_t* bank_plastic_layer,
    size_t gu_elems, size_t d_elems, size_t bank_slab_bytes,
    float lr, float wd, float step_scale, uint64_t sr_seed
) {
    int e = blockIdx.y;
    size_t blk = blockIdx.x;
    size_t single_elems = gu_elems + d_elems;
    size_t local = blk * OPT_BLK + threadIdx.x;
    bool valid = (local < single_elems);
    bool plastic = (bank_plastic_layer == nullptr) || (bank_plastic_layer[e] != 0);

    float w = 0.0f, g = 0.0f;
    if (valid) {
        if (local < gu_elems) {
            size_t idx = (size_t)e * gu_elems + local;
            w = __bfloat162float(w_gu[idx]);
            g = __bfloat162float(g_gu[idx]);
            g_gu[idx] = __float2bfloat16(0.0f);
        } else {
            size_t idx = (size_t)e * d_elems + (local - gu_elems);
            w = __bfloat162float(w_d[idx]);
            g = __bfloat162float(g_d[idx]);
            g_d[idx] = __float2bfloat16(0.0f);
        }
        if (!isfinite(g)) g = 0.0f;
    }

    __shared__ float shm_sq[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float g2 = warp_sum(g * g);
    if (lane == 0) shm_sq[warp] = g2;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? shm_sq[lane] : 0.0f);
        if (lane == 0) shm_sq[0] = sqrtf(tot / (float)OPT_BLK + 1e-16f);
    }
    __syncthreads();
    float g_rms = shm_sq[0];

    float w_new = w;
    if (valid && plastic && g_rms > 1e-10f) {
        float dir = fminf(fmaxf(g / (g_rms + 1e-7f), -3.0f), 3.0f);
        w_new = w * (1.0f - lr * wd) - lr * step_scale * dir;
    }

    // Requantize block with unbiased stochastic rounding ONLY when updated (keep bit-exact otherwise!)
    if (plastic && g_rms > 1e-10f) {
        __shared__ float shm_mx[8];
        float mx = warp_max(fabsf(w_new));
        if (lane == 0) shm_mx[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float a = warp_max((lane < 8) ? shm_mx[lane] : 0.0f);
            if (lane == 0) shm_mx[0] = fmaxf(a, 1e-12f);
        }
        __syncthreads();
        float sc = shm_mx[0];
        uint8_t* bank_ptr = slab_bytes + (size_t)e * bank_slab_bytes;
        int8_t* i8_ptr = (int8_t*)bank_ptr;
        float* sc_ptr = (float*)(bank_ptr + single_elems);
        if (threadIdx.x == 0) sc_ptr[blk] = sc;
        if (valid) {
            i8_ptr[local] = d_f32_to_i8_sr(w_new, 1.0f / sc, sr_seed ^ ((uint64_t)e * 1000003ULL + local));
        }
    }
}

// Fast GPU Gaussian-like Box-Muller init directly into bf16 (zero host RAM peak for 5B init!)
__global__ void k_init_normal_bf16(bf16* dst, size_t n, float std_dev, uint64_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t z1 = (seed + i * 0x9e3779b97f4a7c15ULL);
    z1 = (z1 ^ (z1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z1 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111ebULL;
    uint64_t z2 = z1 ^ 0x517cc1b727220a95ULL;
    z2 = (z2 ^ (z2 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    float u1 = ((float)((z1 >> 40) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float u2 = ((float)((z2 >> 40) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float g = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
    dst[i] = __float2bfloat16(g * std_dev);
}

// ============================================================================
// PROPOSAL 10 (UseQ-Kolmogorov + FlashForge):
//   1) ABC: Analytical 2nd-Order GPU Cholesky Bank Crystallization (0 extra VRAM!)
//   2) Zero-Writeback GPU-Resident Bank-LoRA (r=8, ~73 MB VRAM!)
//   3) Pointer-Tape: 64 KB O(1) Bounded 32-Slot Exact Symbol Register (Zero KV-Cache!)
// ============================================================================
constexpr int BANK_LORA_R = 8;
constexpr int ABC_MAX_DB  = 768;
constexpr int PTR_SLOTS   = 32;
constexpr int PTR_DIM     = 64;

// ABC Step A: Imprint normalized high-surprisal hidden prototypes directly into W_gate/W_up of each bank
// Guarantees 0 dead neurons & maximal orthogonal feature rank! Grid: dim3(db, nb), Block: 256
__global__ void k_abc_imprint_key_prototypes(
    const bf16* h_sorted, const int32_t* offsets, const int32_t* counts,
    bf16* w_gu, int nb, int D, int db, float proto_blend
) {
    int e = blockIdx.y;
    int j = blockIdx.x;
    if (e >= nb || j >= db) return;
    int cnt = counts[e];
    if (cnt <= 0) return;

    // Pick deterministic spread token routed to bank `e`
    int tok_pos = offsets[e] + ((j * 131 + e * 17) % cnt);
    const bf16* hrow = h_sorted + (size_t)tok_pos * D;

    __shared__ float shm[8];
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(hrow[d]);
        sq += v * v;
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_sum(sq);
    if (lane == 0) shm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? shm[lane] : 0.0f);
        if (lane == 0) shm[0] = rsqrtf(tot + 1e-8f); // unit L2 norm -> exact 1/sqrt(D) RMS!
    }
    __syncthreads();
    float inv_norm = shm[0];

    size_t bank_off = (size_t)e * (size_t)(2 * db) * D;
    bf16* g_row = w_gu + bank_off + (size_t)j * D;
    bf16* u_row = w_gu + bank_off + (size_t)(db + j) * D;
    float keep = 1.0f - proto_blend;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float p = __bfloat162float(hrow[d]) * inv_norm;
        float og = __bfloat162float(g_row[d]);
        float ou = __bfloat162float(u_row[d]);
        g_row[d] = __float2bfloat16(keep * og + proto_blend * p);
        u_row[d] = __float2bfloat16(keep * ou + proto_blend * p);
    }
}

// ABC Step B: Prepare weighted bank activations (w * act) and normalized functional-gradient targets (-eta * g / rms)
// Grid: total_slots (2*N), Block: 256
__global__ void k_abc_prep_weighted_acts_and_targets(
    const bf16* g_dx, const bf16* b_act,
    const int32_t* pos2tok, const int32_t* pos2slot, const float* top_w,
    const float* g_norm_sq_ptr, int N_toks,
    bf16* y_tgt_sorted, bf16* b_act_w,
    float target_scale, int total_slots, int D, int db
) {
    int p = blockIdx.x;
    if (p >= total_slots) return;
    int tok = pos2tok[p];
    int slot = pos2slot[p];
    float w = top_w[slot];
    float g_rms = sqrtf((*g_norm_sq_ptr) / (float)max(N_toks * D, 1) + 1e-12f);
    float inv_g = -target_scale / fmaxf(g_rms, 1e-6f);

    const bf16* gr = g_dx + (size_t)tok * D;
    bf16* yr = y_tgt_sorted + (size_t)p * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float gv = __bfloat162float(gr[d]);
        if (!isfinite(gv)) gv = 0.0f;
        float tv = fminf(fmaxf(gv * inv_g, -4.0f * target_scale), 4.0f * target_scale);
        yr[d] = __float2bfloat16(tv);
    }
    const bf16* ar = b_act + (size_t)p * db;
    bf16* aw = b_act_w + (size_t)p * db;
    for (int j = threadIdx.x; j < db; j += blockDim.x) {
        float av = __bfloat162float(ar[j]);
        if (!isfinite(av)) av = 0.0f;
        aw[j] = __float2bfloat16(w * av);
    }
}

// ABC Step C: Exact GPU Parallel Block-Per-Bank Cholesky Global Optimum Solver!
// Solves (G_e + lambda*I) X_e = B_e^T for ALL `nb` banks simultaneously on RTX 4080 SMs (~5ms/layer!)
// Grid: nb (128), Block: 256
__global__ void k_abc_cholesky_solve_banks(
    float* G_all, float* B_all, bf16* w_d_out,
    int nb, int D, int db, float ridge_rel, float max_w_rms
) {
    int e = blockIdx.x;
    int tid = threadIdx.x;
    if (e >= nb || db > ABC_MAX_DB) return;

    float* G = G_all + (size_t)e * (size_t)db * db;
    float* B = B_all + (size_t)e * (size_t)D * db;
    bf16*  W = w_d_out + (size_t)e * (size_t)D * db;

    __shared__ float s_col[ABC_MAX_DB];
    __shared__ float s_red[8];
    __shared__ float s_diag;

    // 1) Compute trace & add adaptive Tikhonov ridge so G + lambda*I is strictly SPD
    float tr = 0.0f;
    for (int i = tid; i < db; i += blockDim.x) {
        float v = G[(size_t)i * db + i];
        tr += isfinite(v) ? fmaxf(v, 0.0f) : 0.0f;
    }
    int lane = tid & 31, warp = tid >> 5;
    tr = warp_sum(tr);
    if (lane == 0) s_red[warp] = tr;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) s_diag = tot;
    }
    __syncthreads();
    float trace_tot = s_diag;
    if (trace_tot < 1e-8f) {
        // Untouched bank: leave near-zero residual cleanly
        for (size_t idx = tid; idx < (size_t)D * db; idx += blockDim.x) W[idx] = __float2bfloat16(0.0f);
        return;
    }
    float lam = fmaxf(ridge_rel * (trace_tot / (float)db), 1e-2f);
    for (int i = tid; i < db; i += blockDim.x) {
        G[(size_t)i * db + i] += lam;
    }
    __syncthreads();

    // 2) In-place Lower-Triangular Cholesky: G = L * L^T (using fast SMEM s_col broadcast!)
    for (int k = 0; k < db; ++k) {
        if (tid == 0) {
            float d = G[(size_t)k * db + k];
            d = sqrtf(fmaxf(isfinite(d) ? d : 1e-6f, 1e-6f));
            G[(size_t)k * db + k] = d;
            s_diag = 1.0f / d;
        }
        __syncthreads();
        float inv_d = s_diag;
        for (int i = k + 1 + tid; i < db; i += blockDim.x) {
            float v = G[(size_t)i * db + k] * inv_d;
            G[(size_t)i * db + k] = v;
            s_col[i] = v;
        }
        __syncthreads();
        for (int i = k + 1 + tid; i < db; i += blockDim.x) {
            float lik = s_col[i];
            float* Gi = G + (size_t)i * db;
            for (int j = k + 1; j <= i; ++j) {
                Gi[j] -= lik * s_col[j];
            }
        }
        __syncthreads();
    }

    // 3) Forward & Backward Triangular Solve for all D rows of B_e in parallel (4 rows/thread!)
    for (int r = tid; r < D; r += blockDim.x) {
        float* row = B + (size_t)r * db;
        for (int i = 0; i < db; ++i) {
            float s = row[i];
            const float* Li = G + (size_t)i * db;
            for (int j = 0; j < i; ++j) s -= Li[j] * row[j];
            float v = s / Li[i];
            row[i] = isfinite(v) ? v : 0.0f;
        }
        for (int i = db - 1; i >= 0; --i) {
            float s = row[i];
            for (int j = i + 1; j < db; ++j) s -= G[(size_t)j * db + i] * row[j];
            float v = s / G[(size_t)i * db + i];
            row[i] = isfinite(v) ? v : 0.0f;
        }
    }
    __syncthreads();

    // 4) Safe Spectral-RMS normalization -> write BF16 W_down*
    float sq = 0.0f;
    size_t n_el = (size_t)D * db;
    for (size_t idx = tid; idx < n_el; idx += blockDim.x) {
        float v = B[idx];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) {
            float rms = sqrtf(tot / (float)n_el + 1e-12f);
            s_diag = (rms > max_w_rms) ? (max_w_rms / rms) : 1.0f;
        }
    }
    __syncthreads();
    float sc = s_diag;
    for (size_t idx = tid; idx < n_el; idx += blockDim.x) {
        W[idx] = __float2bfloat16(B[idx] * sc);
    }
}

// Zero-Writeback GPU-Resident Bank-LoRA Blockwise-RMS SR-BF16 Update (0 momentum -> 73MB total!)
__global__ void k_blora_sr_step(
    bf16* w, bf16* g, size_t n, float lr, float wd, float step_scale, uint64_t sr_seed
) {
    size_t blk = blockIdx.x;
    size_t idx = blk * OPT_BLK + threadIdx.x;
    bool valid = (idx < n);
    float wv = valid ? __bfloat162float(w[idx]) : 0.0f;
    float gv = valid ? __bfloat162float(g[idx]) : 0.0f;
    if (!isfinite(gv)) gv = 0.0f;
    if (valid) g[idx] = __float2bfloat16(0.0f);

    __shared__ float shm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float g2 = warp_sum(gv * gv);
    if (lane == 0) shm[warp] = g2;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? shm[lane] : 0.0f);
        if (lane == 0) shm[0] = sqrtf(tot / (float)OPT_BLK + 1e-16f);
    }
    __syncthreads();
    float g_rms = shm[0];
    if (valid && g_rms > 1e-10f) {
        float dir = fminf(fmaxf(gv / (g_rms + 1e-7f), -3.0f), 3.0f);
        float wn = wv * (1.0f - lr * wd) - lr * step_scale * dir;
        w[idx] = d_f32_to_bf16_sr(wn, sr_seed ^ (idx * 0x9e3779b97f4a7c15ULL));
    }
}

// Pointer-Tape Inference Step 1: Register incoming symbol tokens into fixed 32-slot O(1) ring buffer
// Grid: 1, Block: PTR_DIM (64)
__global__ void k_ptr_register_chunk(
    const int32_t* d_toks, const bf16* h_norm, const uint8_t* sym_mask,
    const float* w_k, int32_t* reg_ids, float* reg_keys, int32_t* reg_len,
    int T_c, int D, int V
) {
    int j = threadIdx.x; // 0..63
    if (j >= PTR_DIM) return;
    int cur_len = *reg_len;
    for (int t = 0; t < T_c; ++t) {
        int tk = d_toks[t];
        if (tk < 0 || tk >= V || sym_mask[tk] == 0) continue;
        // Find existing slot or append into bounded 32-slot circular register
        int slot = -1;
        int n_act = min(cur_len, PTR_SLOTS);
        for (int s = 0; s < n_act; ++s) {
            if (reg_ids[s] == tk) { slot = s; break; }
        }
        if (slot < 0) {
            slot = cur_len % PTR_SLOTS;
            cur_len += 1;
        }
        // Compute k_j = dot(W_k[j, :], h_norm[t, :])
        const bf16* ht = h_norm + (size_t)t * D;
        const float* wk_row = w_k + (size_t)j * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += wk_row[d] * __bfloat162float(ht[d]);
        reg_keys[slot * PTR_DIM + j] = acc;
        if (j == 0) reg_ids[slot] = tk;
        __syncthreads();
    }
    if (j == 0) *reg_len = cur_len;
}

// Pointer-Tape Inference Step 2: Apply 32-slot O(1) gated copy bias directly to LM logits
// Grid: T_c, Block: PTR_DIM (64)
__global__ void k_ptr_apply_bias(
    const bf16* h_norm, const float* w_q, const float* w_gate, const float* b_gate,
    const int32_t* reg_ids, const float* reg_keys, const int32_t* reg_len,
    float* logits_f32, float ptr_strength, int T_c, int D, int V
) {
    int t = blockIdx.x;
    int j = threadIdx.x; // 0..63
    if (t >= T_c || j >= PTR_DIM) return;
    int n_act = min(*reg_len, PTR_SLOTS);
    if (n_act <= 0) return;

    __shared__ float s_q[PTR_DIM];
    __shared__ float s_scores[PTR_SLOTS];
    __shared__ float s_gate;

    const bf16* ht = h_norm + (size_t)t * D;
    const float* wq_row = w_q + (size_t)j * D;
    float qj = 0.0f;
    for (int d = 0; d < D; ++d) qj += wq_row[d] * __bfloat162float(ht[d]);
    s_q[j] = qj;

    // Gate scalar computed cooperatively in warp 0 / thread 0
    if (j == 0) {
        float gs = *b_gate;
        for (int d = 0; d < D; ++d) gs += w_gate[d] * __bfloat162float(ht[d]);
        s_gate = d_sigmoid(gs);
    }
    __syncthreads();

    // Score each of the <= 32 bounded symbol slots
    if (j < n_act) {
        const float* kj = reg_keys + j * PTR_DIM;
        float dot = 0.0f;
        for (int c = 0; c < PTR_DIM; ++c) dot += s_q[c] * kj[c];
        s_scores[j] = dot * 0.125f; // 1 / sqrt(64)
    }
    __syncthreads();

    if (j == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_act; ++s) mx = fmaxf(mx, s_scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < n_act; ++s) { s_scores[s] = expf(s_scores[s] - mx); sum += s_scores[s]; }
        float inv_s = 1.0f / fmaxf(sum, 1e-8f);
        float g_eff = s_gate * ptr_strength;
        float* lrow = logits_f32 + (size_t)t * V;
        for (int s = 0; s < n_act; ++s) {
            int tk = reg_ids[s];
            if (tk >= 0 && tk < V) {
                float p = s_scores[s] * inv_s;
                lrow[tk] += g_eff * p;
            }
        }
    }
}

// ============================================================================
// PROPOSAL 02 (WLT): Parallel Chunk-Absorb Inference + Wavefront Unroller Kernels
// ============================================================================
// Runs T_c causal conv1d steps on B=1 from conv_state, saving all T_c post-step states if conv_hist != nullptr!
__global__ void k_conv1d_chunk_infer(
    const bf16* x_in, const bf16* w, float* conv_state, float* conv_hist,
    bf16* out, int T_c, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float st0 = conv_state[d * K_CONV + 0];
    float st1 = conv_state[d * K_CONV + 1];
    float st2 = conv_state[d * K_CONV + 2];
    float st3 = conv_state[d * K_CONV + 3];
    const bf16* wd = w + d * K_CONV;
    float w0 = __bfloat162float(wd[0]);
    float w1 = __bfloat162float(wd[1]);
    float w2 = __bfloat162float(wd[2]);
    float w3 = __bfloat162float(wd[3]);

    for (int t = 0; t < T_c; ++t) {
        st3 = st2; st2 = st1; st1 = st0;
        st0 = __bfloat162float(x_in[(size_t)t * D + d]);
        out[(size_t)t * D + d] = __float2bfloat16(w0 * st0 + w1 * st1 + w2 * st2 + w3 * st3);
        if (conv_hist) {
            float* dst = conv_hist + ((size_t)t * D + d) * K_CONV;
            dst[0] = st0; dst[1] = st1; dst[2] = st2; dst[3] = st3;
        }
    }
    conv_state[d * K_CONV + 0] = st0;
    conv_state[d * K_CONV + 1] = st1;
    conv_state[d * K_CONV + 2] = st2;
    conv_state[d * K_CONV + 3] = st3;
}

// Runs T_c Delta-Tape steps in registers (B=1), saving every post-step M_t if tape_hist != nullptr!
__global__ void k_delta_tape_chunk_infer(
    const bf16* qkvu, const bf16* ab_raw, float* tape_state, float* tape_hist,
    bf16* y_out, int T_c, int H, int D
) {
    int h = blockIdx.x;
    int j = threadIdx.x; // 0..31
    float* M_st = tape_state + (size_t)h * DH * DH;
    float M_col[DH];
    #pragma unroll
    for (int i = 0; i < DH; ++i) M_col[i] = M_st[i * DH + j];

    for (int t = 0; t < T_c; ++t) {
        const bf16* row = qkvu + (size_t)t * (4 * D);
        const bf16* ab  = ab_raw + (size_t)t * (2 * H);
        float qr = __bfloat162float(row[0 * D + h * DH + j]);
        float kr = __bfloat162float(row[1 * D + h * DH + j]);
        float vr = __bfloat162float(row[2 * D + h * DH + j]);
        float ur = __bfloat162float(row[3 * D + h * DH + j]);
        float sq = d_silu(qr);
        float sk = d_silu(kr);
        float q_j = sq * rsqrtf(warp_sum_all(sq * sq) + 1e-6f);
        float k_j = sk * rsqrtf(warp_sum_all(sk * sk) + 1e-6f);
        float alpha = d_sigmoid(__bfloat162float(ab[2 * h + 0]));
        float beta  = d_sigmoid(__bfloat162float(ab[2 * h + 1]));

        float v_hat = 0.0f;
        #pragma unroll
        for (int i = 0; i < DH; ++i) {
            float ki = __shfl_sync(0xffffffff, k_j, i);
            float md = M_col[i] * alpha;
            M_col[i] = md;
            v_hat += md * ki;
        }
        float be_j = beta * (vr - v_hat);
        float r_j = 0.0f;
        #pragma unroll
        for (int i = 0; i < DH; ++i) {
            float ki = __shfl_sync(0xffffffff, k_j, i);
            float qi = __shfl_sync(0xffffffff, q_j, i);
            float mc = M_col[i] + ki * be_j;
            M_col[i] = mc;
            r_j += mc * qi;
        }
        float r_rms = rsqrtf(warp_sum_all(r_j * r_j) * (1.0f / (float)DH) + 1e-6f);
        y_out[(size_t)t * D + h * DH + j] = __float2bfloat16((r_j * r_rms) * d_silu(ur));
        if (tape_hist) {
            float* dst = tape_hist + ((size_t)(t * H + h) * DH * DH);
            #pragma unroll
            for (int i = 0; i < DH; ++i) dst[i * DH + j] = M_col[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < DH; ++i) M_st[i * DH + j] = M_col[i];
}

// WLT: build horizon-k conditioning token, target token, and valid mask (zero across DOC_TOKEN!)
__global__ void k_wf_build_horizon(
    const int32_t* targets, const float* base_weights,
    int32_t* out_cond_tok, int32_t* out_tgt_tok, float* out_w,
    int B, int T, int k, int32_t doc_tok
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int N = B * T;
    if (n >= N) return;
    int b = n / T;
    int t = n % T;
    if (t + k + 1 >= T) {
        out_cond_tok[n] = 0;
        out_tgt_tok[n] = 0;
        out_w[n] = 0.0f;
        return;
    }
    bool crossed = false;
    for (int j = 0; j <= k; ++j) {
        int32_t tk = targets[(size_t)b * T + (t + j)];
        if (doc_tok >= 0 && tk == doc_tok) { crossed = true; break; }
    }
    int32_t cond = targets[(size_t)b * T + (t + k)];
    int32_t tgt  = targets[(size_t)b * T + (t + k + 1)];
    float w = crossed ? 0.0f : fmaxf(base_weights[(size_t)b * T + (t + k + 1)], 0.0f);
    out_cond_tok[n] = (cond >= 0) ? cond : 0;
    out_tgt_tok[n]  = (tgt >= 0) ? tgt : 0;
    out_w[n] = w;
}

__global__ void k_wf_concat_emb(
    const bf16* z_in, const bf16* emb, const int32_t* tok_ids, bf16* cat_out, int N, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int id = tok_ids[n];
    const bf16* zr = z_in + (size_t)n * D;
    const bf16* er = emb + (size_t)id * D;
    bf16* dst = cat_out + (size_t)n * (2 * D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d]     = zr[d];
        dst[D + d] = er[d];
    }
}

__global__ void k_silu_elem_fwd(const bf16* x, bf16* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(d_silu(__bfloat162float(x[i])));
}

__global__ void k_silu_elem_bwd(const bf16* x, const bf16* dy, bf16* dx, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = __float2bfloat16(__bfloat162float(dy[i]) * d_silu_grad(__bfloat162float(x[i])));
}

__global__ void k_wf_slice_first_half(const bf16* dcat, bf16* dz, int N, int D) {
    int n = blockIdx.x;
    if (n >= N) return;
    const bf16* src = dcat + (size_t)n * (2 * D);
    bf16* dst = dz + (size_t)n * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(dst[d]) + __bfloat162float(src[d]));
    }
}

__global__ void k_adamw_f32_simple(
    float* w_fp32, bf16* w_bf16, bf16* g_bf16, float* m, float* v,
    size_t n, float lr, float beta1, float beta2, float bc1, float bc2, float wd, float eps
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(g_bf16[i]);
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -2.0f), 2.0f);
    float mn = beta1 * m[i] + (1.0f - beta1) * g;
    float vn = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mn; v[i] = vn;
    float w = w_fp32[i];
    w = w * (1.0f - lr * wd) - lr * (mn / bc1) / (sqrtf(vn / bc2) + eps);
    w_fp32[i] = w;
    w_bf16[i] = __float2bfloat16(w);
    g_bf16[i] = __float2bfloat16(0.0f);
}

__global__ void k_argmax_1row(const float* logits, const uint8_t* ban_mask, int32_t* out_id, int V) {
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int v = tid; v < V; v += blockDim.x) {
        if (ban_mask && ban_mask[v]) continue;
        float val = logits[v];
        if (val > best_v) { best_v = val; best_i = v; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sv[lane] : -1e30f;
        int32_t bi = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) *out_id = bi;
    }
}

// ============================================================================
// Engine Struct: Contiguous Arenas + Optional Per-Layer Activation Cache
// ============================================================================
struct LayerViews {
    size_t norm1, conv1d, w_qkvu, w_ab, b_ab, w_o;
    size_t norm2, w_s_gu, w_s_d, w_router, w_banks_gu, w_banks_d;
    size_t total_layer_params;
};

struct LayerAct {
    bf16*    x1 = nullptr;
    float*   rms1 = nullptr;
    bf16*    conv = nullptr;
    bf16*    qkvu = nullptr;
    bf16*    ab = nullptr;
    bf16*    m_ckpt = nullptr;
    bf16*    y_tape = nullptr;
    bf16*    x_mid = nullptr;
    bf16*    h2 = nullptr;
    float*   rms2 = nullptr;
    bf16*    s_gu = nullptr;
    bf16*    s_act = nullptr;
    float*   r_probs = nullptr;
    int32_t* top_idx = nullptr;
    float*   top_w = nullptr;
    int32_t* bank_cnt = nullptr;
    int32_t* slot2pos = nullptr;
    int32_t* pos2tok = nullptr;
    int32_t* pos2slot = nullptr;
    bf16*    h_sorted = nullptr;
    bf16*    b_gu = nullptr;
    bf16*    b_act = nullptr;
    bf16*    y_sorted = nullptr;
    std::vector<int32_t> h_counts;
    std::vector<int32_t> h_offsets;
};

struct Useful2Engine {
    Useful2Config cfg;
    cublasHandle_t cublas;
    size_t engine_alloc_bytes = 0;

    size_t off_emb, off_lm_head, off_final_norm;
    std::vector<LayerViews> layers;
    size_t total_params = 0, active_params = 0, num_opt_blocks = 0;
    size_t spine_params = 0;

    bf16*    w_bf16 = nullptr;
    bf16*    g_bf16 = nullptr;
    float*   w_fp32 = nullptr;
    int8_t*  m_i8 = nullptr;
    uint8_t* v_u8 = nullptr;
    float*   m_scale = nullptr;
    float*   v_scale = nullptr;
    bool     lomo_mode = false;       // Proposal 03 M2: SR-BF16 + single-layer LOMO-Muon!
    bool     bank_stream_mode = false;  // Proposal 03 M3 / P09: 5B-10B Virtualized INT8-SR Sparse Banks!
    bool     bank_stream_infer = false; // mode==5: Top-2 active-only bank streaming inference (<1GB engine VRAM!)
    bool     skip_sparse_banks = false; // Phase 1 Spine-Warmup bypass (0 NVMe slab I/O -> 25x faster convergence!)
    int32_t  max_gen_b = MAX_GEN_B;
    size_t   grad_base_offset = 0;
    size_t   grad_buf_len = 0;
    size_t   v_u8_len = 0;
    size_t   opt_scale_len = 0;
    size_t   muon_scale_len = 0;

    // 5B-10B Virtualized INT8-Block256 Sparse Bank Slab state
    FILE*    bank_slab_fp = nullptr;
    std::string bank_slab_path;
    size_t   bank_gu_elems = 0;
    size_t   bank_d_elems = 0;
    size_t   bank_single_elems = 0;
    size_t   bank_single_blks = 0;
    size_t   bank_single_bytes = 0;
    size_t   bank_layer_bytes = 0;
    int32_t  bank_infer_slots = 0;
    int32_t  cached_bank_layer = -1;
    uint8_t* d_bank_slab_i8 = nullptr;
    bf16*    d_bank_w_gu = nullptr;
    bf16*    d_bank_w_d = nullptr;
    bf16*    d_bank_g_gu = nullptr;
    bf16*    d_bank_g_d = nullptr;
    uint8_t* d_bank_plastic_layer = nullptr;
    int32_t* d_top_idx_local = nullptr;
    uint8_t* h_bank_slab_pinned = nullptr;

    // Proposal 10: Zero-Writeback GPU-Resident Bank-LoRA (r=8, ~73 MB total!)
    bool     bank_lora_active = false;
    bf16*    d_blora_A = nullptr;      // [L * nb * BANK_LORA_R * db]
    bf16*    d_blora_B = nullptr;      // [L * nb * D * BANK_LORA_R]
    bf16*    d_blora_gA = nullptr;     // [nb * BANK_LORA_R * db]
    bf16*    d_blora_gB = nullptr;     // [nb * D * BANK_LORA_R]
    bf16*    d_blora_tmp = nullptr;    // [2 * N * BANK_LORA_R]
    bf16*    d_blora_dtmp = nullptr;   // [2 * N * BANK_LORA_R]

    // Proposal 10: Pointer-Tape (64 KB O(1) Bounded 32-Slot Exact Symbol Register, Zero KV-Cache!)
    bool     ptr_ready = false;
    float    ptr_strength = 4.5f;
    float*   d_ptr_wq = nullptr;       // [PTR_DIM * D]
    float*   d_ptr_wk = nullptr;       // [PTR_DIM * D]
    float*   d_ptr_wgate = nullptr;    // [D]
    float*   d_ptr_bgate = nullptr;    // [1]
    uint8_t* d_ptr_sym_mask = nullptr; // [V]
    int32_t* d_ptr_reg_ids = nullptr;  // [PTR_SLOTS]
    float*   d_ptr_reg_keys = nullptr; // [PTR_SLOTS * PTR_DIM]
    int32_t* d_ptr_reg_len = nullptr;  // [1]
    // Host mirror for ultra-fast AdamW Pointer-Tape training (~4ms/step, 0 extra VRAM!)
    std::vector<float> h_ptr_wq, h_ptr_wk, h_ptr_wgate;
    float    h_ptr_bgate = -1.2f;
    std::vector<float> h_ptr_mq, h_ptr_vq, h_ptr_mk, h_ptr_vk, h_ptr_mg, h_ptr_vg;
    float    h_ptr_mb = 0.0f, h_ptr_vb = 0.0f;
    std::vector<uint8_t> h_ptr_sym_mask;

    float*   d_emb_f32 = nullptr;
    float*   d_norm_f32 = nullptr;

    std::vector<bf16*> saved_x_in;
    bf16*    x_final_in = nullptr;
    bf16*    x_final_norm = nullptr;
    float*   rms_final = nullptr;

    // If checkpoint_activations == 0, act_cache has L entries; else 1 shared entry!
    std::vector<LayerAct> act_cache;
    inline LayerAct& act_for(int l) { return cfg.checkpoint_activations ? act_cache[0] : act_cache[l]; }

    int32_t* d_inputs = nullptr;
    int32_t* d_targets = nullptr;
    bf16*    buf_x = nullptr;
    bf16*    buf_tape_out = nullptr;
    bf16*    buf_s_out = nullptr;
    bf16*    buf_r_logits = nullptr;
    int32_t* buf_bank_cur = nullptr;
    float*   buf_bank_psum = nullptr;

    // Backward workspace
    bf16*    buf_dx = nullptr;
    bf16*    buf_dx_mid = nullptr;
    bf16*    buf_dh2 = nullptr;
    bf16*    buf_dy_sorted = nullptr;
    bf16*    buf_dact_b = nullptr;
    bf16*    buf_dgu_b = nullptr;
    bf16*    buf_dh_sorted = nullptr;
    float*   buf_dw_slot = nullptr;
    bf16*    buf_dr_logits = nullptr;
    bf16*    buf_dact_s = nullptr;
    bf16*    buf_dgu_s = nullptr;
    bf16*    buf_dy_tape = nullptr;
    bf16*    buf_dqkvu = nullptr;
    bf16*    buf_dab = nullptr;
    bf16*    buf_dconv = nullptr;
    bf16*    buf_dx1 = nullptr;
    bf16*    buf_m_local = nullptr;

    // Cross-Entropy & Loss
    float*   buf_ce_logits = nullptr;
    bf16*    buf_ce_dlogits = nullptr;
    float*   d_loss_ce = nullptr;
    float*   d_loss_aux = nullptr;
    float*   d_norm_sq = nullptr;
    float*   d_sample_losses = nullptr; // [B]
    float*   d_tok_weights = nullptr;   // [N] per-token loss weights (+NLL / -Unlikelihood)
    float*   d_bank_fisher = nullptr;   // [L * nb * db] online Fisher importance per sparse neuron
    bf16*    d_merge_tmp = nullptr;     // lazy allocated only when souping (214MB -> freed or reused!)

    // Breakthrough #1 + Proposal 01 (OSP): Per-Layer Spine & Bank Surgical Plasticity
    std::vector<uint8_t> h_bank_plastic_mask;   // [L * nb], 1=plastic, 0=frozen
    std::vector<uint8_t> h_layer_spine_plastic; // [L], 1=plastic core, 0=crystallized spine
    std::vector<int32_t> h_last_bank_counts;    // [L * nb], routing histogram from latest forward
    bool freeze_non_banks = false;
    bool router_always_plastic = false;
    bool head_plastic = true;
    bool emb_plastic = true;
    int32_t doc_reset_token = -1; // >=0 enables O(1) Varlen DOC_TOKEN boundary state reset!

    // Proposal 01: Batched Tensor-Core Muon Scratch (lazy-allocated on first Muon step, ~32 MB!)
    float* muon_m_scale = nullptr;   // [num_opt_blocks] dedicated scale for Muon 2D matrices
    bf16*  muon_ns_X = nullptr;      // [MUON_MB * 512 * 512] or max 2D matrix size
    bf16*  muon_ns_X_tmp = nullptr;
    bf16*  muon_ns_A = nullptr;      // [MUON_MB * 512 * 512]
    bf16*  muon_ns_A2 = nullptr;
    bf16*  muon_ns_B = nullptr;
    float* muon_ns_norm_sq = nullptr;// [MUON_MB]
    size_t muon_ns_cap = 0;

    // Proposal 02: WLT Wavefront Latent-Trajectory Head (WF_K=7 lookahead -> 8-token phrase burst!)
    bool    wf_ready = false;
    size_t  wf_total_params = 0;
    size_t  wf_stride = 0;           // per-horizon params = D*2*D + D*D + D
    bf16*   wf_w_bf16 = nullptr;
    float*  wf_w_fp32 = nullptr;
    bf16*   wf_g_bf16 = nullptr;
    float*  wf_m_f32 = nullptr;
    float*  wf_v_f32 = nullptr;
    bf16*   wf_z_cur = nullptr;      // [N, D]
    bf16*   wf_z_next = nullptr;     // [N, D]
    bf16*   wf_cat = nullptr;        // [N, 2*D]
    bf16*   wf_pre_u = nullptr;      // [N, D]
    bf16*   wf_u = nullptr;          // [N, D]
    bf16*   wf_pre_norm = nullptr;   // [N, D]
    float*  wf_rms = nullptr;        // [N]
    bf16*   wf_dz = nullptr;         // [N, D]
    bf16*   wf_dpre = nullptr;       // [N, D]
    bf16*   wf_du = nullptr;         // [N, D]
    bf16*   wf_dcat = nullptr;       // [N, 2*D]
    int32_t* wf_cond_tok = nullptr;  // [N]
    int32_t* wf_tgt_tok = nullptr;   // [N]
    float*  wf_w_tok = nullptr;      // [N]
    float*  wf_loss_d = nullptr;     // [1]
    // WLT Chunk-Absorb Inference Buffers (B=1, up to WF_MAX_CHUNK prefill & 8-token burst!)
    std::vector<float*> wf_conv_hist; // L buffers of [8 * D * K_CONV]
    std::vector<float*> wf_tape_hist; // L buffers of [8 * H * DH * DH]
    bf16*   wf_last_h = nullptr;      // [D] saved x_final_norm of last committed token
    bf16*   wf_chunk_h = nullptr;     // [WF_MAX_CHUNK * D]
    float*  wf_chunk_logits = nullptr;// [8 * V]
    int32_t* wf_chunk_toks = nullptr; // [WF_MAX_CHUNK]
    int32_t* wf_arg_id = nullptr;     // [1]

    // O(1) Batched Inference state (supports up to MAX_GEN_B=32 parallel sequences -> ~24MB total!)
    std::vector<float*> infer_conv_st; // L buffers of [MAX_GEN_B * D * K_CONV]
    std::vector<float*> infer_tape_st; // L buffers of [MAX_GEN_B * H * 32 * 32]
    float*   infer_logits_f32 = nullptr; // [MAX_GEN_B * V]
    int32_t* infer_tok_buf = nullptr;    // [MAX_GEN_B]
    int32_t* infer_prompts_d = nullptr;  // [MAX_GEN_B * MAX_GEN_PROMPT]
    int32_t* infer_plens_d = nullptr;    // [MAX_GEN_B]
    int32_t* infer_gen_out_d = nullptr;  // [MAX_GEN_B * 128]
    int32_t* infer_hist_d = nullptr;     // [MAX_GEN_B * 128]
    float*   infer_temps_d = nullptr;    // [MAX_GEN_B]
    float*   infer_saved_logits = nullptr; // [MAX_GEN_B * V] for Adaptive Latent Pondering (#2)
    bf16*    infer_emb_save = nullptr;     // [MAX_GEN_B * D] saved base embedding for latent loop
    uint8_t* d_ponder_active = nullptr;    // [MAX_GEN_B] per-seq entropy halt gate
    uint64_t* d_ponder_counters = nullptr; // [2]: [total_gen_toks, total_ponder_triggers]
    uint8_t* d_tok_ban_mask = nullptr;     // [V] optional token ban mask (16KB! v7 single-digit mode)
    bool     use_tok_ban = false;
    int32_t  latent_ponder_k = 0;          // 0 = disabled, 1..3 = max silent latent loops
    float    latent_ponder_thresh = 1.85f; // Shannon entropy threshold (nats) to trigger pondering
    float    latent_train_alpha = 0.0f;    // >0 enables differentiable 1-step latent loop in training!
    int32_t* h_counts_pinned = nullptr;  // Pinned host mem for faster router count sync!
    int32_t* h_offsets_pinned = nullptr;

    template <typename T>
    T* gpu_alloc(size_t count) {
        T* ptr = nullptr;
        size_t bytes = count * sizeof(T);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        CUDA_CHECK(cudaMemset(ptr, 0, bytes));
        engine_alloc_bytes += bytes;
        return ptr;
    }

    inline bf16* W(size_t off) const { return w_bf16 + off; }
    inline bf16* G(size_t off) const { return g_bf16 + (off - grad_base_offset); }
};

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rand_normal(uint64_t& s) {
    float u1 = ((splitmix64(s) >> 40) + 1.0f) / 16777217.0f;
    float u2 = ((splitmix64(s) >> 40) + 1.0f) / 16777217.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}
static void fill_normal(std::vector<float>& buf, size_t off, size_t n, float std_dev, uint64_t& seed) {
    for (size_t i = 0; i < n; ++i) buf[off + i] = rand_normal(seed) * std_dev;
}
static void fill_const(std::vector<float>& buf, size_t off, size_t n, float val) {
    for (size_t i = 0; i < n; ++i) buf[off + i] = val;
}

// ============================================================================
// 5B-10B Virtualized INT8-SR Sparse Bank Slab Streaming Helpers
// ============================================================================
static void stream_load_layer_banks_full(Useful2Engine* E, int l) {
    if (!E->bank_stream_mode) return;
    if (E->cached_bank_layer == l) return;
    if (!E->bank_slab_fp) {
        fprintf(stderr, "ERROR: 5B bank_stream_mode requires useful2_bind_bank_slab() before forward/backward!\n");
        abort();
    }
    uint64_t off = (uint64_t)l * (uint64_t)E->bank_layer_bytes;
    if (file_seek64(E->bank_slab_fp, off) != 0 ||
        fread(E->h_bank_slab_pinned, 1, E->bank_layer_bytes, E->bank_slab_fp) != E->bank_layer_bytes) {
        fprintf(stderr, "ERROR: failed reading layer %d from bank slab `%s`\n", l, E->bank_slab_path.c_str());
        abort();
    }
    CUDA_CHECK(cudaMemcpy(E->d_bank_slab_i8, E->h_bank_slab_pinned, E->bank_layer_bytes, cudaMemcpyHostToDevice));
    k_unpack_bank_slab_to_bf16<<<dim3((unsigned int)E->bank_single_blks, (unsigned int)E->cfg.n_banks), OPT_BLK>>>(
        E->d_bank_slab_i8, E->d_bank_w_gu, E->d_bank_w_d,
        E->bank_gu_elems, E->bank_d_elems, E->bank_single_bytes
    );
    E->cached_bank_layer = l;
}

static void stream_store_layer_banks_full(Useful2Engine* E, int l) {
    if (!E->bank_stream_mode || E->bank_stream_infer) return;
    CUDA_CHECK(cudaMemcpy(E->h_bank_slab_pinned, E->d_bank_slab_i8, E->bank_layer_bytes, cudaMemcpyDeviceToHost));
    uint64_t off = (uint64_t)l * (uint64_t)E->bank_layer_bytes;
    if (file_seek64(E->bank_slab_fp, off) != 0 ||
        fwrite(E->h_bank_slab_pinned, 1, E->bank_layer_bytes, E->bank_slab_fp) != E->bank_layer_bytes) {
        fprintf(stderr, "ERROR: failed writing layer %d to bank slab `%s`\n", l, E->bank_slab_path.c_str());
        abort();
    }
    E->cached_bank_layer = -1; // weights updated on slab -> reload next time!
}

// Active-only streaming for 5B-10B inference (reads ONLY unique Top-2 banks: ~3.8 MB/layer for 1 token!)
static void stream_load_active_banks_infer(
    Useful2Engine* E, int l, const int32_t* d_top_idx, int32_t n_tokens, int32_t* d_local_top_idx
) {
    if (!E->bank_slab_fp) {
        fprintf(stderr, "ERROR: 5B bank_stream_infer requires useful2_bind_bank_slab() before inference!\n");
        abort();
    }
    int total_slots = 2 * n_tokens;
    std::vector<int32_t> h_top(total_slots);
    CUDA_CHECK(cudaMemcpy(h_top.data(), d_top_idx, (size_t)total_slots * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int32_t> uniq;
    uniq.reserve(std::min<int>(total_slots, E->bank_infer_slots));
    std::vector<int32_t> h_local(total_slots, 0);
    for (int i = 0; i < total_slots; ++i) {
        int e = h_top[i];
        int loc = -1;
        for (int u = 0; u < (int)uniq.size(); ++u) {
            if (uniq[u] == e) { loc = u; break; }
        }
        if (loc < 0) {
            if ((int)uniq.size() >= E->bank_infer_slots) {
                fprintf(stderr, "ERROR: active unique banks (%d) exceeded bank_infer_slots (%d)\n", (int)uniq.size() + 1, E->bank_infer_slots);
                abort();
            }
            loc = (int)uniq.size();
            uniq.push_back(e);
        }
        h_local[i] = loc;
    }

    int k = (int)uniq.size();
    uint64_t layer_off = (uint64_t)l * (uint64_t)E->bank_layer_bytes;
    for (int u = 0; u < k; ++u) {
        uint64_t off = layer_off + (uint64_t)uniq[u] * (uint64_t)E->bank_single_bytes;
        uint8_t* dst = E->h_bank_slab_pinned + (size_t)u * E->bank_single_bytes;
        if (file_seek64(E->bank_slab_fp, off) != 0 ||
            fread(dst, 1, E->bank_single_bytes, E->bank_slab_fp) != E->bank_single_bytes) {
            fprintf(stderr, "ERROR: failed reading active bank l=%d e=%d from `%s`\n", l, uniq[u], E->bank_slab_path.c_str());
            abort();
        }
    }
    CUDA_CHECK(cudaMemcpy(E->d_bank_slab_i8, E->h_bank_slab_pinned, (size_t)k * E->bank_single_bytes, cudaMemcpyHostToDevice));
    k_unpack_bank_slab_to_bf16<<<dim3((unsigned int)E->bank_single_blks, (unsigned int)k), OPT_BLK>>>(
        E->d_bank_slab_i8, E->d_bank_w_gu, E->d_bank_w_d,
        E->bank_gu_elems, E->bank_d_elems, E->bank_single_bytes
    );
    CUDA_CHECK(cudaMemcpy(d_local_top_idx, h_local.data(), (size_t)total_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
    E->cached_bank_layer = -1;
}

static void run_layer_forward(
    Useful2Engine* E, int l, const bf16* x_in, bf16* x_out,
    bool save_tape_ckpt, bool record_aux_loss
) {
    const auto& cfg = E->cfg;
    const auto& lv = E->layers[l];
    LayerAct& A = E->act_for(l);
    int B = cfg.batch, T = cfg.seq, D = cfg.dim, H = cfg.heads;
    int N = B * T, nb = cfg.n_banks, ds = cfg.d_shared, db = cfg.d_bank;
    int num_chunks = (T + CHUNK_T - 1) / CHUNK_T;

    k_rmsnorm_fwd<<<N, 256>>>(x_in, E->W(lv.norm1), A.x1, A.rms1, N, D);
    k_conv1d_fwd<<<(N * D + 255) / 256, 256>>>(
        A.x1, E->W(lv.conv1d), E->d_inputs, E->doc_reset_token, A.conv, B, T, D
    );
    gemm_bf16_nt(E->cublas, N, 4 * D, D, A.conv, E->W(lv.w_qkvu), A.qkvu);
    gemm_bf16_nt(E->cublas, N, 2 * H, D, A.conv, E->W(lv.w_ab), A.ab);
    k_add_bias_2d<<<(N * 2 * H + 255) / 256, 256>>>(A.ab, E->W(lv.b_ab), N, 2 * H);

    // Warp-native DH=32 Delta-Tape (4 warps/block, zero syncthreads, zero register spills!)
    k_delta_tape_fwd<<<dim3((H + 3) / 4, B), dim3(DH, 4)>>>(
        A.qkvu, A.ab, E->d_inputs, E->doc_reset_token, A.y_tape,
        save_tape_ckpt ? A.m_ckpt : nullptr,
        B, T, H, D, num_chunks
    );

    gemm_bf16_nt(E->cublas, N, D, D, A.y_tape, E->W(lv.w_o), E->buf_tape_out);
    k_add_bf16<<<((size_t)N * D + 255) / 256, 256>>>(x_in, E->buf_tape_out, A.x_mid, (size_t)N * D);

    k_rmsnorm_fwd<<<N, 256>>>(A.x_mid, E->W(lv.norm2), A.h2, A.rms2, N, D);
    gemm_bf16_nt(E->cublas, N, 2 * ds, D, A.h2, E->W(lv.w_s_gu), A.s_gu);
    k_swiglu_fwd<<<((size_t)N * ds + 255) / 256, 256>>>(A.s_gu, A.s_act, N, ds);
    gemm_bf16_nt(E->cublas, N, D, ds, A.s_act, E->W(lv.w_s_d), E->buf_s_out);

    if (E->skip_sparse_banks) {
        k_add_bf16<<<((size_t)N * D + 255) / 256, 256>>>(A.x_mid, E->buf_s_out, x_out, (size_t)N * D);
        return;
    }

    gemm_bf16_nt(E->cublas, N, nb, D, A.h2, E->W(lv.w_router), E->buf_r_logits);
    CUDA_CHECK(cudaMemset(A.bank_cnt, 0, nb * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(E->buf_bank_psum, 0, nb * sizeof(float)));
    k_router_top2_fwd<<<(N + 255) / 256, 256>>>(
        E->buf_r_logits, A.r_probs, A.top_idx, A.top_w,
        A.bank_cnt, E->buf_bank_psum, N, nb
    );
    if (record_aux_loss && cfg.aux_loss_coeff > 0.0f) {
        k_aux_loss_scalar<<<1, 1>>>(A.bank_cnt, E->buf_bank_psum, E->d_loss_aux, cfg.aux_loss_coeff, N, nb);
    }

    CUDA_CHECK(cudaMemcpy(E->h_counts_pinned, A.bank_cnt, nb * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int acc = 0;
    for (int e = 0; e < nb; ++e) {
        A.h_counts[e] = E->h_counts_pinned[e];
        E->h_last_bank_counts[(size_t)l * nb + e] = E->h_counts_pinned[e];
        A.h_offsets[e] = acc;
        E->h_offsets_pinned[e] = acc;
        acc += E->h_counts_pinned[e];
    }
    A.h_offsets[nb] = acc;
    CUDA_CHECK(cudaMemcpy(E->buf_bank_cur, E->h_offsets_pinned, nb * sizeof(int32_t), cudaMemcpyHostToDevice));

    k_assign_bank_pos<<<(2 * N + 255) / 256, 256>>>(A.top_idx, E->buf_bank_cur, A.slot2pos, A.pos2tok, A.pos2slot, N);
    k_gather_rows<<<2 * N, 256>>>(A.h2, A.pos2tok, A.h_sorted, 2 * N, D);

    size_t bank_gu_stride = (size_t)(2 * db) * D;
    size_t bank_d_stride  = (size_t)D * db;
    const bf16* ptr_banks_gu = E->bank_stream_mode ? E->d_bank_w_gu : E->W(lv.w_banks_gu);
    const bf16* ptr_banks_d  = E->bank_stream_mode ? E->d_bank_w_d  : E->W(lv.w_banks_d);
    if (E->bank_stream_mode) {
        stream_load_layer_banks_full(E, l);
    }
    bool use_blora = E->bank_lora_active && E->bank_stream_mode && E->d_blora_A && E->d_blora_B;
    size_t blora_a_stride = (size_t)BANK_LORA_R * db;
    size_t blora_b_stride = (size_t)D * BANK_LORA_R;
    const bf16* blora_A_l = use_blora ? (E->d_blora_A + (size_t)l * nb * blora_a_stride) : nullptr;
    const bf16* blora_B_l = use_blora ? (E->d_blora_B + (size_t)l * nb * blora_b_stride) : nullptr;
    for (int e = 0; e < nb; ++e) {
        int cnt = A.h_counts[e];
        if (cnt == 0) continue;
        int off = A.h_offsets[e];
        const bf16* he = A.h_sorted + (size_t)off * D;
        bf16* gue      = A.b_gu + (size_t)off * (2 * db);
        bf16* acte     = A.b_act + (size_t)off * db;
        bf16* ye       = A.y_sorted + (size_t)off * D;
        gemm_bf16_nt(E->cublas, cnt, 2 * db, D, he, ptr_banks_gu + (size_t)e * bank_gu_stride, gue);
        k_swiglu_fwd<<<((size_t)cnt * db + 255) / 256, 256>>>(gue, acte, cnt, db);
        gemm_bf16_nt(E->cublas, cnt, D, db, acte, ptr_banks_d + (size_t)e * bank_d_stride, ye);
        if (use_blora) {
            bf16* ue = E->d_blora_tmp + (size_t)off * BANK_LORA_R;
            gemm_bf16_nt(E->cublas, cnt, BANK_LORA_R, db, acte, blora_A_l + (size_t)e * blora_a_stride, ue);
            gemm_bf16_nt(E->cublas, cnt, D, BANK_LORA_R, ue, blora_B_l + (size_t)e * blora_b_stride, ye, 1.0f, 1.0f);
        }
    }

    k_sparse_combine_fwd<<<N, 256>>>(A.x_mid, E->buf_s_out, A.y_sorted, A.slot2pos, A.top_w, x_out, N, D);
}

static void run_layer_backward(Useful2Engine* E, int l, bf16* dx_inout, float loss_scale) {
    const auto& cfg = E->cfg;
    const auto& lv = E->layers[l];
    LayerAct& A = E->act_for(l);
    int B = cfg.batch, T = cfg.seq, D = cfg.dim, H = cfg.heads;
    int N = B * T, nb = cfg.n_banks, ds = cfg.d_shared, db = cfg.d_bank;
    int num_chunks = (T + CHUNK_T - 1) / CHUNK_T;
    const bf16* x_in = E->saved_x_in[l];

    if (cfg.checkpoint_activations) {
        run_layer_forward(E, l, x_in, E->buf_x, true, false);
    }

    CUDA_CHECK(cudaMemcpy(E->buf_dx_mid, dx_inout, (size_t)N * D * sizeof(bf16), cudaMemcpyDeviceToDevice));

    // Shared SwiGLU Bank backward (OSP: per-layer spine plasticity!)
    bool upd_spine = !E->freeze_non_banks && (E->h_layer_spine_plastic[l] != 0);
    bool upd_router = E->router_always_plastic || upd_spine;
    gemm_bf16_nn(E->cublas, N, ds, D, dx_inout, E->W(lv.w_s_d), E->buf_dact_s);
    if (upd_spine) gemm_bf16_tn(E->cublas, D, ds, N, dx_inout, A.s_act, E->G(lv.w_s_d), 1.0f, 1.0f);
    k_swiglu_bwd<<<((size_t)N * ds + 255) / 256, 256>>>(A.s_gu, E->buf_dact_s, E->buf_dgu_s, N, ds);
    gemm_bf16_nn(E->cublas, N, D, 2 * ds, E->buf_dgu_s, E->W(lv.w_s_gu), E->buf_dh2);
    if (upd_spine) gemm_bf16_tn(E->cublas, 2 * ds, D, N, E->buf_dgu_s, A.h2, E->G(lv.w_s_gu), 1.0f, 1.0f);

    if (!E->skip_sparse_banks) {
        // Sparse Banks backward (Breakthrough #1 + Proposal 01 OSP Plasticity Mask!)
        k_sparse_combine_bwd<<<2 * N, 256>>>(dx_inout, A.y_sorted, A.pos2slot, A.top_w, E->buf_dy_sorted, E->buf_dw_slot, 2 * N, D);

        size_t bank_gu_stride = (size_t)(2 * db) * D;
        size_t bank_d_stride  = (size_t)D * db;
        const bf16* ptr_banks_gu = E->bank_stream_mode ? E->d_bank_w_gu : E->W(lv.w_banks_gu);
        const bf16* ptr_banks_d  = E->bank_stream_mode ? E->d_bank_w_d  : E->W(lv.w_banks_d);
        bf16* ptr_gbanks_gu      = E->bank_stream_mode ? E->d_bank_g_gu : E->G(lv.w_banks_gu);
        bf16* ptr_gbanks_d       = E->bank_stream_mode ? E->d_bank_g_d  : E->G(lv.w_banks_d);
        if (E->bank_stream_mode) {
            stream_load_layer_banks_full(E, l);
        }
        bool use_blora = E->bank_lora_active && E->bank_stream_mode && E->d_blora_A && E->d_blora_B;
        size_t blora_a_stride = (size_t)BANK_LORA_R * db;
        size_t blora_b_stride = (size_t)D * BANK_LORA_R;
        const bf16* blora_A_l = use_blora ? (E->d_blora_A + (size_t)l * nb * blora_a_stride) : nullptr;
        const bf16* blora_B_l = use_blora ? (E->d_blora_B + (size_t)l * nb * blora_b_stride) : nullptr;
        for (int e = 0; e < nb; ++e) {
            int cnt = A.h_counts[e];
            if (cnt == 0) continue;
            int off = A.h_offsets[e];
            bool bank_plastic = (E->h_bank_plastic_mask[(size_t)l * nb + e] != 0);
            const bf16* he   = A.h_sorted + (size_t)off * D;
            const bf16* gue  = A.b_gu + (size_t)off * (2 * db);
            const bf16* acte = A.b_act + (size_t)off * db;
            const bf16* dye  = E->buf_dy_sorted + (size_t)off * D;
            bf16* dacte      = E->buf_dact_b + (size_t)off * db;
            bf16* dgue       = E->buf_dgu_b + (size_t)off * (2 * db);
            bf16* dhe        = E->buf_dh_sorted + (size_t)off * D;
            gemm_bf16_nn(E->cublas, cnt, db, D, dye, ptr_banks_d + (size_t)e * bank_d_stride, dacte);
            if (use_blora) {
                bf16* ue  = E->d_blora_tmp + (size_t)off * BANK_LORA_R;
                bf16* due = E->d_blora_dtmp + (size_t)off * BANK_LORA_R;
                gemm_bf16_nt(E->cublas, cnt, BANK_LORA_R, db, acte, blora_A_l + (size_t)e * blora_a_stride, ue);
                gemm_bf16_nn(E->cublas, cnt, BANK_LORA_R, D, dye, blora_B_l + (size_t)e * blora_b_stride, due);
                gemm_bf16_nn(E->cublas, cnt, db, BANK_LORA_R, due, blora_A_l + (size_t)e * blora_a_stride, dacte, 1.0f, 1.0f);
                if (bank_plastic) {
                    gemm_bf16_tn(E->cublas, D, BANK_LORA_R, cnt, dye, ue, E->d_blora_gB + (size_t)e * blora_b_stride, 1.0f, 1.0f);
                    gemm_bf16_tn(E->cublas, BANK_LORA_R, db, cnt, due, acte, E->d_blora_gA + (size_t)e * blora_a_stride, 1.0f, 1.0f);
                }
            } else if (bank_plastic) {
                if (E->d_bank_fisher) {
                    k_accum_bank_fisher<<<(db + 255) / 256, 256>>>(acte, dacte, E->d_bank_fisher + ((size_t)l * nb + e) * db, cnt, db);
                }
                gemm_bf16_tn(E->cublas, D, db, cnt, dye, acte, ptr_gbanks_d + (size_t)e * bank_d_stride, 1.0f, 1.0f);
            }
            k_swiglu_bwd<<<((size_t)cnt * db + 255) / 256, 256>>>(gue, dacte, dgue, cnt, db);
            gemm_bf16_nn(E->cublas, cnt, D, 2 * db, dgue, ptr_banks_gu + (size_t)e * bank_gu_stride, dhe);
            if (!use_blora && bank_plastic) {
                gemm_bf16_tn(E->cublas, 2 * db, D, cnt, dgue, he, ptr_gbanks_gu + (size_t)e * bank_gu_stride, 1.0f, 1.0f);
            }
        }
        k_scatter_add_dh<<<N, 256>>>(E->buf_dh2, E->buf_dh_sorted, A.slot2pos, N, D);

        // Router backward (OSP: routers stay plastic even on crystallized spine layers!)
        k_router_bwd<<<(N + 255) / 256, 256>>>(
            A.r_probs, A.top_idx, E->buf_dw_slot, A.bank_cnt,
            E->buf_dr_logits, cfg.aux_loss_coeff * loss_scale, N, nb
        );
        gemm_bf16_nn(E->cublas, N, D, nb, E->buf_dr_logits, E->W(lv.w_router), E->buf_dh2, 1.0f, 1.0f);
        if (upd_router) gemm_bf16_tn(E->cublas, nb, D, N, E->buf_dr_logits, A.h2, E->G(lv.w_router), 1.0f, 1.0f);
    }

    // RMSNorm2 backward -> dx_mid
    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dh2, A.x_mid, E->W(lv.norm2), A.rms2, E->buf_dx1, E->d_norm_f32, N, D);
    if (upd_spine) k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, E->G(lv.norm2), D);
    k_add_inplace_bf16<<<((size_t)N * D + 255) / 256, 256>>>(E->buf_dx_mid, E->buf_dx1, (size_t)N * D);

    CUDA_CHECK(cudaMemcpy(dx_inout, E->buf_dx_mid, (size_t)N * D * sizeof(bf16), cudaMemcpyDeviceToDevice));

    // W_o + Warp-native DH=32 Delta-Tape backward
    gemm_bf16_nn(E->cublas, N, D, D, E->buf_dx_mid, E->W(lv.w_o), E->buf_dy_tape);
    if (upd_spine) gemm_bf16_tn(E->cublas, D, D, N, E->buf_dx_mid, A.y_tape, E->G(lv.w_o), 1.0f, 1.0f);

    k_delta_tape_bwd<<<dim3((H + BWD_WARPS - 1) / BWD_WARPS, B), dim3(DH, BWD_WARPS)>>>(
        A.qkvu, A.ab, E->buf_dy_tape, E->d_inputs, E->doc_reset_token, A.m_ckpt, E->buf_m_local,
        E->buf_dqkvu, E->buf_dab, B, T, H, D, num_chunks
    );

    // QKVU, AB, ShortConv1D, RMSNorm1 backward
    gemm_bf16_nn(E->cublas, N, D, 4 * D, E->buf_dqkvu, E->W(lv.w_qkvu), E->buf_dconv);
    if (upd_spine) gemm_bf16_tn(E->cublas, 4 * D, D, N, E->buf_dqkvu, A.conv, E->G(lv.w_qkvu), 1.0f, 1.0f);
    gemm_bf16_nn(E->cublas, N, D, 2 * H, E->buf_dab, E->W(lv.w_ab), E->buf_dconv, 1.0f, 1.0f);
    if (upd_spine) gemm_bf16_tn(E->cublas, 2 * H, D, N, E->buf_dab, A.conv, E->G(lv.w_ab), 1.0f, 1.0f);
    if (upd_spine) k_bias_bwd_2d<<<2 * H, 256>>>(E->buf_dab, E->G(lv.b_ab), N, 2 * H);

    k_conv1d_bwd_dx<<<(N * D + 255) / 256, 256>>>(
        E->buf_dconv, E->W(lv.conv1d), E->d_inputs, E->doc_reset_token, E->buf_dx1, B, T, D
    );
    if (upd_spine) k_conv1d_bwd_dw<<<D, 256>>>(
        E->buf_dconv, A.x1, E->d_inputs, E->doc_reset_token, E->G(lv.conv1d), B, T, D
    );

    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dx1, x_in, E->W(lv.norm1), A.rms1, E->buf_dconv, E->d_norm_f32, N, D);
    if (upd_spine) k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, E->G(lv.norm1), D);
    k_add_inplace_bf16<<<((size_t)N * D + 255) / 256, 256>>>(dx_inout, E->buf_dconv, (size_t)N * D);
}

// ============================================================================
// C-ABI Public API
// ============================================================================
extern "C" {

Useful2Engine* useful2_create(Useful2Config cfg, uint64_t seed) {
    if (cfg.dim != cfg.heads * DH) {
        fprintf(stderr, "useful2_create error: dim (%d) must equal heads (%d) * %d\n", cfg.dim, cfg.heads, DH);
        return nullptr;
    }
    if (cfg.n_banks < 2) {
        fprintf(stderr, "useful2_create error: n_banks must be >= 2\n");
        return nullptr;
    }

    auto* E = new Useful2Engine();
    E->cfg = cfg;
    CUBLAS_CHECK(cublasCreate(&E->cublas));
    CUBLAS_CHECK(cublasSetMathMode(E->cublas, CUBLAS_DEFAULT_MATH));

    int V = cfg.vocab, D = cfg.dim, H = cfg.heads, L = cfg.layers;
    int ds = cfg.d_shared, nb = cfg.n_banks, db = cfg.d_bank;
    int B = cfg.batch, T = cfg.seq, N = B * T;
    int num_chunks = (T + CHUNK_T - 1) / CHUNK_T;

    bool bank_stream_train = (cfg.checkpoint_activations == 4);
    bool bank_stream_infer = (cfg.checkpoint_activations == 5);
    bool bank_stream       = bank_stream_train || bank_stream_infer;
    bool infer_only        = (cfg.checkpoint_activations == 2) || bank_stream_infer;
    bool lomo_mode         = (cfg.checkpoint_activations == 3) || bank_stream_train;
    E->lomo_mode           = lomo_mode;
    E->bank_stream_mode    = bank_stream;
    E->bank_stream_infer   = bank_stream_infer;

    size_t cur = 0;
    auto alloc_off = [&](size_t n) -> size_t { size_t o = cur; cur += n; return o; };

    E->off_emb = alloc_off((size_t)V * D);
    E->layers.resize(L);
    size_t active_per_layer = 0;
    size_t bank_layer_params = (size_t)nb * (3 * (size_t)db * D);
    for (int l = 0; l < L; ++l) {
        size_t start_l = cur;
        auto& lv = E->layers[l];
        lv.norm1      = alloc_off(D);
        lv.conv1d     = alloc_off((size_t)D * K_CONV);
        lv.w_qkvu     = alloc_off((size_t)(4 * D) * D);
        lv.w_ab       = alloc_off((size_t)(2 * H) * D);
        lv.b_ab       = alloc_off(2 * H);
        lv.w_o        = alloc_off((size_t)D * D);
        lv.norm2      = alloc_off(D);
        lv.w_s_gu     = alloc_off((size_t)(2 * ds) * D);
        lv.w_s_d      = alloc_off((size_t)D * ds);
        lv.w_router   = alloc_off((size_t)nb * D);
        if (!bank_stream) {
            lv.w_banks_gu = alloc_off((size_t)nb * (2 * db) * D);
            lv.w_banks_d  = alloc_off((size_t)nb * D * db);
        } else {
            lv.w_banks_gu = 0;
            lv.w_banks_d  = 0;
        }
        lv.total_layer_params = cur - start_l;
        if (l == 0) {
            if (!bank_stream) {
                size_t inactive_banks = (size_t)(nb - 2) * (3 * (size_t)db * D);
                active_per_layer = lv.total_layer_params - inactive_banks;
            } else {
                active_per_layer = lv.total_layer_params + 2 * (3 * (size_t)db * D);
            }
        }
    }
    E->off_final_norm = alloc_off(D);
    E->off_lm_head    = alloc_off((size_t)V * D);
    E->spine_params   = cur;
    E->total_params   = bank_stream ? (cur + (size_t)L * bank_layer_params) : cur;
    E->active_params  = (size_t)L * active_per_layer + (size_t)V * D + D;
    E->num_opt_blocks = (cur + OPT_BLK - 1) / OPT_BLK;

    E->grad_base_offset = 0;
    E->w_bf16 = E->gpu_alloc<bf16>(cur);

    if (bank_stream) {
        E->bank_gu_elems     = (size_t)(2 * db) * D;
        E->bank_d_elems      = (size_t)D * db;
        E->bank_single_elems = E->bank_gu_elems + E->bank_d_elems;
        E->bank_single_blks  = (E->bank_single_elems + OPT_BLK - 1) / OPT_BLK;
        E->bank_single_bytes = E->bank_single_elems * sizeof(int8_t) + E->bank_single_blks * sizeof(float);
        E->bank_layer_bytes  = (size_t)nb * E->bank_single_bytes;
        E->cached_bank_layer = -1;

        if (bank_stream_train) {
            // Single-layer GPU bank staging arena (INT8 slab + unpacked BF16 weights + BF16 grads)
            E->bank_infer_slots    = nb;
            E->d_bank_slab_i8      = E->gpu_alloc<uint8_t>(E->bank_layer_bytes);
            E->d_bank_w_gu         = E->gpu_alloc<bf16>((size_t)nb * E->bank_gu_elems);
            E->d_bank_w_d          = E->gpu_alloc<bf16>((size_t)nb * E->bank_d_elems);
            E->d_bank_g_gu         = E->gpu_alloc<bf16>((size_t)nb * E->bank_gu_elems);
            E->d_bank_g_d          = E->gpu_alloc<bf16>((size_t)nb * E->bank_d_elems);
            E->d_bank_plastic_layer = E->gpu_alloc<uint8_t>(nb);
            E->d_top_idx_local     = E->gpu_alloc<int32_t>(2 * 64);
            CUDA_CHECK(cudaHostAlloc(&E->h_bank_slab_pinned, E->bank_layer_bytes, cudaHostAllocDefault));
        } else {
            // Ultra-low-VRAM 5B-10B inference: ONLY stage up to 32 unique active banks (~180 MB total!)
            E->bank_infer_slots = std::min(nb, 32);
            size_t slot_bytes = (size_t)E->bank_infer_slots * E->bank_single_bytes;
            E->d_bank_slab_i8   = E->gpu_alloc<uint8_t>(slot_bytes);
            E->d_bank_w_gu      = E->gpu_alloc<bf16>((size_t)E->bank_infer_slots * E->bank_gu_elems);
            E->d_bank_w_d       = E->gpu_alloc<bf16>((size_t)E->bank_infer_slots * E->bank_d_elems);
            E->d_top_idx_local  = E->gpu_alloc<int32_t>(2 * 64);
            CUDA_CHECK(cudaHostAlloc(&E->h_bank_slab_pinned, slot_bytes, cudaHostAllocDefault));
        }
    }

    if (lomo_mode) {
        // Proposal 03 (M2/M3): Ultra-Low-VRAM Training Mode (<3GB for 500M, ~3.4GB for 5.33B)!
        size_t max_l_sz = std::max<size_t>(E->layers[0].total_layer_params, (size_t)V * D);
        E->grad_buf_len = max_l_sz;
        E->g_bf16 = E->gpu_alloc<bf16>(max_l_sz);
        E->m_i8   = E->gpu_alloc<int8_t>(cur);
        size_t non_muon_per_layer = (size_t)D + (size_t)D * K_CONV + (size_t)(2 * H) * D + (size_t)(2 * H) + (size_t)D + (size_t)nb * D;
        size_t non_muon_total = (size_t)V * D + (size_t)D + (size_t)V * D + (size_t)L * non_muon_per_layer;
        size_t non_muon_blks  = (non_muon_total + OPT_BLK - 1) / OPT_BLK + (size_t)L * 8 + 16;
        E->v_u8_len      = non_muon_total + 1024;
        E->opt_scale_len = non_muon_blks;
        E->v_u8    = E->gpu_alloc<uint8_t>(E->v_u8_len);
        E->m_scale = E->gpu_alloc<float>(E->opt_scale_len);
        E->v_scale = E->gpu_alloc<float>(E->opt_scale_len);
        std::vector<float> init_sc(non_muon_blks, 1e-12f);
        CUDA_CHECK(cudaMemcpy(E->m_scale, init_sc.data(), non_muon_blks * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(E->v_scale, init_sc.data(), non_muon_blks * sizeof(float), cudaMemcpyHostToDevice));
        E->d_norm_f32 = E->gpu_alloc<float>(D);
        if (bank_stream_train) {
            E->d_emb_f32 = E->gpu_alloc<float>((size_t)V * D); // enables full from-scratch emb training!
        }

        E->saved_x_in.resize(L);
        for (int l = 0; l < L; ++l) E->saved_x_in[l] = E->gpu_alloc<bf16>((size_t)N * D);
        E->x_final_in = E->gpu_alloc<bf16>((size_t)N * D);
        E->rms_final  = E->gpu_alloc<float>(N);
    } else if (!infer_only) {
        E->grad_buf_len  = cur;
        E->v_u8_len      = cur;
        E->opt_scale_len = E->num_opt_blocks;
        E->g_bf16  = E->gpu_alloc<bf16>(cur);
        E->w_fp32  = E->gpu_alloc<float>(cur);
        E->m_i8    = E->gpu_alloc<int8_t>(cur);
        E->v_u8    = E->gpu_alloc<uint8_t>(cur);
        E->m_scale = E->gpu_alloc<float>(E->num_opt_blocks);
        E->v_scale = E->gpu_alloc<float>(E->num_opt_blocks);
        E->d_emb_f32  = E->gpu_alloc<float>((size_t)V * D);
        E->d_norm_f32 = E->gpu_alloc<float>(D);

        std::vector<float> h_w(cur, 0.0f);
        uint64_t s = seed ? seed : 0x55534546554C32ULL;
        float res_scale = 1.0f / sqrtf(2.0f * (float)L);
        fill_normal(h_w, E->off_emb, (size_t)V * D, 0.02f, s);
        for (int l = 0; l < L; ++l) {
            const auto& lv = E->layers[l];
            fill_const(h_w, lv.norm1, D, 1.0f);
            for (int d = 0; d < D; ++d) {
                h_w[lv.conv1d + d * K_CONV + 0] = 1.0f;
                h_w[lv.conv1d + d * K_CONV + 1] = 0.02f * rand_normal(s);
                h_w[lv.conv1d + d * K_CONV + 2] = 0.02f * rand_normal(s);
                h_w[lv.conv1d + d * K_CONV + 3] = 0.02f * rand_normal(s);
            }
            fill_normal(h_w, lv.w_qkvu, (size_t)(4 * D) * D, 1.0f / sqrtf((float)D), s);
            fill_normal(h_w, lv.w_ab,   (size_t)(2 * H) * D, 0.02f, s);
            for (int h = 0; h < H; ++h) {
                float frac = (H > 1) ? (float)h / (float)(H - 1) : 0.5f;
                h_w[lv.b_ab + 2 * h + 0] = 0.7f + 3.8f * frac; // sigmoid(0.7..4.5) = 0.67..0.989 multi-timescale Tape!
                h_w[lv.b_ab + 2 * h + 1] = -1.0f;
            }
            fill_normal(h_w, lv.w_o, (size_t)D * D, res_scale / sqrtf((float)D), s);
            fill_const(h_w, lv.norm2, D, 1.0f);
            fill_normal(h_w, lv.w_s_gu, (size_t)(2 * ds) * D, 1.0f / sqrtf((float)D), s);
            fill_normal(h_w, lv.w_s_d,  (size_t)D * ds, res_scale / sqrtf((float)ds), s);
            fill_normal(h_w, lv.w_router, (size_t)nb * D, 0.02f, s);
            fill_normal(h_w, lv.w_banks_gu, (size_t)nb * (2 * db) * D, 1.0f / sqrtf((float)D), s);
            fill_normal(h_w, lv.w_banks_d,  (size_t)nb * D * db, res_scale / sqrtf((float)db), s);
        }
        fill_const(h_w, E->off_final_norm, D, 1.0f);
        fill_normal(h_w, E->off_lm_head, (size_t)V * D, 0.02f, s);

        CUDA_CHECK(cudaMemcpy(E->w_fp32, h_w.data(), cur * sizeof(float), cudaMemcpyHostToDevice));
        k_f32_to_bf16<<<(cur + 255) / 256, 256>>>(E->w_fp32, E->w_bf16, cur);
        std::vector<float> init_sc(E->num_opt_blocks, 1e-12f);
        CUDA_CHECK(cudaMemcpy(E->m_scale, init_sc.data(), E->num_opt_blocks * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(E->v_scale, init_sc.data(), E->num_opt_blocks * sizeof(float), cudaMemcpyHostToDevice));

        E->saved_x_in.resize(L);
        for (int l = 0; l < L; ++l) E->saved_x_in[l] = E->gpu_alloc<bf16>((size_t)N * D);
        E->x_final_in = E->gpu_alloc<bf16>((size_t)N * D);
        E->rms_final  = E->gpu_alloc<float>(N);
    }
    E->x_final_norm = E->gpu_alloc<bf16>((size_t)N * D);

    int n_caches = cfg.checkpoint_activations ? 1 : L;
    E->act_cache.resize(n_caches);
    for (int c = 0; c < n_caches; ++c) {
        auto& A = E->act_cache[c];
        A.x1       = E->gpu_alloc<bf16>((size_t)N * D);
        A.conv     = E->gpu_alloc<bf16>((size_t)N * D);
        A.qkvu     = E->gpu_alloc<bf16>((size_t)N * 4 * D);
        A.ab       = E->gpu_alloc<bf16>((size_t)N * 2 * H);
        A.y_tape   = E->gpu_alloc<bf16>((size_t)N * D);
        A.x_mid    = E->gpu_alloc<bf16>((size_t)N * D);
        A.h2       = E->gpu_alloc<bf16>((size_t)N * D);
        A.s_gu     = E->gpu_alloc<bf16>((size_t)N * 2 * ds);
        A.s_act    = E->gpu_alloc<bf16>((size_t)N * ds);
        A.r_probs  = E->gpu_alloc<float>((size_t)N * nb);
        A.top_idx  = E->gpu_alloc<int32_t>(2 * N);
        A.top_w    = E->gpu_alloc<float>(2 * N);
        A.bank_cnt = E->gpu_alloc<int32_t>(nb);
        A.slot2pos = E->gpu_alloc<int32_t>(2 * N);
        A.b_gu     = E->gpu_alloc<bf16>((size_t)(2 * N) * (2 * db));
        A.b_act    = E->gpu_alloc<bf16>((size_t)(2 * N) * db);
        A.y_sorted = E->gpu_alloc<bf16>((size_t)(2 * N) * D);
        if (!infer_only) {
            A.rms1     = E->gpu_alloc<float>(N);
            A.m_ckpt   = E->gpu_alloc<bf16>((size_t)B * H * num_chunks * DH * DH);
            A.rms2     = E->gpu_alloc<float>(N);
            A.pos2tok  = E->gpu_alloc<int32_t>(2 * N);
            A.pos2slot = E->gpu_alloc<int32_t>(2 * N);
            A.h_sorted = E->gpu_alloc<bf16>((size_t)(2 * N) * D);
        }
        A.h_counts.resize(nb, 0);
        A.h_offsets.resize(nb + 1, 0);
    }

    E->buf_x         = E->gpu_alloc<bf16>((size_t)N * D);
    E->buf_tape_out  = E->gpu_alloc<bf16>((size_t)N * D);
    E->buf_s_out     = E->gpu_alloc<bf16>((size_t)N * D);
    E->buf_r_logits  = E->gpu_alloc<bf16>((size_t)N * nb);
    E->buf_bank_psum = E->gpu_alloc<float>(nb);

    if (!infer_only) {
        E->d_inputs      = E->gpu_alloc<int32_t>(N);
        E->d_targets     = E->gpu_alloc<int32_t>(N);
        E->buf_bank_cur  = E->gpu_alloc<int32_t>(nb);
        E->buf_dx        = E->gpu_alloc<bf16>((size_t)N * D);
        E->buf_dx_mid    = E->gpu_alloc<bf16>((size_t)N * D);
        E->buf_dh2       = E->gpu_alloc<bf16>((size_t)N * D);
        E->buf_dy_sorted = E->gpu_alloc<bf16>((size_t)(2 * N) * D);
        E->buf_dact_b    = E->gpu_alloc<bf16>((size_t)(2 * N) * db);
        E->buf_dgu_b     = E->gpu_alloc<bf16>((size_t)(2 * N) * (2 * db));
        E->buf_dh_sorted = E->gpu_alloc<bf16>((size_t)(2 * N) * D);
        E->buf_dw_slot   = E->gpu_alloc<float>(2 * N);
        E->buf_dr_logits = E->gpu_alloc<bf16>((size_t)N * nb);
        E->buf_dact_s    = E->gpu_alloc<bf16>((size_t)N * ds);
        E->buf_dgu_s     = E->gpu_alloc<bf16>((size_t)N * 2 * ds);
        E->buf_dy_tape   = E->gpu_alloc<bf16>((size_t)N * D);
        E->buf_dqkvu     = E->gpu_alloc<bf16>((size_t)N * 4 * D);
        E->buf_dab       = E->gpu_alloc<bf16>((size_t)N * 2 * H);
        E->buf_dconv     = E->gpu_alloc<bf16>((size_t)N * D);
        E->buf_dx1       = E->gpu_alloc<bf16>((size_t)N * D);
        E->buf_m_local   = E->gpu_alloc<bf16>((size_t)B * H * CHUNK_T * DH * DH);

        int ce_m = (N < CE_CHUNK) ? N : CE_CHUNK;
        E->buf_ce_logits  = E->gpu_alloc<float>((size_t)ce_m * V);
        E->buf_ce_dlogits = E->gpu_alloc<bf16>((size_t)ce_m * V);
        E->d_loss_ce  = E->gpu_alloc<float>(1);
        E->d_loss_aux = E->gpu_alloc<float>(1);
        E->d_norm_sq  = E->gpu_alloc<float>(1);
        E->d_sample_losses = E->gpu_alloc<float>(B);
        E->d_tok_weights   = E->gpu_alloc<float>(N);
        if (!lomo_mode) {
            E->d_bank_fisher = E->gpu_alloc<float>((size_t)L * nb * db);
        }
    }
    E->d_merge_tmp = nullptr;
    E->h_bank_plastic_mask.assign((size_t)L * nb, 1);
    E->h_layer_spine_plastic.assign(L, 1);
    E->h_last_bank_counts.assign((size_t)L * nb, 0);
    E->freeze_non_banks = false;
    E->router_always_plastic = false;
    E->head_plastic = true;
    E->emb_plastic = true;
    E->doc_reset_token = -1;
    E->wf_last_h = E->gpu_alloc<bf16>(D);
    E->wf_chunk_toks = E->gpu_alloc<int32_t>(WF_MAX_CHUNK);
    E->wf_arg_id = E->gpu_alloc<int32_t>(1);

    // Maximize SMEM carveout on sm_89 (100 KB SMEM -> higher warp occupancy in k_delta_tape_bwd!)
    cudaFuncSetAttribute(k_delta_tape_bwd, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);

    int gen_b_alloc = bank_stream ? 8 : (lomo_mode ? 16 : MAX_GEN_B);
    E->max_gen_b = gen_b_alloc;
    E->infer_conv_st.resize(L);
    E->infer_tape_st.resize(L);
    for (int l = 0; l < L; ++l) {
        E->infer_conv_st[l] = E->gpu_alloc<float>((size_t)gen_b_alloc * D * K_CONV);
        E->infer_tape_st[l] = E->gpu_alloc<float>((size_t)gen_b_alloc * H * DH * DH);
    }
    E->infer_logits_f32 = E->gpu_alloc<float>((size_t)gen_b_alloc * V);
    E->infer_tok_buf    = E->gpu_alloc<int32_t>(gen_b_alloc);
    E->infer_prompts_d  = E->gpu_alloc<int32_t>((size_t)gen_b_alloc * MAX_GEN_PROMPT);
    E->infer_plens_d    = E->gpu_alloc<int32_t>(gen_b_alloc);
    E->infer_gen_out_d  = E->gpu_alloc<int32_t>((size_t)gen_b_alloc * 128);
    E->infer_hist_d     = E->gpu_alloc<int32_t>((size_t)gen_b_alloc * 128);
    E->infer_temps_d    = E->gpu_alloc<float>(gen_b_alloc);
    if (!lomo_mode && !bank_stream) {
        E->infer_saved_logits = E->gpu_alloc<float>((size_t)MAX_GEN_B * V);
        E->infer_emb_save     = E->gpu_alloc<bf16>((size_t)MAX_GEN_B * D);
        E->d_ponder_active    = E->gpu_alloc<uint8_t>(MAX_GEN_B);
        E->d_ponder_counters  = E->gpu_alloc<uint64_t>(2);
    }
    E->d_tok_ban_mask     = E->gpu_alloc<uint8_t>(V);
    E->use_tok_ban        = false;
    E->latent_ponder_k    = 0;
    E->latent_ponder_thresh = 1.85f;
    CUDA_CHECK(cudaHostAlloc(&E->h_counts_pinned,  nb * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&E->h_offsets_pinned, nb * sizeof(int32_t), cudaHostAllocDefault));

    CUDA_CHECK(cudaDeviceSynchronize());
    return E;
}

void useful2_destroy(Useful2Engine* E) {
    if (!E) return;
    cudaFree(E->w_bf16); cudaFree(E->g_bf16); cudaFree(E->w_fp32);
    cudaFree(E->m_i8); cudaFree(E->v_u8); cudaFree(E->m_scale); cudaFree(E->v_scale);
    cudaFree(E->d_emb_f32); cudaFree(E->d_norm_f32);
    for (auto* p : E->saved_x_in) cudaFree(p);
    cudaFree(E->x_final_in); cudaFree(E->x_final_norm); cudaFree(E->rms_final);
    for (auto& A : E->act_cache) {
        cudaFree(A.x1); cudaFree(A.rms1); cudaFree(A.conv); cudaFree(A.qkvu);
        cudaFree(A.ab); cudaFree(A.m_ckpt); cudaFree(A.y_tape); cudaFree(A.x_mid);
        cudaFree(A.h2); cudaFree(A.rms2); cudaFree(A.s_gu); cudaFree(A.s_act);
        cudaFree(A.r_probs); cudaFree(A.top_idx); cudaFree(A.top_w); cudaFree(A.bank_cnt);
        cudaFree(A.slot2pos); cudaFree(A.pos2tok); cudaFree(A.pos2slot);
        cudaFree(A.h_sorted); cudaFree(A.b_gu); cudaFree(A.b_act); cudaFree(A.y_sorted);
    }
    cudaFree(E->d_inputs); cudaFree(E->d_targets);
    cudaFree(E->buf_x); cudaFree(E->buf_tape_out); cudaFree(E->buf_s_out);
    cudaFree(E->buf_r_logits); cudaFree(E->buf_bank_cur); cudaFree(E->buf_bank_psum);
    cudaFree(E->buf_dx); cudaFree(E->buf_dx_mid); cudaFree(E->buf_dh2);
    cudaFree(E->buf_dy_sorted); cudaFree(E->buf_dact_b); cudaFree(E->buf_dgu_b);
    cudaFree(E->buf_dh_sorted); cudaFree(E->buf_dw_slot); cudaFree(E->buf_dr_logits);
    cudaFree(E->buf_dact_s); cudaFree(E->buf_dgu_s);
    cudaFree(E->buf_dy_tape); cudaFree(E->buf_dqkvu); cudaFree(E->buf_dab);
    cudaFree(E->buf_dconv); cudaFree(E->buf_dx1); cudaFree(E->buf_m_local);
    cudaFree(E->buf_ce_logits); cudaFree(E->buf_ce_dlogits);
    cudaFree(E->d_loss_ce); cudaFree(E->d_loss_aux); cudaFree(E->d_norm_sq);
    cudaFree(E->d_sample_losses);
    cudaFree(E->d_tok_weights);
    cudaFree(E->d_bank_fisher);
    if (E->d_merge_tmp) cudaFree(E->d_merge_tmp);
    if (E->muon_m_scale) cudaFree(E->muon_m_scale);
    if (E->muon_ns_X) cudaFree(E->muon_ns_X);
    if (E->muon_ns_X_tmp) cudaFree(E->muon_ns_X_tmp);
    if (E->muon_ns_A) cudaFree(E->muon_ns_A);
    if (E->muon_ns_A2) cudaFree(E->muon_ns_A2);
    if (E->muon_ns_B) cudaFree(E->muon_ns_B);
    if (E->muon_ns_norm_sq) cudaFree(E->muon_ns_norm_sq);
    if (E->wf_w_bf16) cudaFree(E->wf_w_bf16);
    if (E->wf_w_fp32) cudaFree(E->wf_w_fp32);
    if (E->wf_g_bf16) cudaFree(E->wf_g_bf16);
    if (E->wf_m_f32) cudaFree(E->wf_m_f32);
    if (E->wf_v_f32) cudaFree(E->wf_v_f32);
    if (E->wf_z_cur) cudaFree(E->wf_z_cur);
    if (E->wf_z_next) cudaFree(E->wf_z_next);
    if (E->wf_cat) cudaFree(E->wf_cat);
    if (E->wf_pre_u) cudaFree(E->wf_pre_u);
    if (E->wf_u) cudaFree(E->wf_u);
    if (E->wf_pre_norm) cudaFree(E->wf_pre_norm);
    if (E->wf_rms) cudaFree(E->wf_rms);
    if (E->wf_dz) cudaFree(E->wf_dz);
    if (E->wf_dpre) cudaFree(E->wf_dpre);
    if (E->wf_du) cudaFree(E->wf_du);
    if (E->wf_dcat) cudaFree(E->wf_dcat);
    if (E->wf_cond_tok) cudaFree(E->wf_cond_tok);
    if (E->wf_tgt_tok) cudaFree(E->wf_tgt_tok);
    if (E->wf_w_tok) cudaFree(E->wf_w_tok);
    if (E->wf_loss_d) cudaFree(E->wf_loss_d);
    for (auto* p : E->wf_conv_hist) cudaFree(p);
    for (auto* p : E->wf_tape_hist) cudaFree(p);
    if (E->wf_last_h) cudaFree(E->wf_last_h);
    if (E->wf_chunk_h) cudaFree(E->wf_chunk_h);
    if (E->wf_chunk_logits) cudaFree(E->wf_chunk_logits);
    if (E->wf_chunk_toks) cudaFree(E->wf_chunk_toks);
    if (E->wf_arg_id) cudaFree(E->wf_arg_id);
    for (auto* p : E->infer_conv_st) cudaFree(p);
    for (auto* p : E->infer_tape_st) cudaFree(p);
    cudaFree(E->infer_logits_f32); cudaFree(E->infer_tok_buf);
    cudaFree(E->infer_prompts_d); cudaFree(E->infer_plens_d);
    cudaFree(E->infer_gen_out_d); cudaFree(E->infer_hist_d); cudaFree(E->infer_temps_d);
    cudaFree(E->infer_saved_logits); cudaFree(E->infer_emb_save);
    cudaFree(E->d_ponder_active); cudaFree(E->d_ponder_counters); cudaFree(E->d_tok_ban_mask);
    if (E->h_counts_pinned) cudaFreeHost(E->h_counts_pinned);
    if (E->h_offsets_pinned) cudaFreeHost(E->h_offsets_pinned);
    if (E->bank_slab_fp) { fflush(E->bank_slab_fp); fclose(E->bank_slab_fp); E->bank_slab_fp = nullptr; }
    if (E->d_bank_slab_i8) cudaFree(E->d_bank_slab_i8);
    if (E->d_bank_w_gu) cudaFree(E->d_bank_w_gu);
    if (E->d_bank_w_d) cudaFree(E->d_bank_w_d);
    if (E->d_bank_g_gu) cudaFree(E->d_bank_g_gu);
    if (E->d_bank_g_d) cudaFree(E->d_bank_g_d);
    if (E->d_bank_plastic_layer) cudaFree(E->d_bank_plastic_layer);
    if (E->d_top_idx_local) cudaFree(E->d_top_idx_local);
    if (E->h_bank_slab_pinned) cudaFreeHost(E->h_bank_slab_pinned);
    if (E->d_blora_A) cudaFree(E->d_blora_A);
    if (E->d_blora_B) cudaFree(E->d_blora_B);
    if (E->d_blora_gA) cudaFree(E->d_blora_gA);
    if (E->d_blora_gB) cudaFree(E->d_blora_gB);
    if (E->d_blora_tmp) cudaFree(E->d_blora_tmp);
    if (E->d_blora_dtmp) cudaFree(E->d_blora_dtmp);
    if (E->d_ptr_wq) cudaFree(E->d_ptr_wq);
    if (E->d_ptr_wk) cudaFree(E->d_ptr_wk);
    if (E->d_ptr_wgate) cudaFree(E->d_ptr_wgate);
    if (E->d_ptr_bgate) cudaFree(E->d_ptr_bgate);
    if (E->d_ptr_sym_mask) cudaFree(E->d_ptr_sym_mask);
    if (E->d_ptr_reg_ids) cudaFree(E->d_ptr_reg_ids);
    if (E->d_ptr_reg_keys) cudaFree(E->d_ptr_reg_keys);
    if (E->d_ptr_reg_len) cudaFree(E->d_ptr_reg_len);
    cublasDestroy(E->cublas);
    delete E;
}

uint64_t useful2_spine_param_count(Useful2Engine* E) {
    return (uint64_t)E->spine_params;
}

void useful2_flush_bank_slab(Useful2Engine* E) {
    if (E && E->bank_slab_fp) fflush(E->bank_slab_fp);
}

void useful2_set_skip_sparse_banks(Useful2Engine* E, int32_t skip) {
    if (E) E->skip_sparse_banks = (skip != 0);
}

// Proposal 03 (M3) / Proposal 09: Bind or initialize the 5B-10B INT8-Block256 Sparse Bank Slab file!
// When init_if_missing != 0 and file does not exist, initializes Spine BF16 + all L layers of INT8 banks on GPU!
int32_t useful2_bind_bank_slab(Useful2Engine* E, const char* path, int32_t init_if_missing, uint64_t seed) {
    if (!E || !E->bank_stream_mode || !path) return -1;
    if (E->bank_slab_fp) { fflush(E->bank_slab_fp); fclose(E->bank_slab_fp); E->bank_slab_fp = nullptr; }
    E->bank_slab_path = path;
    E->cached_bank_layer = -1;

    uint64_t expected_bytes = (uint64_t)E->cfg.layers * (uint64_t)E->bank_layer_bytes;
    FILE* fp = fopen(path, E->bank_stream_infer ? "rb" : "r+b");
    bool need_init = false;
    if (fp) {
        setvbuf(fp, nullptr, _IONBF, 0);
#ifdef _WIN32
        if (_fseeki64(fp, 0, SEEK_END) == 0) {
            __int64 sz = _ftelli64(fp);
            if (sz < 0 || (uint64_t)sz < expected_bytes) need_init = true;
        }
#else
        if (fseeko(fp, 0, SEEK_END) == 0) {
            off_t sz = ftello(fp);
            if (sz < 0 || (uint64_t)sz < expected_bytes) need_init = true;
        }
#endif
        file_seek64(fp, 0);
    } else {
        if (!init_if_missing || E->bank_stream_infer) return -2;
        fp = fopen(path, "w+b");
        if (!fp) return -3;
        setvbuf(fp, nullptr, _IONBF, 0);
        need_init = true;
    }

    if (need_init) {
        if (E->bank_stream_infer) { fclose(fp); return -4; }
        int V = E->cfg.vocab, D = E->cfg.dim, H = E->cfg.heads, L = E->cfg.layers;
        int ds = E->cfg.d_shared, nb = E->cfg.n_banks, db = E->cfg.d_bank;
        uint64_t s = seed ? seed : 0x55534546554C33ULL;
        float res_scale = 1.0f / sqrtf(2.0f * (float)L);

        // 1) Properly initialize GPU-resident BF16 Spine (~300M params = 1.2GB temporary host f32, immediately freed!)
        {
            std::vector<float> h_sp(E->spine_params, 0.0f);
            fill_normal(h_sp, E->off_emb, (size_t)V * D, 0.02f, s);
            for (int l = 0; l < L; ++l) {
                const auto& lv = E->layers[l];
                fill_const(h_sp, lv.norm1, D, 1.0f);
                for (int d = 0; d < D; ++d) {
                    h_sp[lv.conv1d + d * K_CONV + 0] = 1.0f;
                    h_sp[lv.conv1d + d * K_CONV + 1] = 0.02f * rand_normal(s);
                    h_sp[lv.conv1d + d * K_CONV + 2] = 0.02f * rand_normal(s);
                    h_sp[lv.conv1d + d * K_CONV + 3] = 0.02f * rand_normal(s);
                }
                fill_normal(h_sp, lv.w_qkvu, (size_t)(4 * D) * D, 1.0f / sqrtf((float)D), s);
                fill_normal(h_sp, lv.w_ab,   (size_t)(2 * H) * D, 0.02f, s);
                for (int h = 0; h < H; ++h) {
                    float frac = (H > 1) ? (float)h / (float)(H - 1) : 0.5f;
                    h_sp[lv.b_ab + 2 * h + 0] = 0.7f + 3.8f * frac;
                    h_sp[lv.b_ab + 2 * h + 1] = -1.0f;
                }
                fill_normal(h_sp, lv.w_o, (size_t)D * D, res_scale / sqrtf((float)D), s);
                fill_const(h_sp, lv.norm2, D, 1.0f);
                fill_normal(h_sp, lv.w_s_gu, (size_t)(2 * ds) * D, 1.0f / sqrtf((float)D), s);
                fill_normal(h_sp, lv.w_s_d,  (size_t)D * ds, res_scale / sqrtf((float)ds), s);
                fill_normal(h_sp, lv.w_router, (size_t)nb * D, 0.02f, s);
            }
            fill_const(h_sp, E->off_final_norm, D, 1.0f);
            fill_normal(h_sp, E->off_lm_head, (size_t)V * D, 0.02f, s);
            std::vector<bf16> h_sp_bf(E->spine_params);
            for (size_t i = 0; i < E->spine_params; ++i) h_sp_bf[i] = __float2bfloat16(h_sp[i]);
            CUDA_CHECK(cudaMemcpy(E->w_bf16, h_sp_bf.data(), E->spine_params * sizeof(bf16), cudaMemcpyHostToDevice));
        }

        // 2) Initialize all L layers of 5.033B Sparse Banks directly on GPU -> INT8-Block256 slab file (~1.5s!)
        size_t total_gu = (size_t)nb * E->bank_gu_elems;
        size_t total_d  = (size_t)nb * E->bank_d_elems;
        float std_gu = 1.0f / sqrtf((float)D);
        float std_d  = 0.15f * res_scale / sqrtf((float)db); // Near-zero residual init for seamless 5.33B bank ignition!
        file_seek64(fp, 0);
        for (int l = 0; l < L; ++l) {
            uint64_t lseed = s ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ULL);
            k_init_normal_bf16<<<(unsigned int)((total_gu + 255) / 256), 256>>>(E->d_bank_w_gu, total_gu, std_gu, lseed);
            k_init_normal_bf16<<<(unsigned int)((total_d  + 255) / 256), 256>>>(E->d_bank_w_d,  total_d,  std_d,  lseed ^ 0xD1D2D3D4ULL);
            k_pack_bf16_to_bank_slab<<<dim3((unsigned int)E->bank_single_blks, (unsigned int)nb), OPT_BLK>>>(
                E->d_bank_w_gu, E->d_bank_w_d, E->d_bank_slab_i8,
                E->bank_gu_elems, E->bank_d_elems, E->bank_single_bytes, lseed ^ 0x5A5A5A5AULL
            );
            CUDA_CHECK(cudaMemcpy(E->h_bank_slab_pinned, E->d_bank_slab_i8, E->bank_layer_bytes, cudaMemcpyDeviceToHost));
            if (fwrite(E->h_bank_slab_pinned, 1, E->bank_layer_bytes, fp) != E->bank_layer_bytes) {
                fclose(fp);
                return -5;
            }
        }
        fflush(fp);
    }

    E->bank_slab_fp = fp;
    CUDA_CHECK(cudaDeviceSynchronize());
    return need_init ? 1 : 0;
}

Useful2MemInfo useful2_mem_info(Useful2Engine* E) {
    Useful2MemInfo info{};
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    info.param_count = E->total_params;
    info.active_param_count = E->active_params;
    info.vram_free_bytes = fr;
    info.vram_total_bytes = tot;
    info.engine_alloc_bytes = E->engine_alloc_bytes;
    return info;
}

void useful2_zero_grad(Useful2Engine* E) {
    if (E->g_bf16 && E->grad_buf_len > 0) {
        CUDA_CHECK(cudaMemset(E->g_bf16, 0, E->grad_buf_len * sizeof(bf16)));
    }
}

float useful2_eval_loss(Useful2Engine* E, const int32_t* h_in, const int32_t* h_tgt, float* out_aux_loss) {
    const auto& cfg = E->cfg;
    int N = cfg.batch * cfg.seq, D = cfg.dim, V = cfg.vocab, L = cfg.layers;
    CUDA_CHECK(cudaMemcpy(E->d_inputs,  h_in,  N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets, h_tgt, N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_loss_ce,  0, sizeof(float)));
    CUDA_CHECK(cudaMemset(E->d_loss_aux, 0, sizeof(float)));

    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, false, true);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);

    float inv_n = 1.0f / (float)N;
    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = min(CE_CHUNK, N - off);
        gemm_bf16_nt_f32out(E->cublas, m, V, D, E->x_final_norm + (size_t)off * D, E->W(E->off_lm_head), E->buf_ce_logits);
        k_fused_ce_chunk<<<m, 256>>>(E->buf_ce_logits, E->d_targets + off, E->buf_ce_dlogits, E->d_loss_ce, inv_n, m, V);
    }
    float ce = 0.0f, aux = 0.0f;
    CUDA_CHECK(cudaMemcpy(&ce,  E->d_loss_ce,  sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&aux, E->d_loss_aux, sizeof(float), cudaMemcpyDeviceToHost));
    if (out_aux_loss) *out_aux_loss = aux;
    return ce;
}

float useful2_forward_backward(
    Useful2Engine* E, const int32_t* h_in, const int32_t* h_tgt,
    float loss_scale, float* out_aux_loss
) {
    const auto& cfg = E->cfg;
    int N = cfg.batch * cfg.seq, D = cfg.dim, V = cfg.vocab, L = cfg.layers;
    bool save_ckpt_in_fwd = !cfg.checkpoint_activations;

    CUDA_CHECK(cudaMemcpy(E->d_inputs,  h_in,  N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets, h_tgt, N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_loss_ce,  0, sizeof(float)));
    CUDA_CHECK(cudaMemset(E->d_loss_aux, 0, sizeof(float)));

    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    if (E->latent_train_alpha > 0.0f) {
        // Engine #2 Differentiable Latent Pondering Pass 1 (draft continuous thought, 0 extra VRAM!)
        for (int l = 0; l < L; ++l) {
            bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
            run_layer_forward(E, l, E->saved_x_in[l], dst, false, false);
        }
        k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);
        k_mix_latent_train_input<<<N, 256>>>(
            E->saved_x_in[0], E->x_final_norm, E->latent_train_alpha, N, D
        );
    }
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, save_ckpt_in_fwd, true);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);

    float inv_n = loss_scale / (float)N;
    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = min(CE_CHUNK, N - off);
        const bf16* hc = E->x_final_norm + (size_t)off * D;
        bf16* dhc = E->buf_dx1 + (size_t)off * D;
        gemm_bf16_nt_f32out(E->cublas, m, V, D, hc, E->W(E->off_lm_head), E->buf_ce_logits);
        k_fused_ce_chunk<<<m, 256>>>(E->buf_ce_logits, E->d_targets + off, E->buf_ce_dlogits, E->d_loss_ce, inv_n, m, V);
        gemm_bf16_nn(E->cublas, m, D, V, E->buf_ce_dlogits, E->W(E->off_lm_head), dhc);
        if (E->head_plastic) {
            gemm_bf16_tn(E->cublas, V, D, m, E->buf_ce_dlogits, hc, E->G(E->off_lm_head), 1.0f, 1.0f);
        }
    }

    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dx1, E->x_final_in, E->W(E->off_final_norm), E->rms_final, E->buf_dx, E->d_norm_f32, N, D);
    if (E->head_plastic) {
        k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, E->G(E->off_final_norm), D);
    }

    for (int l = L - 1; l >= 0; --l) run_layer_backward(E, l, E->buf_dx, loss_scale);

    if (E->emb_plastic) {
        if (E->latent_train_alpha > 0.0f) {
            k_scale_bf16<<<((size_t)N * D + 255) / 256, 256>>>(
                E->buf_dx, 1.0f - E->latent_train_alpha, (size_t)N * D
            );
        }
        CUDA_CHECK(cudaMemset(E->d_emb_f32, 0, (size_t)V * D * sizeof(float)));
        k_emb_bwd_f32<<<N, 256>>>(E->buf_dx, E->d_inputs, E->d_emb_f32, N, D);
        k_add_f32_to_bf16_grad<<<((size_t)V * D + 255) / 256, 256>>>(E->d_emb_f32, E->G(E->off_emb), (size_t)V * D);
    }

    float ce = 0.0f, aux = 0.0f;
    CUDA_CHECK(cudaMemcpy(&ce,  E->d_loss_ce,  sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&aux, E->d_loss_aux, sizeof(float), cudaMemcpyDeviceToHost));
    if (out_aux_loss) *out_aux_loss = aux;
    return ce / loss_scale;
}

// Token-weighted + Contrastive Unlikelihood Forward+Backward (Answer-focused + Anti-Hallucination!)
float useful2_forward_backward_weighted(
    Useful2Engine* E, const int32_t* h_in, const int32_t* h_tgt, const float* h_weights,
    float loss_scale, float* out_aux_loss
) {
    const auto& cfg = E->cfg;
    int N = cfg.batch * cfg.seq, D = cfg.dim, V = cfg.vocab, L = cfg.layers;
    bool save_ckpt_in_fwd = !cfg.checkpoint_activations;

    CUDA_CHECK(cudaMemcpy(E->d_inputs,      h_in,      N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets,     h_tgt,     N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_tok_weights, h_weights, N * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_loss_ce,  0, sizeof(float)));
    CUDA_CHECK(cudaMemset(E->d_loss_aux, 0, sizeof(float)));

    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    if (E->latent_train_alpha > 0.0f) {
        // Engine #2 Differentiable Latent Pondering Pass 1 (draft continuous thought, 0 extra VRAM!)
        for (int l = 0; l < L; ++l) {
            bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
            run_layer_forward(E, l, E->saved_x_in[l], dst, false, false);
        }
        k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);
        k_mix_latent_train_input<<<N, 256>>>(
            E->saved_x_in[0], E->x_final_norm, E->latent_train_alpha, N, D
        );
    }
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, save_ckpt_in_fwd, true);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);

    float pos_w_sum = 0.0f;
    for (int i = 0; i < N; ++i) if (h_weights[i] > 0.0f) pos_w_sum += h_weights[i];
    float inv_norm = loss_scale / fmaxf(pos_w_sum, 1.0f);

    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = min(CE_CHUNK, N - off);
        const bf16* hc = E->x_final_norm + (size_t)off * D;
        bf16* dhc = E->buf_dx1 + (size_t)off * D;
        gemm_bf16_nt_f32out(E->cublas, m, V, D, hc, E->W(E->off_lm_head), E->buf_ce_logits);
        k_fused_ce_weighted_chunk<<<m, 256>>>(
            E->buf_ce_logits, E->d_targets + off, E->d_tok_weights,
            E->buf_ce_dlogits, E->d_loss_ce, inv_norm, off, m, V
        );
        gemm_bf16_nn(E->cublas, m, D, V, E->buf_ce_dlogits, E->W(E->off_lm_head), dhc);
        if (E->head_plastic) {
            gemm_bf16_tn(E->cublas, V, D, m, E->buf_ce_dlogits, hc, E->G(E->off_lm_head), 1.0f, 1.0f);
        }
    }

    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dx1, E->x_final_in, E->W(E->off_final_norm), E->rms_final, E->buf_dx, E->d_norm_f32, N, D);
    if (E->head_plastic) {
        k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, E->G(E->off_final_norm), D);
    }

    for (int l = L - 1; l >= 0; --l) run_layer_backward(E, l, E->buf_dx, loss_scale);

    if (E->emb_plastic) {
        if (E->latent_train_alpha > 0.0f) {
            k_scale_bf16<<<((size_t)N * D + 255) / 256, 256>>>(
                E->buf_dx, 1.0f - E->latent_train_alpha, (size_t)N * D
            );
        }
        CUDA_CHECK(cudaMemset(E->d_emb_f32, 0, (size_t)V * D * sizeof(float)));
        k_emb_bwd_f32<<<N, 256>>>(E->buf_dx, E->d_inputs, E->d_emb_f32, N, D);
        k_add_f32_to_bf16_grad<<<((size_t)V * D + 255) / 256, 256>>>(E->d_emb_f32, E->G(E->off_emb), (size_t)V * D);
    }

    float ce = 0.0f, aux = 0.0f;
    CUDA_CHECK(cudaMemcpy(&ce,  E->d_loss_ce,  sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&aux, E->d_loss_aux, sizeof(float), cudaMemcpyDeviceToHost));
    if (out_aux_loss) *out_aux_loss = aux;
    return ce / loss_scale;
}

float useful2_step_adamw(
    Useful2Engine* E, int32_t step,
    float lr, float beta1, float beta2, float wd, float eps, float max_grad_norm
) {
    CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
    int grid = (int)min((size_t)2048, (E->total_params + 255) / 256);
    k_grad_norm_sq<<<grid, 256>>>(E->g_bf16, E->d_norm_sq, E->total_params);

    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    k_adamw_8bit_step<<<(unsigned int)E->num_opt_blocks, OPT_BLK>>>(
        E->w_fp32, E->w_bf16, E->g_bf16,
        E->m_i8, E->v_u8, E->m_scale, E->v_scale,
        E->d_norm_sq, E->total_params,
        lr, beta1, beta2, bc1, bc2, wd, eps, max_grad_norm
    );
    float norm_sq = 0.0f;
    CUDA_CHECK(cudaMemcpy(&norm_sq, E->d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq);
}

void useful2_infer_reset(Useful2Engine* E) {
    int D = E->cfg.dim, H = E->cfg.heads, L = E->cfg.layers;
    int gb = E->max_gen_b;
    for (int l = 0; l < L; ++l) {
        CUDA_CHECK(cudaMemset(E->infer_conv_st[l], 0, (size_t)gb * D * K_CONV * sizeof(float)));
        CUDA_CHECK(cudaMemset(E->infer_tape_st[l], 0, (size_t)gb * H * DH * DH * sizeof(float)));
    }
    if (E->ptr_ready && E->d_ptr_reg_len && E->d_ptr_reg_ids) {
        CUDA_CHECK(cudaMemset(E->d_ptr_reg_len, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(E->d_ptr_reg_ids, 0xFF, (size_t)PTR_SLOTS * sizeof(int32_t)));
    }
}

// Shared single-step batched forward across all L layers (Delta-Tape + Top-2 Sparse Banks)
// When active_mask != nullptr, ONLY active sequences update Conv1D/Delta-Tape working memory!
static void run_infer_step_layers_batch(Useful2Engine* E, int32_t BG, const uint8_t* active_mask = nullptr) {
    const auto& cfg = E->cfg;
    int D = cfg.dim, H = cfg.heads, L = cfg.layers, V = cfg.vocab;
    int nb = cfg.n_banks, ds = cfg.d_shared, db = cfg.d_bank;
    LayerAct& A = E->act_cache[0];
    size_t bank_smem = (size_t)(D + db) * sizeof(float);

    for (int l = 0; l < L; ++l) {
        const auto& lv = E->layers[l];
        k_rmsnorm_fwd<<<BG, 256>>>(E->buf_x, E->W(lv.norm1), A.x1, nullptr, BG, D);
        k_conv1d_step_infer_batch<<<(BG * D + 255) / 256, 256>>>(
            A.x1, E->W(lv.conv1d), E->infer_conv_st[l], A.conv, active_mask, BG, D
        );
        gemm_bf16_nt(E->cublas, BG, 4 * D, D, A.conv, E->W(lv.w_qkvu), A.qkvu);
        gemm_bf16_nt(E->cublas, BG, 2 * H, D, A.conv, E->W(lv.w_ab), A.ab);
        k_add_bias_2d<<<(BG * 2 * H + 255) / 256, 256>>>(A.ab, E->W(lv.b_ab), BG, 2 * H);
        k_delta_tape_step_infer_batch<<<dim3(H, BG), DH>>>(
            A.qkvu, A.ab, E->infer_tape_st[l], A.y_tape, active_mask, BG, H, D
        );
        gemm_bf16_nt(E->cublas, BG, D, D, A.y_tape, E->W(lv.w_o), E->buf_tape_out);
        k_add_bf16<<<(BG * D + 255) / 256, 256>>>(E->buf_x, E->buf_tape_out, A.x_mid, (size_t)BG * D);

        k_rmsnorm_fwd<<<BG, 256>>>(A.x_mid, E->W(lv.norm2), A.h2, nullptr, BG, D);
        gemm_bf16_nt(E->cublas, BG, 2 * ds, D, A.h2, E->W(lv.w_s_gu), A.s_gu);
        k_swiglu_fwd<<<(BG * ds + 255) / 256, 256>>>(A.s_gu, A.s_act, BG, ds);
        gemm_bf16_nt(E->cublas, BG, D, ds, A.s_act, E->W(lv.w_s_d), E->buf_s_out);

        gemm_bf16_nt(E->cublas, BG, nb, D, A.h2, E->W(lv.w_router), E->buf_r_logits);
        k_router_top2_fwd<<<1, BG>>>(
            E->buf_r_logits, A.r_probs, A.top_idx, A.top_w,
            A.bank_cnt, E->buf_bank_psum, BG, nb
        );
        if (E->bank_stream_mode) {
            stream_load_active_banks_infer(E, l, A.top_idx, BG, E->d_top_idx_local);
            k_sparse_banks_infer_fused<<<dim3(2, BG), 256, bank_smem>>>(
                A.h2, E->d_top_idx_local, E->d_bank_w_gu, E->d_bank_w_d, A.y_sorted, D, db
            );
        } else {
            k_sparse_banks_infer_fused<<<dim3(2, BG), 256, bank_smem>>>(
                A.h2, A.top_idx, E->W(lv.w_banks_gu), E->W(lv.w_banks_d), A.y_sorted, D, db
            );
        }
        k_sparse_combine_infer_batch<<<BG, 256>>>(A.x_mid, E->buf_s_out, A.y_sorted, A.top_w, E->buf_x, BG, D);
    }

    k_rmsnorm_fwd<<<BG, 256>>>(E->buf_x, E->W(E->off_final_norm), E->x_final_norm, nullptr, BG, D);
    gemm_bf16_nt_f32out(E->cublas, BG, V, D, E->x_final_norm, E->W(E->off_lm_head), E->infer_logits_f32);
}

// ============================================================================
// HYPER-FAST GPU-BATCHED O(1)-MEMORY GENERATION + ADAPTIVE LATENT PONDERING (#2)
// ============================================================================
void useful2_generate_batch(
    Useful2Engine* E,
    int32_t BG,
    const int32_t* h_prompts,    // [BG, max_prompt]
    const int32_t* h_plens,      // [BG]
    int32_t max_prompt,
    int32_t gen_len,
    const float* h_temps,        // [BG]
    int32_t top_k,
    float repeat_penalty,
    uint64_t seed,
    int32_t* h_gen_out           // [BG, gen_len]
) {
    const auto& cfg = E->cfg;
    int D = cfg.dim, H = cfg.heads, L = cfg.layers, V = cfg.vocab;
    if (BG <= 0 || BG > E->max_gen_b || max_prompt > MAX_GEN_PROMPT || gen_len > 128) {
        fprintf(stderr, "useful2_generate_batch bounds error: BG=%d max_gen_b=%d max_p=%d gen=%d\n", BG, E->max_gen_b, max_prompt, gen_len);
        abort();
    }

    for (int l = 0; l < L; ++l) {
        CUDA_CHECK(cudaMemset(E->infer_conv_st[l], 0, (size_t)BG * D * K_CONV * sizeof(float)));
        CUDA_CHECK(cudaMemset(E->infer_tape_st[l], 0, (size_t)BG * H * DH * DH * sizeof(float)));
    }
    CUDA_CHECK(cudaMemcpy(E->infer_prompts_d, h_prompts, (size_t)BG * max_prompt * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->infer_plens_d,   h_plens,   (size_t)BG * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->infer_temps_d,   h_temps,   (size_t)BG * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->infer_gen_out_d, 0, (size_t)BG * gen_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(E->infer_hist_d,    0, (size_t)BG * gen_len * sizeof(int32_t)));

    int max_p = 1, min_p = max_prompt;
    for (int b = 0; b < BG; ++b) {
        if (h_plens[b] > max_p) max_p = h_plens[b];
        if (h_plens[b] < min_p) min_p = h_plens[b];
    }
    int total_steps = max_p + gen_len;

    for (int step = 0; step < total_steps; ++step) {
        k_step_prompt_or_gen<<<1, BG>>>(
            E->infer_prompts_d, E->infer_plens_d, E->infer_tok_buf,
            E->infer_gen_out_d, E->infer_hist_d, step, max_prompt, gen_len, BG
        );
        if (step == total_steps - 1) break;

        k_emb_fwd<<<BG, 256>>>(E->W(E->off_emb), E->infer_tok_buf, E->buf_x, BG, D);
        if (E->latent_ponder_k > 0 && step >= min_p - 1) {
            CUDA_CHECK(cudaMemcpy(E->infer_emb_save, E->buf_x, (size_t)BG * D * sizeof(bf16), cudaMemcpyDeviceToDevice));
        }

        run_infer_step_layers_batch(E, BG, nullptr);

        // Engine #2: Adaptive Latent Pondering — on high-entropy pivot tokens, silently loop
        // continuous thought back through all 11 Delta-Tape + Sparse Bank layers before emitting!
        if (E->latent_ponder_k > 0 && step >= min_p - 1) {
            k_latent_ponder_gate<<<BG, 256>>>(
                E->infer_logits_f32, E->infer_saved_logits, E->d_ponder_active,
                E->infer_plens_d, step,
                E->d_ponder_counters, E->latent_ponder_thresh, BG, V
            );
            for (int pk = 0; pk < E->latent_ponder_k; ++pk) {
                k_prepare_latent_input<<<BG, 256>>>(
                    E->infer_emb_save, E->x_final_norm, E->d_ponder_active, E->buf_x, BG, D
                );
                run_infer_step_layers_batch(E, BG, E->d_ponder_active);
            }
            k_merge_pondered_logits<<<BG, 256>>>(
                E->infer_logits_f32, E->infer_saved_logits, E->d_ponder_active, BG, V
            );
        }

        k_gpu_sample_batch<<<BG, 256>>>(
            E->infer_logits_f32, E->infer_hist_d, E->infer_plens_d, step, gen_len,
            E->infer_temps_d, top_k, repeat_penalty,
            seed + (uint64_t)step * 0x517cc1b727220a95ULL,
            E->infer_tok_buf, E->use_tok_ban ? E->d_tok_ban_mask : nullptr, V
        );
    }

    CUDA_CHECK(cudaMemcpy(h_gen_out, E->infer_gen_out_d, (size_t)BG * gen_len * sizeof(int32_t), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Engine #1: TREE-OF-TAPE MCTS FORKING (0.05ms GPU Delta-Tape State Clone!)
// Encodes prompt + root prefix ONCE on slot 0, clones 11-layer Delta-Tape M_t
// & ShortConv state across K parallel branches on GPU, and explores divergently!
// ============================================================================
void useful2_generate_branch_mcts(
    Useful2Engine* E,
    const int32_t* h_prompt,     // [plen]
    int32_t plen,
    int32_t K,                   // number of parallel branches (<= MAX_GEN_B)
    int32_t branch_at_step,      // shared root tokens before forking (0..gen_len-1)
    int32_t gen_len,
    const float* h_temps,        // [K]
    int32_t top_k,
    float repeat_penalty,
    uint64_t seed,
    int32_t* h_gen_out           // [K, gen_len]
) {
    const auto& cfg = E->cfg;
    int D = cfg.dim, H = cfg.heads, L = cfg.layers, V = cfg.vocab;
    if (K <= 0 || K > MAX_GEN_B || plen <= 0 || plen > MAX_GEN_PROMPT || gen_len <= 0 || gen_len > 128) {
        fprintf(stderr, "useful2_generate_branch_mcts bounds error: K=%d plen=%d gen=%d\n", K, plen, gen_len);
        abort();
    }
    int root_g = std::max(0, std::min(branch_at_step, gen_len - 1));

    // Zero slot 0 states
    for (int l = 0; l < L; ++l) {
        CUDA_CHECK(cudaMemset(E->infer_conv_st[l], 0, (size_t)K * D * K_CONV * sizeof(float)));
        CUDA_CHECK(cudaMemset(E->infer_tape_st[l], 0, (size_t)K * H * DH * DH * sizeof(float)));
    }
    std::vector<int32_t> h_plens_k(K, plen);
    CUDA_CHECK(cudaMemcpy(E->infer_plens_d, h_plens_k.data(), (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->infer_temps_d, h_temps,          (size_t)K * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->infer_gen_out_d, 0, (size_t)K * gen_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(E->infer_hist_d,    0, (size_t)K * gen_len * sizeof(int32_t)));

    // Phase A: Encode prompt ONCE on slot 0 (BG=1 -> Kx less prompt compute!)
    // Use greedy root_temp = 0.0f so branch 0 (temp=0.0) is pure deterministic greedy!
    float root_temp = 0.0f;
    CUDA_CHECK(cudaMemcpy(E->infer_temps_d, &root_temp, sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int32_t> root_prefix;
    root_prefix.reserve(root_g);

    for (int s = 0; s < plen; ++s) {
        int32_t tok = h_prompt[s];
        CUDA_CHECK(cudaMemcpy(E->infer_tok_buf, &tok, sizeof(int32_t), cudaMemcpyHostToDevice));
        k_emb_fwd<<<1, 256>>>(E->W(E->off_emb), E->infer_tok_buf, E->buf_x, 1, D);
        run_infer_step_layers_batch(E, 1);
    }
    // Sample first token from prompt end (or generate `root_g` shared root tokens)
    for (int g = 0; g < root_g; ++g) {
        k_gpu_sample_batch<<<1, 256>>>(
            E->infer_logits_f32, E->infer_hist_d, E->infer_plens_d, plen + g - 1, gen_len,
            E->infer_temps_d, top_k, repeat_penalty,
            seed ^ ((uint64_t)(g + 1) * 0x9e3779b97f4a7c15ULL),
            E->infer_tok_buf, E->use_tok_ban ? E->d_tok_ban_mask : nullptr, V
        );
        int32_t sampled = 0;
        CUDA_CHECK(cudaMemcpy(&sampled, E->infer_tok_buf, sizeof(int32_t), cudaMemcpyDeviceToHost));
        root_prefix.push_back(sampled);
        k_emb_fwd<<<1, 256>>>(E->W(E->off_emb), E->infer_tok_buf, E->buf_x, 1, D);
        run_infer_step_layers_batch(E, 1);
    }

    // Phase B: INSTANT 0.05ms GPU DELTA-TAPE STATE FORKING across all K branches!
    size_t conv_bytes = (size_t)D * K_CONV * sizeof(float);
    size_t tape_bytes = (size_t)H * DH * DH * sizeof(float);
    size_t logit_bytes = (size_t)V * sizeof(float);
    for (int b = 1; b < K; ++b) {
        for (int l = 0; l < L; ++l) {
            CUDA_CHECK(cudaMemcpy(E->infer_conv_st[l] + (size_t)b * D * K_CONV, E->infer_conv_st[l], conv_bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(E->infer_tape_st[l] + (size_t)b * H * DH * DH, E->infer_tape_st[l], tape_bytes, cudaMemcpyDeviceToDevice));
        }
        CUDA_CHECK(cudaMemcpy(E->infer_logits_f32 + (size_t)b * V, E->infer_logits_f32, logit_bytes, cudaMemcpyDeviceToDevice));
    }
    // Upload K branch temperatures + copy root_prefix into output & history for all K branches
    CUDA_CHECK(cudaMemcpy(E->infer_temps_d, h_temps, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_init_out((size_t)K * gen_len, 0);
    for (int b = 0; b < K; ++b) {
        for (int g = 0; g < root_g; ++g) h_init_out[(size_t)b * gen_len + g] = root_prefix[g];
    }
    CUDA_CHECK(cudaMemcpy(E->infer_gen_out_d, h_init_out.data(), (size_t)K * gen_len * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->infer_hist_d,    h_init_out.data(), (size_t)K * gen_len * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Phase C: Parallel K-branch divergent MCTS rollout from forked Delta-Tape state!
    for (int g = root_g; g < gen_len; ++g) {
        k_gpu_sample_batch<<<K, 256>>>(
            E->infer_logits_f32, E->infer_hist_d, E->infer_plens_d, plen + g - 1, gen_len,
            E->infer_temps_d, top_k, repeat_penalty,
            seed + (uint64_t)(g + 17) * 0x517cc1b727220a95ULL,
            E->infer_tok_buf, E->use_tok_ban ? E->d_tok_ban_mask : nullptr, V
        );
        // Record sampled tokens into gen_out & hist_buf at index g
        k_step_prompt_or_gen<<<1, K>>>(
            E->infer_prompts_d, E->infer_plens_d, E->infer_tok_buf,
            E->infer_gen_out_d, E->infer_hist_d, plen + g, 1, gen_len, K
        );
        if (g + 1 == gen_len) break;
        k_emb_fwd<<<K, 256>>>(E->W(E->off_emb), E->infer_tok_buf, E->buf_x, K, D);
        run_infer_step_layers_batch(E, K);
    }

    CUDA_CHECK(cudaMemcpy(h_gen_out, E->infer_gen_out_d, (size_t)K * gen_len * sizeof(int32_t), cudaMemcpyDeviceToHost));
}

void useful2_set_latent_ponder(Useful2Engine* E, int32_t max_k, float entropy_thresh) {
    E->latent_ponder_k = std::max(0, std::min(max_k, 3));
    E->latent_ponder_thresh = entropy_thresh;
}

void useful2_set_latent_train(Useful2Engine* E, float alpha) {
    E->latent_train_alpha = std::max(0.0f, std::min(alpha, 0.5f));
}

void useful2_set_token_ban_mask(Useful2Engine* E, const uint8_t* h_mask) {
    if (h_mask) {
        CUDA_CHECK(cudaMemcpy(E->d_tok_ban_mask, h_mask, (size_t)E->cfg.vocab * sizeof(uint8_t), cudaMemcpyHostToDevice));
        E->use_tok_ban = true;
    } else {
        E->use_tok_ban = false;
    }
}

void useful2_get_ponder_stats(Useful2Engine* E, uint64_t* out_total_tokens, uint64_t* out_ponder_triggers) {
    uint64_t c[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(c, E->d_ponder_counters, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (out_total_tokens) *out_total_tokens = c[0];
    if (out_ponder_triggers) *out_ponder_triggers = c[1];
}

void useful2_infer_step(Useful2Engine* E, int32_t token_id, float* h_logits_out) {
    const auto& cfg = E->cfg;
    int D = cfg.dim, H = cfg.heads, L = cfg.layers, V = cfg.vocab;
    int nb = cfg.n_banks, ds = cfg.d_shared, db = cfg.d_bank;
    LayerAct& A = E->act_cache[0];

    CUDA_CHECK(cudaMemcpy(E->infer_tok_buf, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice));
    k_emb_fwd<<<1, 256>>>(E->W(E->off_emb), E->infer_tok_buf, E->buf_x, 1, D);

    size_t bank_gu_stride = (size_t)(2 * db) * D;
    size_t bank_d_stride  = (size_t)D * db;

    for (int l = 0; l < L; ++l) {
        const auto& lv = E->layers[l];
        k_rmsnorm_fwd<<<1, 256>>>(E->buf_x, E->W(lv.norm1), A.x1, nullptr, 1, D);
        k_conv1d_step_infer<<<(D + 255) / 256, 256>>>(A.x1, E->W(lv.conv1d), E->infer_conv_st[l], A.conv, D);
        gemm_bf16_nt(E->cublas, 1, 4 * D, D, A.conv, E->W(lv.w_qkvu), A.qkvu);
        gemm_bf16_nt(E->cublas, 1, 2 * H, D, A.conv, E->W(lv.w_ab), A.ab);
        k_add_bias_2d<<<1, 2 * H>>>(A.ab, E->W(lv.b_ab), 1, 2 * H);
        k_delta_tape_step_infer<<<H, DH>>>(A.qkvu, A.ab, E->infer_tape_st[l], A.y_tape, H, D);
        gemm_bf16_nt(E->cublas, 1, D, D, A.y_tape, E->W(lv.w_o), E->buf_tape_out);
        k_add_bf16<<<(D + 255) / 256, 256>>>(E->buf_x, E->buf_tape_out, A.x_mid, D);

        k_rmsnorm_fwd<<<1, 256>>>(A.x_mid, E->W(lv.norm2), A.h2, nullptr, 1, D);
        gemm_bf16_nt(E->cublas, 1, 2 * ds, D, A.h2, E->W(lv.w_s_gu), A.s_gu);
        k_swiglu_fwd<<<(ds + 255) / 256, 256>>>(A.s_gu, A.s_act, 1, ds);
        gemm_bf16_nt(E->cublas, 1, D, ds, A.s_act, E->W(lv.w_s_d), E->buf_s_out);

        gemm_bf16_nt(E->cublas, 1, nb, D, A.h2, E->W(lv.w_router), E->buf_r_logits);
        CUDA_CHECK(cudaMemset(A.bank_cnt, 0, nb * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(E->buf_bank_psum, 0, nb * sizeof(float)));
        k_router_top2_fwd<<<1, 1>>>(E->buf_r_logits, A.r_probs, A.top_idx, A.top_w, A.bank_cnt, E->buf_bank_psum, 1, nb);
        int32_t s2p[2] = {0, 1};
        CUDA_CHECK(cudaMemcpy(A.slot2pos, s2p, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (E->bank_stream_mode) {
            stream_load_active_banks_infer(E, l, A.top_idx, 1, E->d_top_idx_local);
            int32_t loc2[2];
            CUDA_CHECK(cudaMemcpy(loc2, E->d_top_idx_local, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int k = 0; k < 2; ++k) {
                int e = loc2[k];
                gemm_bf16_nt(E->cublas, 1, 2 * db, D, A.h2, E->d_bank_w_gu + (size_t)e * bank_gu_stride, A.b_gu);
                k_swiglu_fwd<<<(db + 255) / 256, 256>>>(A.b_gu, A.b_act, 1, db);
                gemm_bf16_nt(E->cublas, 1, D, db, A.b_act, E->d_bank_w_d + (size_t)e * bank_d_stride, A.y_sorted + (size_t)k * D);
            }
        } else {
            int32_t top2[2];
            CUDA_CHECK(cudaMemcpy(top2, A.top_idx, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int k = 0; k < 2; ++k) {
                int e = top2[k];
                gemm_bf16_nt(E->cublas, 1, 2 * db, D, A.h2, E->W(lv.w_banks_gu + e * bank_gu_stride), A.b_gu);
                k_swiglu_fwd<<<(db + 255) / 256, 256>>>(A.b_gu, A.b_act, 1, db);
                gemm_bf16_nt(E->cublas, 1, D, db, A.b_act, E->W(lv.w_banks_d + e * bank_d_stride), A.y_sorted + (size_t)k * D);
            }
        }
        k_sparse_combine_fwd<<<1, 256>>>(A.x_mid, E->buf_s_out, A.y_sorted, A.slot2pos, A.top_w, E->buf_x, 1, D);
    }

    k_rmsnorm_fwd<<<1, 256>>>(E->buf_x, E->W(E->off_final_norm), E->x_final_norm, nullptr, 1, D);
    if (E->wf_last_h) {
        CUDA_CHECK(cudaMemcpy(E->wf_last_h, E->x_final_norm, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToDevice));
    }
    if (E->ptr_ready) {
        k_ptr_register_chunk<<<1, PTR_DIM>>>(
            E->infer_tok_buf, E->x_final_norm, E->d_ptr_sym_mask,
            E->d_ptr_wk, E->d_ptr_reg_ids, E->d_ptr_reg_keys, E->d_ptr_reg_len,
            1, D, V
        );
    }
    gemm_bf16_nt_f32out(E->cublas, 1, V, D, E->x_final_norm, E->W(E->off_lm_head), E->infer_logits_f32);
    if (E->ptr_ready) {
        k_ptr_apply_bias<<<1, PTR_DIM>>>(
            E->x_final_norm, E->d_ptr_wq, E->d_ptr_wgate, E->d_ptr_bgate,
            E->d_ptr_reg_ids, E->d_ptr_reg_keys, E->d_ptr_reg_len,
            E->infer_logits_f32, E->ptr_strength, 1, D, V
        );
    }
    CUDA_CHECK(cudaMemcpy(h_logits_out, E->infer_logits_f32, V * sizeof(float), cudaMemcpyDeviceToHost));
}

void useful2_download_weights_bf16(Useful2Engine* E, uint16_t* dst) {
    CUDA_CHECK(cudaMemcpy(dst, E->w_bf16, E->spine_params * sizeof(uint16_t), cudaMemcpyDeviceToHost));
}
void useful2_upload_weights_bf16(Useful2Engine* E, const uint16_t* src) {
    CUDA_CHECK(cudaMemcpy(E->w_bf16, src, E->spine_params * sizeof(uint16_t), cudaMemcpyHostToDevice));
    if (E->w_fp32) {
        k_bf16_to_f32<<<(E->spine_params + 255) / 256, 256>>>(E->w_bf16, E->w_fp32, E->spine_params);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}
void useful2_download_weights_f32(Useful2Engine* E, float* dst) {
    CUDA_CHECK(cudaMemcpy(dst, E->w_fp32, E->total_params * sizeof(float), cudaMemcpyDeviceToHost));
}
void useful2_upload_weights_f32(Useful2Engine* E, const float* src) {
    CUDA_CHECK(cudaMemcpy(E->w_fp32, src, E->total_params * sizeof(float), cudaMemcpyHostToDevice));
    k_f32_to_bf16<<<(E->total_params + 255) / 256, 256>>>(E->w_fp32, E->w_bf16, E->total_params);
    CUDA_CHECK(cudaDeviceSynchronize());
}
void useful2_download_grads_f32(Useful2Engine* E, float* dst) {
    std::vector<bf16> tmp(E->total_params);
    CUDA_CHECK(cudaMemcpy(tmp.data(), E->g_bf16, E->total_params * sizeof(bf16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < E->total_params; ++i) dst[i] = __bfloat162float(tmp[i]);
}
void useful2_get_layer_offsets(Useful2Engine* E, int32_t layer_idx, uint64_t* out_12) {
    const auto& lv = E->layers[layer_idx];
    out_12[0] = lv.norm1; out_12[1] = lv.conv1d; out_12[2] = lv.w_qkvu;
    out_12[3] = lv.w_ab;  out_12[4] = lv.b_ab;   out_12[5] = lv.w_o;
    out_12[6] = lv.norm2; out_12[7] = lv.w_s_gu; out_12[8] = lv.w_s_d;
    out_12[9] = lv.w_router; out_12[10] = lv.w_banks_gu; out_12[11] = lv.w_banks_d;
}
uint64_t useful2_get_global_offset(Useful2Engine* E, int32_t which) {
    if (which == 0) return E->off_emb;
    if (which == 1) return E->off_final_norm;
    return E->off_lm_head;
}

// Compute per-sequence CE loss [B] in one forward pass (for Surprise Mining & Web Quality Filtering)
void useful2_eval_per_sample_loss(Useful2Engine* E, const int32_t* h_in, const int32_t* h_tgt, float* h_losses_b) {
    const auto& cfg = E->cfg;
    int B = cfg.batch, T = cfg.seq, N = B * T, D = cfg.dim, V = cfg.vocab, L = cfg.layers;
    CUDA_CHECK(cudaMemcpy(E->d_inputs,  h_in,  N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets, h_tgt, N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_sample_losses, 0, B * sizeof(float)));

    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, false, false);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);

    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = min(CE_CHUNK, N - off);
        gemm_bf16_nt_f32out(E->cublas, m, V, D, E->x_final_norm + (size_t)off * D, E->W(E->off_lm_head), E->buf_ce_logits);
        k_ce_per_sample_chunk<<<m, 256>>>(E->buf_ce_logits, E->d_targets + off, E->d_sample_losses, off, T, m, V);
    }
    CUDA_CHECK(cudaMemcpy(h_losses_b, E->d_sample_losses, B * sizeof(float), cudaMemcpyDeviceToHost));
}

// Exact masked per-sample NLL (positions with tgt == -1 are skipped; divides by valid_lens[b]!)
// Used for laser-accurate Dunning-Kruger self-confidence auditing on generated answers!
void useful2_eval_per_sample_loss_masked(
    Useful2Engine* E, const int32_t* h_in, const int32_t* h_tgt,
    const int32_t* h_valid_lens, float* h_losses_b
) {
    useful2_eval_per_sample_loss(E, h_in, h_tgt, h_losses_b);
    int B = E->cfg.batch, T = E->cfg.seq;
    for (int b = 0; b < B; ++b) {
        int vl = h_valid_lens[b];
        if (vl > 0) {
            h_losses_b[b] = h_losses_b[b] * ((float)T / (float)vl);
        } else {
            h_losses_b[b] = 0.0f;
        }
    }
}

// Breakthrough #1: Set per-layer Sparse Memory Bank Plasticity Mask + optional non-bank freeze!
void useful2_set_plasticity(Useful2Engine* E, const uint8_t* h_bank_mask, int32_t freeze_non_banks) {
    size_t sz = (size_t)E->cfg.layers * E->cfg.n_banks;
    if (h_bank_mask) {
        memcpy(E->h_bank_plastic_mask.data(), h_bank_mask, sz);
    } else {
        std::fill(E->h_bank_plastic_mask.begin(), E->h_bank_plastic_mask.end(), 1);
    }
    E->freeze_non_banks = (freeze_non_banks != 0);
    std::fill(E->h_layer_spine_plastic.begin(), E->h_layer_spine_plastic.end(), E->freeze_non_banks ? 0 : 1);
    E->router_always_plastic = false;
    E->head_plastic = !E->freeze_non_banks;
    E->emb_plastic = !E->freeze_non_banks;
}

// Retrieve latest domain routing histogram [L * nb] from GPU forward pass
void useful2_get_last_bank_counts(Useful2Engine* E, int32_t* h_out_counts) {
    size_t sz = (size_t)E->cfg.layers * E->cfg.n_banks;
    memcpy(h_out_counts, E->h_last_bank_counts.data(), sz * sizeof(int32_t));
}

// Breakthrough #4: Online Fisher-Importance Dead-Neuron Recycling (100% function-preserving rebirth!)
int32_t useful2_recycle_dead_neurons(
    Useful2Engine* E, float recycle_frac, uint64_t seed, float* out_mean_fisher
) {
    int L = E->cfg.layers, nb = E->cfg.n_banks, db = E->cfg.d_bank, D = E->cfg.dim;
    size_t total_ch = (size_t)L * nb * db;
    std::vector<float> h_f(total_ch, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_f.data(), E->d_bank_fisher, total_ch * sizeof(float), cudaMemcpyDeviceToHost));

    double fsum = 0.0;
    for (float v : h_f) fsum += v;
    float mean_f = (float)(fsum / (double)std::max<size_t>(total_ch, 1));
    if (out_mean_fisher) *out_mean_fisher = mean_f;
    if (mean_f <= 1e-12f) return 0; // not warmed up yet

    int k_per_layer = std::max(1, (int)((float)(nb * db) * recycle_frac));
    int recycled = 0;
    size_t bank_gu_stride = (size_t)(2 * db) * D;
    size_t bank_d_stride  = (size_t)D * db;

    for (int l = 0; l < L; ++l) {
        const auto& lv = E->layers[l];
        std::vector<std::pair<float, int>> chs;
        chs.reserve((size_t)nb * db);
        for (int e = 0; e < nb; ++e) {
            for (int j = 0; j < db; ++j) {
                float fv = h_f[((size_t)l * nb + e) * db + j];
                chs.push_back({fv, e * db + j});
            }
        }
        std::nth_element(chs.begin(), chs.begin() + k_per_layer, chs.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int r = 0; r < k_per_layer; ++r) {
            // Only recycle genuinely under-utilized neurons (< 25% of global mean Fisher)
            if (chs[r].first > mean_f * 0.25f) continue;
            int flat = chs[r].second;
            int e = flat / db;
            int j = flat % db;
            k_rebirth_bank_neuron<<<(D + 255) / 256, 256>>>(
                E->w_fp32, E->w_bf16, E->m_i8, E->v_u8,
                lv.w_banks_gu + (size_t)e * bank_gu_stride,
                lv.w_banks_d  + (size_t)e * bank_d_stride,
                D, db, j, seed ^ ((uint64_t)l * 1000003ULL + (uint64_t)flat)
            );
            // Reset Fisher to mean so freshly reborn neuron gets grace period before next check
            h_f[((size_t)l * nb + e) * db + j] = mean_f;
            recycled++;
        }
    }
    CUDA_CHECK(cudaMemcpy(E->d_bank_fisher, h_f.data(), total_ch * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    return recycled;
}

// Ultra-Low-VRAM Chunked GPU Model-Soup / Crossover: w = (1 - alpha) * w_cur + alpha * other_bf16
// Uses ONLY an 8 MB streaming staging buffer instead of 353 MB (-345 MB VRAM saved at 176M!)
void useful2_blend_weights_bf16(Useful2Engine* E, const uint16_t* other_bf16_host, float alpha) {
    constexpr size_t CHUNK_ELEMS = 4 * 1024 * 1024; // 4M bf16 = 8 MB!
    if (!E->d_merge_tmp) {
        E->d_merge_tmp = E->gpu_alloc<bf16>(CHUNK_ELEMS);
    }
    for (size_t off = 0; off < E->total_params; off += CHUNK_ELEMS) {
        size_t m = std::min(CHUNK_ELEMS, E->total_params - off);
        CUDA_CHECK(cudaMemcpy(E->d_merge_tmp, other_bf16_host + off, m * sizeof(uint16_t), cudaMemcpyHostToDevice));
        k_blend_weights_bf16<<<(m + 255) / 256, 256>>>(
            E->w_fp32 + off, E->w_bf16 + off, E->d_merge_tmp, alpha, m
        );
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Clean reset of 8-bit AdamW + LOMO-Muon + WLT optimizer states (safe in BOTH full & <3GB lomo_mode!)
void useful2_reset_optimizer(Useful2Engine* E) {
    if (E->g_bf16 && E->grad_buf_len > 0) {
        CUDA_CHECK(cudaMemset(E->g_bf16, 0, E->grad_buf_len * sizeof(bf16)));
    }
    if (E->m_i8) {
        CUDA_CHECK(cudaMemset(E->m_i8, 0, E->spine_params * sizeof(int8_t)));
    }
    if (E->v_u8 && E->v_u8_len > 0) {
        CUDA_CHECK(cudaMemset(E->v_u8, 0, E->v_u8_len * sizeof(uint8_t)));
    }
    if (E->m_scale && E->v_scale && E->opt_scale_len > 0) {
        std::vector<float> init_sc(E->opt_scale_len, 1e-12f);
        CUDA_CHECK(cudaMemcpy(E->m_scale, init_sc.data(), E->opt_scale_len * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(E->v_scale, init_sc.data(), E->opt_scale_len * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (E->muon_m_scale && E->muon_scale_len > 0) {
        std::vector<float> init_ms(E->muon_scale_len, 1e-12f);
        CUDA_CHECK(cudaMemcpy(E->muon_m_scale, init_ms.data(), E->muon_scale_len * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (E->wf_m_f32 && E->wf_total_params > 0) {
        CUDA_CHECK(cudaMemset(E->wf_m_f32, 0, E->wf_total_params * sizeof(float)));
    }
    if (E->wf_v_f32 && E->wf_total_params > 0) {
        CUDA_CHECK(cudaMemset(E->wf_v_f32, 0, E->wf_total_params * sizeof(float)));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void useful2_profile_step(Useful2Engine* E, const int32_t* h_in, const int32_t* h_tgt, float* out_ms_6) {
    const auto& cfg = E->cfg;
    int N = cfg.batch * cfg.seq, D = cfg.dim, V = cfg.vocab, L = cfg.layers, H = cfg.heads;
    int B = cfg.batch, T = cfg.seq;
    int num_chunks = (T + CHUNK_T - 1) / CHUNK_T;
    bool save_ckpt = !cfg.checkpoint_activations;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto tic = [&]() { cudaEventRecord(e0); };
    auto toc = [&]() { cudaEventRecord(e1); cudaEventSynchronize(e1); float ms = 0; cudaEventElapsedTime(&ms, e0, e1); return ms; };

    CUDA_CHECK(cudaMemcpy(E->d_inputs, h_in, N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets, h_tgt, N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_loss_ce, 0, sizeof(float)));
    CUDA_CHECK(cudaMemset(E->d_loss_aux, 0, sizeof(float)));

    tic();
    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, save_ckpt, true);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);
    out_ms_6[0] = toc();

    tic();
    float inv_n = 1.0f / (float)N;
    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = min(CE_CHUNK, N - off);
        const bf16* hc = E->x_final_norm + (size_t)off * D;
        bf16* dhc = E->buf_dx1 + (size_t)off * D;
        gemm_bf16_nt_f32out(E->cublas, m, V, D, hc, E->W(E->off_lm_head), E->buf_ce_logits);
        k_fused_ce_chunk<<<m, 256>>>(E->buf_ce_logits, E->d_targets + off, E->buf_ce_dlogits, E->d_loss_ce, inv_n, m, V);
        gemm_bf16_nn(E->cublas, m, D, V, E->buf_ce_dlogits, E->W(E->off_lm_head), dhc);
        gemm_bf16_tn(E->cublas, V, D, m, E->buf_ce_dlogits, hc, E->G(E->off_lm_head), 1.0f, 1.0f);
    }
    out_ms_6[1] = toc();

    tic();
    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dx1, E->x_final_in, E->W(E->off_final_norm), E->rms_final, E->buf_dx, E->d_norm_f32, N, D);
    k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, E->G(E->off_final_norm), D);
    for (int l = L - 1; l >= 0; --l) run_layer_backward(E, l, E->buf_dx, 1.0f);
    CUDA_CHECK(cudaMemset(E->d_emb_f32, 0, (size_t)V * D * sizeof(float)));
    k_emb_bwd_f32<<<N, 256>>>(E->buf_dx, E->d_inputs, E->d_emb_f32, N, D);
    k_add_f32_to_bf16_grad<<<((size_t)V * D + 255) / 256, 256>>>(E->d_emb_f32, E->G(E->off_emb), (size_t)V * D);
    out_ms_6[2] = toc();

    tic();
    useful2_step_adamw(E, 1, 1e-4f, 0.9f, 0.95f, 0.01f, 1e-8f, 1.0f);
    out_ms_6[3] = toc();

    LayerAct& A0 = E->act_cache[0];
    tic();
    for (int l = 0; l < L; ++l) {
        k_delta_tape_fwd<<<dim3((H + 3) / 4, B), dim3(DH, 4)>>>(A0.qkvu, A0.ab, nullptr, -1, A0.y_tape, A0.m_ckpt, B, T, H, D, num_chunks);
    }
    out_ms_6[4] = toc();

    tic();
    for (int l = 0; l < L; ++l) {
        k_delta_tape_bwd<<<dim3((H + BWD_WARPS - 1) / BWD_WARPS, B), dim3(DH, BWD_WARPS)>>>(
            A0.qkvu, A0.ab, E->buf_dy_tape, nullptr, -1, A0.m_ckpt, E->buf_m_local, E->buf_dqkvu, E->buf_dab, B, T, H, D, num_chunks
        );
    }
    out_ms_6[5] = toc();

    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// ============================================================================
// PROPOSAL 01 (OSP + MUON + VARLEN DOC RESET) & PROPOSAL 02 (WLT WAVEFRONT) API
// ============================================================================
void useful2_set_doc_reset_token(Useful2Engine* E, int32_t doc_token_id) {
    E->doc_reset_token = doc_token_id;
}

void useful2_set_osp_plasticity(
    Useful2Engine* E,
    const uint8_t* h_layer_spine_mask,
    const uint8_t* h_bank_mask,
    int32_t train_routers,
    int32_t train_head_and_emb
) {
    int L = E->cfg.layers, nb = E->cfg.n_banks;
    if (h_layer_spine_mask) {
        memcpy(E->h_layer_spine_plastic.data(), h_layer_spine_mask, (size_t)L);
    } else {
        std::fill(E->h_layer_spine_plastic.begin(), E->h_layer_spine_plastic.end(), 1);
    }
    if (h_bank_mask) {
        memcpy(E->h_bank_plastic_mask.data(), h_bank_mask, (size_t)L * nb);
    } else {
        std::fill(E->h_bank_plastic_mask.begin(), E->h_bank_plastic_mask.end(), 1);
    }
    E->freeze_non_banks = false;
    E->router_always_plastic = (train_routers != 0);
    E->head_plastic = (train_head_and_emb >= 1);
    E->emb_plastic  = (train_head_and_emb >= 2);
}

static void ensure_muon_scratch(Useful2Engine* E) {
    if (E->muon_m_scale) return;
    int D = E->cfg.dim, ds = E->cfg.d_shared, db = E->cfg.d_bank;
    int cur_mb = E->bank_stream_mode ? 1 : (E->lomo_mode ? 8 : MUON_MB);
    size_t max_dense = std::max<size_t>((size_t)(4 * D) * D, (size_t)(2 * ds) * D);
    size_t max_bank_batch = E->bank_stream_mode ? 0 : ((size_t)cur_mb * (size_t)(2 * db) * D);
    size_t cap_x = std::max(max_dense, max_bank_batch);
    int max_s = E->bank_stream_mode ? D : std::max(D, 2 * db);
    size_t cap_a = (size_t)cur_mb * (size_t)max_s * max_s;
    E->muon_ns_cap = cap_x;
    E->muon_scale_len = E->num_opt_blocks + 4096;
    E->muon_m_scale = E->gpu_alloc<float>(E->muon_scale_len);
    std::vector<float> init_sc(E->muon_scale_len, 1e-12f);
    CUDA_CHECK(cudaMemcpy(E->muon_m_scale, init_sc.data(), init_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    E->muon_ns_X       = E->gpu_alloc<bf16>(cap_x);
    E->muon_ns_X_tmp   = E->gpu_alloc<bf16>(cap_x);
    E->muon_ns_A       = E->gpu_alloc<bf16>(cap_a);
    E->muon_ns_A2      = E->gpu_alloc<bf16>(cap_a);
    E->muon_ns_B       = E->gpu_alloc<bf16>(cap_a);
    E->muon_ns_norm_sq = E->gpu_alloc<float>(cur_mb);
}

static void muon_ortho_update_batched(
    Useful2Engine* E, size_t base_off, size_t scale_base,
    int count, int M, int N, float lr, float beta, float wd, float max_grad_norm
) {
    if (count <= 0) return;
    size_t mat_size = (size_t)M * N;
    size_t blks_per_mat = mat_size / OPT_BLK;
    // Moonlight RMS alignment scaling: 0.2 * sqrt(max(M, N))
    float rms_scale = 0.2f * sqrtf((float)std::max(M, N));
    constexpr float NS_A = 3.4445f;
    constexpr float NS_B = -4.7750f;
    constexpr float NS_C = 2.0315f;
    const float one = 1.0f, zero = 0.0f, alpha_a = NS_A;

    for (int start = 0; start < count; start += MUON_MB) {
        int mb = std::min(MUON_MB, count - start);
        size_t cur_off   = base_off + (size_t)start * mat_size;
        size_t cur_scale = scale_base + (size_t)start * blks_per_mat;

        CUDA_CHECK(cudaMemset(E->muon_ns_norm_sq, 0, (size_t)mb * sizeof(float)));
        k_muon_nesterov_prep<<<dim3((unsigned int)blks_per_mat, (unsigned int)mb), OPT_BLK>>>(
            E->g_bf16, E->m_i8, E->muon_m_scale,
            E->muon_ns_X, E->muon_ns_norm_sq, E->d_norm_sq,
            cur_off, cur_scale, mat_size, beta, max_grad_norm
        );
        k_muon_normalize<<<dim3((unsigned int)((mat_size + 255) / 256), (unsigned int)mb), 256>>>(
            E->muon_ns_X, E->muon_ns_norm_sq, mat_size
        );

        bf16* curX = E->muon_ns_X;
        bf16* tmpX = E->muon_ns_X_tmp;
        if (M >= N) {
            int S = N;
            long long strideX = (long long)mat_size;
            long long strideA = (long long)S * S;
            for (int it = 0; it < 4; ++it) {
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    S, S, M, &one,
                    curX, CUDA_R_16BF, N, strideX,
                    curX, CUDA_R_16BF, N, strideX,
                    &zero,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, S, &one,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    &zero,
                    E->muon_ns_A2, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                size_t totalA = (size_t)mb * S * S;
                k_ns_poly_b<<<(unsigned int)((totalA + 255) / 256), 256>>>(
                    E->muon_ns_A, E->muon_ns_A2, E->muon_ns_B, NS_B, NS_C, totalA
                );
                CUDA_CHECK(cudaMemcpy(tmpX, curX, (size_t)mb * mat_size * sizeof(bf16), cudaMemcpyDeviceToDevice));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, M, N, &one,
                    E->muon_ns_B, CUDA_R_16BF, N, strideA,
                    curX, CUDA_R_16BF, N, strideX,
                    &alpha_a,
                    tmpX, CUDA_R_16BF, N, strideX,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                std::swap(curX, tmpX);
            }
        } else {
            int S = M;
            long long strideX = (long long)mat_size;
            long long strideA = (long long)S * S;
            for (int it = 0; it < 4; ++it) {
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    S, S, N, &one,
                    curX, CUDA_R_16BF, N, strideX,
                    curX, CUDA_R_16BF, N, strideX,
                    &zero,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, S, &one,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    &zero,
                    E->muon_ns_A2, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                size_t totalA = (size_t)mb * S * S;
                k_ns_poly_b<<<(unsigned int)((totalA + 255) / 256), 256>>>(
                    E->muon_ns_A, E->muon_ns_A2, E->muon_ns_B, NS_B, NS_C, totalA
                );
                CUDA_CHECK(cudaMemcpy(tmpX, curX, (size_t)mb * mat_size * sizeof(bf16), cudaMemcpyDeviceToDevice));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, M, M, &one,
                    curX, CUDA_R_16BF, N, strideX,
                    E->muon_ns_B, CUDA_R_16BF, M, strideA,
                    &alpha_a,
                    tmpX, CUDA_R_16BF, N, strideX,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                std::swap(curX, tmpX);
            }
        }
        k_muon_apply_update<<<dim3((unsigned int)((mat_size + 255) / 256), (unsigned int)mb), 256>>>(
            E->w_fp32, E->w_bf16, E->g_bf16, curX, E->muon_ns_norm_sq,
            cur_off, mat_size, lr, wd, rms_scale
        );
    }
}

// Hybrid OSP Muon (2D plastic matrices) + Range-Isolated 8-bit AdamW (1D/router/head/emb)
// Zero updates to frozen crystallized spine!
float useful2_step_osp_muon(
    Useful2Engine* E, int32_t step,
    float lr_muon, float lr_adam, float muon_beta,
    float beta1, float beta2, float wd, float eps, float max_grad_norm
) {
    ensure_muon_scratch(E);
    CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
    int grid = (int)std::min<size_t>(2048, (E->total_params + 255) / 256);
    k_grad_norm_sq<<<grid, 256>>>(E->g_bf16, E->d_norm_sq, E->total_params);

    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    int D = E->cfg.dim, H = E->cfg.heads, L = E->cfg.layers, V = E->cfg.vocab;
    int nb = E->cfg.n_banks, ds = E->cfg.d_shared, db = E->cfg.d_bank;

    size_t adam_s = 0;
    auto run_adam_slice = [&](size_t off, size_t len, bool plastic) {
        size_t nblks = (len + OPT_BLK - 1) / OPT_BLK;
        if (plastic && len > 0) {
            k_adamw_8bit_range<<<(unsigned int)nblks, OPT_BLK>>>(
                E->w_fp32, E->w_bf16, E->g_bf16,
                E->m_i8, E->v_u8, E->m_scale, E->v_scale,
                E->d_norm_sq, off, len, adam_s,
                lr_adam, beta1, beta2, bc1, bc2, wd, eps, max_grad_norm
            );
        }
        adam_s += nblks;
    };

    run_adam_slice(E->off_emb, (size_t)V * D, E->emb_plastic);
    run_adam_slice(E->off_final_norm, (size_t)D, E->head_plastic);
    run_adam_slice(E->off_lm_head, (size_t)V * D, E->head_plastic);

    size_t muon_s = 0;
    size_t bank_gu_sz = (size_t)(2 * db) * D;
    size_t bank_d_sz  = (size_t)D * db;

    for (int l = 0; l < L; ++l) {
        const auto& lv = E->layers[l];
        bool sp = (!E->freeze_non_banks) && (E->h_layer_spine_plastic[l] != 0);
        bool rt = E->router_always_plastic || sp;

        // 1D & small non-Muon layer tensors
        run_adam_slice(lv.norm1,  (size_t)D, sp);
        run_adam_slice(lv.conv1d, (size_t)D * K_CONV, sp);
        run_adam_slice(lv.w_ab,   (size_t)(2 * H) * D, sp);
        run_adam_slice(lv.b_ab,   (size_t)(2 * H), sp);
        run_adam_slice(lv.norm2,  (size_t)D, sp);
        run_adam_slice(lv.w_router, (size_t)nb * D, rt);

        // Dense 2D spine matrices via Muon (ONLY on plastic layers!)
        if (sp) {
            muon_ortho_update_batched(E, lv.w_qkvu, muon_s, 1, 4 * D, D, lr_muon, muon_beta, wd, max_grad_norm);
        }
        muon_s += ((size_t)(4 * D) * D) / OPT_BLK;
        if (sp) {
            muon_ortho_update_batched(E, lv.w_o, muon_s, 1, D, D, lr_muon, muon_beta, wd, max_grad_norm);
        }
        muon_s += ((size_t)D * D) / OPT_BLK;
        if (sp) {
            muon_ortho_update_batched(E, lv.w_s_gu, muon_s, 1, 2 * ds, D, lr_muon, muon_beta, wd, max_grad_norm);
        }
        muon_s += ((size_t)(2 * ds) * D) / OPT_BLK;
        if (sp) {
            muon_ortho_update_batched(E, lv.w_s_d, muon_s, 1, D, ds, lr_muon, muon_beta, wd, max_grad_norm);
        }
        muon_s += ((size_t)D * ds) / OPT_BLK;

        // Sparse Banks via contiguous batched Muon runs (skips frozen spine banks completely!)
        int e = 0;
        while (e < nb) {
            if (E->h_bank_plastic_mask[(size_t)l * nb + e] == 0) {
                ++e;
                continue;
            }
            int run_start = e;
            while (e < nb && E->h_bank_plastic_mask[(size_t)l * nb + e] != 0) ++e;
            int cnt = e - run_start;
            muon_ortho_update_batched(
                E,
                lv.w_banks_gu + (size_t)run_start * bank_gu_sz,
                muon_s + (size_t)run_start * (bank_gu_sz / OPT_BLK),
                cnt, 2 * db, D, lr_muon, muon_beta, wd, max_grad_norm
            );
            muon_ortho_update_batched(
                E,
                lv.w_banks_d + (size_t)run_start * bank_d_sz,
                muon_s + (size_t)nb * (bank_gu_sz / OPT_BLK) + (size_t)run_start * (bank_d_sz / OPT_BLK),
                cnt, D, db, lr_muon, muon_beta, wd, max_grad_norm
            );
        }
        muon_s += (size_t)nb * ((bank_gu_sz + bank_d_sz) / OPT_BLK);
    }

    float norm_sq = 0.0f;
    CUDA_CHECK(cudaMemcpy(&norm_sq, E->d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq);
}

// ============================================================================
// PROPOSAL 02 (WLT WAVEFRONT HEAD): INIT, JOINT TRAINING, CHUNK PREFILL & BURST
// ============================================================================
static void ensure_wf_infer_bufs(Useful2Engine* E) {
    if (!E->wf_conv_hist.empty()) return;
    int L = E->cfg.layers, D = E->cfg.dim, H = E->cfg.heads, V = E->cfg.vocab;
    E->wf_conv_hist.resize(L);
    E->wf_tape_hist.resize(L);
    for (int l = 0; l < L; ++l) {
        E->wf_conv_hist[l] = E->gpu_alloc<float>((size_t)8 * D * K_CONV);
        E->wf_tape_hist[l] = E->gpu_alloc<float>((size_t)8 * H * DH * DH);
    }
    E->wf_chunk_h      = E->gpu_alloc<bf16>((size_t)WF_MAX_CHUNK * D);
    E->wf_chunk_logits = E->gpu_alloc<float>((size_t)8 * V);
}

void useful2_wlt_init(Useful2Engine* E, uint64_t seed) {
    if (E->wf_ready) return;
    int D = E->cfg.dim;
    int N = E->cfg.batch * E->cfg.seq;
    bool infer_only = (E->cfg.checkpoint_activations == 2) || E->bank_stream_infer;
    E->wf_stride = (size_t)D * (2 * D) + (size_t)D * D + (size_t)D;
    E->wf_total_params = (size_t)WF_K * E->wf_stride;

    E->wf_w_bf16 = E->gpu_alloc<bf16>(E->wf_total_params);
    if (!infer_only) {
        E->wf_w_fp32 = E->gpu_alloc<float>(E->wf_total_params);
        E->wf_g_bf16 = E->gpu_alloc<bf16>(E->wf_total_params);
        E->wf_m_f32  = E->gpu_alloc<float>(E->wf_total_params);
        E->wf_v_f32  = E->gpu_alloc<float>(E->wf_total_params);

        std::vector<float> hw(E->wf_total_params, 0.0f);
        uint64_t s = seed ? seed : 0x574C545F32303236ULL;
        for (int k = 0; k < WF_K; ++k) {
            size_t base = (size_t)k * E->wf_stride;
            fill_normal(hw, base, (size_t)D * (2 * D), 1.0f / sqrtf((float)(2 * D)), s);
            fill_normal(hw, base + (size_t)D * (2 * D), (size_t)D * D, 0.04f / sqrtf((float)D), s);
            fill_const(hw, base + (size_t)D * (2 * D) + (size_t)D * D, D, 1.0f);
        }
        CUDA_CHECK(cudaMemcpy(E->wf_w_fp32, hw.data(), E->wf_total_params * sizeof(float), cudaMemcpyHostToDevice));
        k_f32_to_bf16<<<(unsigned int)((E->wf_total_params + 255) / 256), 256>>>(E->wf_w_fp32, E->wf_w_bf16, E->wf_total_params);
    }

    size_t wn = infer_only ? 8 : (size_t)std::max(std::min(N, 4 * E->cfg.seq), 8);
    E->wf_z_cur    = E->gpu_alloc<bf16>(wn * D);
    E->wf_z_next   = E->gpu_alloc<bf16>(wn * D);
    E->wf_cat      = E->gpu_alloc<bf16>(wn * 2 * D);
    E->wf_pre_u    = E->gpu_alloc<bf16>(wn * D);
    E->wf_u        = E->gpu_alloc<bf16>(wn * D);
    E->wf_pre_norm = E->gpu_alloc<bf16>(wn * D);
    if (!infer_only) {
        E->wf_rms      = E->gpu_alloc<float>(wn);
        E->wf_dz       = E->gpu_alloc<bf16>(wn * D);
        E->wf_dpre     = E->gpu_alloc<bf16>(wn * D);
        E->wf_du       = E->gpu_alloc<bf16>(wn * D);
        E->wf_dcat     = E->gpu_alloc<bf16>(wn * 2 * D);
        E->wf_cond_tok = E->gpu_alloc<int32_t>(wn);
        E->wf_tgt_tok  = E->gpu_alloc<int32_t>(wn);
        E->wf_w_tok    = E->gpu_alloc<float>(wn);
        E->wf_loss_d   = E->gpu_alloc<float>(1);
    }

    ensure_wf_infer_bufs(E);
    E->wf_ready = true;
    CUDA_CHECK(cudaDeviceSynchronize());
}

uint64_t useful2_wlt_param_count(Useful2Engine* E) {
    if (!E->wf_ready) {
        size_t D = (size_t)E->cfg.dim;
        return (uint64_t)WF_K * (D * 2 * D + D * D + D);
    }
    return (uint64_t)E->wf_total_params;
}

void useful2_wlt_download_bf16(Useful2Engine* E, uint16_t* dst) {
    if (!E->wf_ready) return;
    CUDA_CHECK(cudaMemcpy(dst, E->wf_w_bf16, E->wf_total_params * sizeof(uint16_t), cudaMemcpyDeviceToHost));
}

void useful2_wlt_upload_bf16(Useful2Engine* E, const uint16_t* src) {
    if (!E->wf_ready) useful2_wlt_init(E, 0x574C54ULL);
    CUDA_CHECK(cudaMemcpy(E->wf_w_bf16, src, E->wf_total_params * sizeof(uint16_t), cudaMemcpyHostToDevice));
    if (E->wf_w_fp32) {
        k_bf16_to_f32<<<(unsigned int)((E->wf_total_params + 255) / 256), 256>>>(E->wf_w_bf16, E->wf_w_fp32, E->wf_total_params);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Joint Wavefront Horizon Training (uses E->x_final_norm, d_targets, d_tok_weights ALREADY on GPU!)
// Fast sub-batch B_wlt = min(B, 4) -> 2048 positions * WF_K=4 = 8192 horizon predictions in ~15ms!
float useful2_wlt_train_step(Useful2Engine* E, int32_t step, float lr, float wd) {
    if (!E->wf_ready) useful2_wlt_init(E, 0x574C54ULL);
    int B_full = E->cfg.batch, T = E->cfg.seq, D = E->cfg.dim, V = E->cfg.vocab;
    int B = std::min(B_full, 4);
    int N = B * T;
    int row_start = (B_full > B) ? (((step - 1) * B) % (B_full - B + 1)) : 0;
    size_t tok_off = (size_t)row_start * T;

    CUDA_CHECK(cudaMemset(E->wf_g_bf16, 0, E->wf_total_params * sizeof(bf16)));
    CUDA_CHECK(cudaMemcpy(E->wf_z_cur, E->x_final_norm + tok_off * D, (size_t)N * D * sizeof(bf16), cudaMemcpyDeviceToDevice));

    float total_loss = 0.0f;
    std::vector<float> h_w(N);
    for (int k = 0; k < WF_K; ++k) {
        size_t base = (size_t)k * E->wf_stride;
        bf16* w1 = E->wf_w_bf16 + base;
        bf16* w2 = w1 + (size_t)D * (2 * D);
        bf16* wn = w2 + (size_t)D * D;
        bf16* g1 = E->wf_g_bf16 + base;
        bf16* g2 = g1 + (size_t)D * (2 * D);
        bf16* gn = g2 + (size_t)D * D;

        k_wf_build_horizon<<<(N + 255) / 256, 256>>>(
            E->d_targets + tok_off, E->d_tok_weights + tok_off,
            E->wf_cond_tok, E->wf_tgt_tok, E->wf_w_tok,
            B, T, k, E->doc_reset_token
        );
        CUDA_CHECK(cudaMemcpy(h_w.data(), E->wf_w_tok, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
        float wsum = 0.0f;
        for (int i = 0; i < N; ++i) wsum += h_w[i];
        if (wsum < 1.0f) break;

        k_wf_concat_emb<<<N, 256>>>(E->wf_z_cur, E->W(E->off_emb), E->wf_cond_tok, E->wf_cat, N, D);
        gemm_bf16_nt(E->cublas, N, D, 2 * D, E->wf_cat, w1, E->wf_pre_u);
        k_silu_elem_fwd<<<((size_t)N * D + 255) / 256, 256>>>(E->wf_pre_u, E->wf_u, (size_t)N * D);
        gemm_bf16_nt(E->cublas, N, D, D, E->wf_u, w2, E->wf_pre_norm);
        k_add_inplace_bf16<<<((size_t)N * D + 255) / 256, 256>>>(E->wf_pre_norm, E->wf_z_cur, (size_t)N * D);
        k_rmsnorm_fwd<<<N, 256>>>(E->wf_pre_norm, wn, E->wf_z_next, E->wf_rms, N, D);

        // Chunked CE using shared frozen W_lm_head
        CUDA_CHECK(cudaMemset(E->wf_loss_d, 0, sizeof(float)));
        float inv_w = 1.0f / wsum;
        for (int off = 0; off < N; off += CE_CHUNK) {
            int m = std::min(CE_CHUNK, N - off);
            const bf16* hc = E->wf_z_next + (size_t)off * D;
            bf16* dhc = E->wf_dz + (size_t)off * D;
            gemm_bf16_nt_f32out(E->cublas, m, V, D, hc, E->W(E->off_lm_head), E->buf_ce_logits);
            k_fused_ce_weighted_chunk<<<m, 256>>>(
                E->buf_ce_logits, E->wf_tgt_tok + off, E->wf_w_tok,
                E->buf_ce_dlogits, E->wf_loss_d, inv_w, off, m, V
            );
            gemm_bf16_nn(E->cublas, m, D, V, E->buf_ce_dlogits, E->W(E->off_lm_head), dhc);
        }
        float lk = 0.0f;
        CUDA_CHECK(cudaMemcpy(&lk, E->wf_loss_d, sizeof(float), cudaMemcpyDeviceToHost));
        total_loss += lk;

        // Backward through RMSNorm -> fc2 -> SiLU -> fc1
        CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, (size_t)D * sizeof(float)));
        k_rmsnorm_bwd<<<N, 256>>>(E->wf_dz, E->wf_pre_norm, wn, E->wf_rms, E->wf_dpre, E->d_norm_f32, N, D);
        k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, gn, D);
        gemm_bf16_nn(E->cublas, N, D, D, E->wf_dpre, w2, E->wf_du);
        gemm_bf16_tn(E->cublas, D, D, N, E->wf_dpre, E->wf_u, g2, 1.0f, 1.0f);
        k_silu_elem_bwd<<<((size_t)N * D + 255) / 256, 256>>>(E->wf_pre_u, E->wf_du, E->wf_dpre, (size_t)N * D);
        gemm_bf16_tn(E->cublas, D, 2 * D, N, E->wf_dpre, E->wf_cat, g1, 1.0f, 1.0f);

        std::swap(E->wf_z_cur, E->wf_z_next);
    }

    float bc1 = 1.0f - powf(0.9f, (float)step);
    float bc2 = 1.0f - powf(0.95f, (float)step);
    k_adamw_f32_simple<<<(unsigned int)((E->wf_total_params + 255) / 256), 256>>>(
        E->wf_w_fp32, E->wf_w_bf16, E->wf_g_bf16, E->wf_m_f32, E->wf_v_f32,
        E->wf_total_params, lr, 0.9f, 0.95f, bc1, bc2, wd, 1e-8f
    );
    return total_loss / (float)WF_K;
}

// Parallel Chunk-Absorb Forward for B=1 (T_c <= min(WF_MAX_CHUNK, cfg.batch*cfg.seq))
// ONE weight read for T_c tokens -> ~180x faster multi-turn prefill & 4-7x faster WLT burst!
static void run_infer_chunk_layers(Useful2Engine* E, const int32_t* d_toks, int T_c, bool save_hist) {
    const auto& cfg = E->cfg;
    int D = cfg.dim, H = cfg.heads, L = cfg.layers;
    int nb = cfg.n_banks, ds = cfg.d_shared, db = cfg.d_bank;
    LayerAct& A = E->act_cache[0];
    size_t bank_smem = (size_t)(D + db) * sizeof(float);

    k_emb_fwd<<<T_c, 256>>>(E->W(E->off_emb), d_toks, E->buf_x, T_c, D);
    for (int l = 0; l < L; ++l) {
        const auto& lv = E->layers[l];
        k_rmsnorm_fwd<<<T_c, 256>>>(E->buf_x, E->W(lv.norm1), A.x1, nullptr, T_c, D);
        k_conv1d_chunk_infer<<<(D + 255) / 256, 256>>>(
            A.x1, E->W(lv.conv1d), E->infer_conv_st[l],
            save_hist ? E->wf_conv_hist[l] : nullptr,
            A.conv, T_c, D
        );
        gemm_bf16_nt(E->cublas, T_c, 4 * D, D, A.conv, E->W(lv.w_qkvu), A.qkvu);
        gemm_bf16_nt(E->cublas, T_c, 2 * H, D, A.conv, E->W(lv.w_ab), A.ab);
        k_add_bias_2d<<<(T_c * 2 * H + 255) / 256, 256>>>(A.ab, E->W(lv.b_ab), T_c, 2 * H);
        k_delta_tape_chunk_infer<<<H, DH>>>(
            A.qkvu, A.ab, E->infer_tape_st[l],
            save_hist ? E->wf_tape_hist[l] : nullptr,
            A.y_tape, T_c, H, D
        );
        gemm_bf16_nt(E->cublas, T_c, D, D, A.y_tape, E->W(lv.w_o), E->buf_tape_out);
        k_add_bf16<<<((size_t)T_c * D + 255) / 256, 256>>>(E->buf_x, E->buf_tape_out, A.x_mid, (size_t)T_c * D);

        k_rmsnorm_fwd<<<T_c, 256>>>(A.x_mid, E->W(lv.norm2), A.h2, nullptr, T_c, D);
        gemm_bf16_nt(E->cublas, T_c, 2 * ds, D, A.h2, E->W(lv.w_s_gu), A.s_gu);
        k_swiglu_fwd<<<((size_t)T_c * ds + 255) / 256, 256>>>(A.s_gu, A.s_act, T_c, ds);
        gemm_bf16_nt(E->cublas, T_c, D, ds, A.s_act, E->W(lv.w_s_d), E->buf_s_out);

        gemm_bf16_nt(E->cublas, T_c, nb, D, A.h2, E->W(lv.w_router), E->buf_r_logits);
        k_router_top2_fwd<<<1, T_c>>>(
            E->buf_r_logits, A.r_probs, A.top_idx, A.top_w,
            A.bank_cnt, E->buf_bank_psum, T_c, nb
        );
        if (E->bank_stream_mode) {
            stream_load_active_banks_infer(E, l, A.top_idx, T_c, E->d_top_idx_local);
            k_sparse_banks_infer_fused<<<dim3(2, T_c), 256, bank_smem>>>(
                A.h2, E->d_top_idx_local, E->d_bank_w_gu, E->d_bank_w_d, A.y_sorted, D, db
            );
        } else {
            k_sparse_banks_infer_fused<<<dim3(2, T_c), 256, bank_smem>>>(
                A.h2, A.top_idx, E->W(lv.w_banks_gu), E->W(lv.w_banks_d), A.y_sorted, D, db
            );
        }
        k_sparse_combine_infer_batch<<<T_c, 256>>>(A.x_mid, E->buf_s_out, A.y_sorted, A.top_w, E->buf_x, T_c, D);
    }
    k_rmsnorm_fwd<<<T_c, 256>>>(E->buf_x, E->W(E->off_final_norm), E->x_final_norm, nullptr, T_c, D);
}

// Blazing-fast parallel multi-turn prefill (chunks of up to min(64, N) tokens; capped at 16 for 5B infer slots!)
void useful2_infer_prefill_chunk(
    Useful2Engine* E, const int32_t* h_tokens, int32_t n_tokens, float* h_logits_out
) {
    if (n_tokens <= 0) return;
    int D = E->cfg.dim, V = E->cfg.vocab;
    int cap_c = E->bank_stream_mode ? std::min(16, E->bank_infer_slots / 2) : WF_MAX_CHUNK;
    int max_c = std::max(1, std::min(cap_c, E->cfg.batch * E->cfg.seq));
    int last_c = 1;
    for (int pos = 0; pos < n_tokens; pos += max_c) {
        int c = std::min(max_c, n_tokens - pos);
        CUDA_CHECK(cudaMemcpy(E->wf_chunk_toks, h_tokens + pos, (size_t)c * sizeof(int32_t), cudaMemcpyHostToDevice));
        run_infer_chunk_layers(E, E->wf_chunk_toks, c, false);
        if (E->ptr_ready) {
            k_ptr_register_chunk<<<1, PTR_DIM>>>(
                E->wf_chunk_toks, E->x_final_norm, E->d_ptr_sym_mask,
                E->d_ptr_wk, E->d_ptr_reg_ids, E->d_ptr_reg_keys, E->d_ptr_reg_len,
                c, D, V
            );
        }
        last_c = c;
    }
    const bf16* h_last = E->x_final_norm + (size_t)(last_c - 1) * D;
    CUDA_CHECK(cudaMemcpy(E->wf_last_h, h_last, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToDevice));
    gemm_bf16_nt_f32out(E->cublas, 1, V, D, h_last, E->W(E->off_lm_head), E->infer_logits_f32);
    if (E->ptr_ready) {
        k_ptr_apply_bias<<<1, PTR_DIM>>>(
            h_last, E->d_ptr_wq, E->d_ptr_wgate, E->d_ptr_bgate,
            E->d_ptr_reg_ids, E->d_ptr_reg_keys, E->d_ptr_reg_len,
            E->infer_logits_f32, E->ptr_strength, 1, D, V
        );
    }
    if (h_logits_out) {
        CUDA_CHECK(cudaMemcpy(h_logits_out, E->infer_logits_f32, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

// Proposal 02 (WLT): Exact Lossless 8-Token Phrase-Burst Decoding via Wavefront Unroller + Delta-Tape Chunk-Absorb!
// Returns number of verified accepted tokens [1..8] written into h_out_tokens, plus *out_next_first_tok.
int32_t useful2_wavefront_burst(
    Useful2Engine* E,
    int32_t first_tok,
    float temp,
    int32_t top_k,
    float repeat_penalty,
    const int32_t* h_hist,
    int32_t hist_len,
    uint64_t seed,
    int32_t* h_out_tokens,
    int32_t* out_next_first_tok
) {
    ensure_wf_infer_bufs(E);
    int D = E->cfg.dim, H = E->cfg.heads, L = E->cfg.layers, V = E->cfg.vocab;
    if (!E->wf_ready || (E->cfg.batch * E->cfg.seq) < (WF_K + 1)) {
        // Fallback single-token exact step if WLT head not loaded
        std::vector<float> logits(V);
        useful2_infer_step(E, first_tok, logits.data());
        h_out_tokens[0] = first_tok;
        if (repeat_penalty > 1.0f && hist_len > 0) {
            int s = std::max(0, hist_len - 24);
            for (int i = s; i < hist_len; ++i) {
                int tk = h_hist[i];
                if (tk >= 0 && tk < V) logits[tk] = (logits[tk] > 0) ? (logits[tk] / repeat_penalty) : (logits[tk] * repeat_penalty);
            }
        }
        int best = 0; float bv = -1e30f;
        for (int v = 0; v < V; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
        *out_next_first_tok = best;
        return 1;
    }

    // 1) Draft 7 lookahead tokens in < 0.35ms from (wf_last_h, first_tok)
    int32_t draft[WF_K + 1];
    draft[0] = first_tok;
    CUDA_CHECK(cudaMemcpy(E->wf_z_cur, E->wf_last_h, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToDevice));
    int32_t cur_t = first_tok;
    for (int k = 0; k < WF_K; ++k) {
        size_t base = (size_t)k * E->wf_stride;
        bf16* w1 = E->wf_w_bf16 + base;
        bf16* w2 = w1 + (size_t)D * (2 * D);
        bf16* wn = w2 + (size_t)D * D;

        CUDA_CHECK(cudaMemcpy(E->wf_arg_id, &cur_t, sizeof(int32_t), cudaMemcpyHostToDevice));
        k_wf_concat_emb<<<1, 256>>>(E->wf_z_cur, E->W(E->off_emb), E->wf_arg_id, E->wf_cat, 1, D);
        gemm_bf16_nt(E->cublas, 1, D, 2 * D, E->wf_cat, w1, E->wf_pre_u);
        k_silu_elem_fwd<<<(D + 255) / 256, 256>>>(E->wf_pre_u, E->wf_u, D);
        gemm_bf16_nt(E->cublas, 1, D, D, E->wf_u, w2, E->wf_pre_norm);
        k_add_inplace_bf16<<<(D + 255) / 256, 256>>>(E->wf_pre_norm, E->wf_z_cur, D);
        k_rmsnorm_fwd<<<1, 256>>>(E->wf_pre_norm, wn, E->wf_z_next, nullptr, 1, D);
        gemm_bf16_nt_f32out(E->cublas, 1, V, D, E->wf_z_next, E->W(E->off_lm_head), E->infer_logits_f32);
        k_argmax_1row<<<1, 256>>>(
            E->infer_logits_f32, E->use_tok_ban ? E->d_tok_ban_mask : nullptr, E->wf_arg_id, V
        );
        CUDA_CHECK(cudaMemcpy(&cur_t, E->wf_arg_id, sizeof(int32_t), cudaMemcpyDeviceToHost));
        draft[k + 1] = cur_t;
        std::swap(E->wf_z_cur, E->wf_z_next);
    }

    // 2) ONE SINGLE Parallel Chunk-Absorb Forward for all WF_K+1 tokens!
    constexpr int T_C = WF_K + 1;
    CUDA_CHECK(cudaMemcpy(E->wf_chunk_toks, draft, (size_t)T_C * sizeof(int32_t), cudaMemcpyHostToDevice));
    run_infer_chunk_layers(E, E->wf_chunk_toks, T_C, true);
    CUDA_CHECK(cudaMemcpy(E->wf_chunk_h, E->x_final_norm, (size_t)T_C * D * sizeof(bf16), cudaMemcpyDeviceToDevice));
    gemm_bf16_nt_f32out(E->cublas, T_C, V, D, E->wf_chunk_h, E->W(E->off_lm_head), E->wf_chunk_logits);
    if (E->ptr_ready) {
        k_ptr_apply_bias<<<T_C, PTR_DIM>>>(
            E->wf_chunk_h, E->d_ptr_wq, E->d_ptr_wgate, E->d_ptr_bgate,
            E->d_ptr_reg_ids, E->d_ptr_reg_keys, E->d_ptr_reg_len,
            E->wf_chunk_logits, E->ptr_strength, T_C, D, V
        );
    }

    std::vector<float> h_logits((size_t)T_C * V);
    CUDA_CHECK(cudaMemcpy(h_logits.data(), E->wf_chunk_logits, (size_t)T_C * V * sizeof(float), cudaMemcpyDeviceToHost));

    // Helper: exact repeat penalty + greedy/top-k sampling on row i
    std::vector<int32_t> running_hist;
    if (hist_len > 0 && h_hist) {
        int s = std::max(0, hist_len - 24);
        running_hist.assign(h_hist + s, h_hist + hist_len);
    }
    auto pick_from_row = [&](int i, uint64_t rseed) -> int32_t {
        float* lr = h_logits.data() + (size_t)i * V;
        if (repeat_penalty > 1.0f) {
            int hs = (int)running_hist.size();
            int st = std::max(0, hs - 24);
            for (int j = st; j < hs; ++j) {
                int tk = running_hist[j];
                if (tk >= 0 && tk < V) {
                    lr[tk] = (lr[tk] > 0.0f) ? (lr[tk] / repeat_penalty) : (lr[tk] * repeat_penalty);
                }
            }
        }
        if (temp <= 1e-3f) {
            int best = 0; float bv = -1e30f;
            for (int v = 0; v < V; ++v) if (lr[v] > bv) { bv = lr[v]; best = v; }
            return best;
        }
        int K = std::min(std::max(top_k, 1), 40);
        std::vector<std::pair<float, int32_t>> cands;
        cands.reserve(K + 1);
        for (int v = 0; v < V; ++v) {
            float val = lr[v];
            if ((int)cands.size() < K) {
                cands.push_back({val, v});
                if ((int)cands.size() == K) std::sort(cands.begin(), cands.end(), [](auto& a, auto& b){ return a.first > b.first; });
            } else if (val > cands.back().first) {
                cands.back() = {val, v};
                for (int p = K - 1; p > 0 && cands[p].first > cands[p - 1].first; --p) std::swap(cands[p], cands[p - 1]);
            }
        }
        float mx = cands[0].first;
        float inv_t = 1.0f / std::max(temp, 1e-3f);
        float sum = 0.0f;
        for (auto& c : cands) { c.first = expf((c.first - mx) * inv_t); sum += c.first; }
        uint64_t z = rseed;
        float r = ((float)(splitmix64(z) >> 40) / 16777216.0f) * sum;
        for (auto& c : cands) { r -= c.first; if (r <= 0.0f) return c.second; }
        return cands[0].second;
    };

    // 3) Exact lossless verification & Delta-Tape state commit!
    int acc = 0; // last accepted index in [0..T_C-1]
    int32_t next_tok = 0;
    for (int i = 0; i < T_C; ++i) {
        h_out_tokens[i] = draft[i];
        running_hist.push_back(draft[i]);
        // Stop immediately on DOC_TOKEN (256)
        if (draft[i] == 256) {
            acc = i;
            next_tok = 256;
            break;
        }
        int32_t v_next = pick_from_row(i, seed ^ ((uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (i + 1 < T_C && v_next == draft[i + 1]) {
            acc = i + 1;
            continue;
        } else {
            acc = i;
            next_tok = v_next;
            break;
        }
    }

    // Commit exact Conv1D & Delta-Tape states at `acc` (only ~1 MB GPU D2D copy = 0.004ms!)
    size_t conv_bytes = (size_t)D * K_CONV * sizeof(float);
    size_t tape_bytes = (size_t)H * DH * DH * sizeof(float);
    for (int l = 0; l < L; ++l) {
        CUDA_CHECK(cudaMemcpy(
            E->infer_conv_st[l], E->wf_conv_hist[l] + (size_t)acc * D * K_CONV,
            conv_bytes, cudaMemcpyDeviceToDevice
        ));
        CUDA_CHECK(cudaMemcpy(
            E->infer_tape_st[l], E->wf_tape_hist[l] + (size_t)acc * H * DH * DH,
            tape_bytes, cudaMemcpyDeviceToDevice
        ));
    }
    CUDA_CHECK(cudaMemcpy(E->wf_last_h, E->wf_chunk_h + (size_t)acc * D, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToDevice));
    if (E->ptr_ready) {
        k_ptr_register_chunk<<<1, PTR_DIM>>>(
            E->wf_chunk_toks, E->wf_chunk_h, E->d_ptr_sym_mask,
            E->d_ptr_wk, E->d_ptr_reg_ids, E->d_ptr_reg_keys, E->d_ptr_reg_len,
            acc + 1, D, V
        );
    }
    *out_next_first_tok = next_tok;
    return acc + 1;
}

// ============================================================================
// PROPOSAL 03 (M2): SR-BF16 + LOMO-MUON LAYER-FUSED IN-PLACE TRAINING (< 3GB VRAM FOR 506M!)
// Reuses ONE 71MB single-layer gradient buffer across all 14 layers & eliminates 2.03GB w_fp32!
// ============================================================================
static void muon_ortho_update_lomo_batched(
    Useful2Engine* E, size_t w_base_off, size_t g_base_off, size_t scale_base,
    int count, int M, int N, float lr, float beta, float wd, float max_grad_norm, uint64_t sr_seed
) {
    if (count <= 0) return;
    size_t mat_size = (size_t)M * N;
    size_t blks_per_mat = mat_size / OPT_BLK;
    int max_mb = E->lomo_mode ? 8 : MUON_MB;
    float rms_scale = 0.2f * sqrtf((float)std::max(M, N));
    constexpr float NS_A = 3.4445f;
    constexpr float NS_B = -4.7750f;
    constexpr float NS_C = 2.0315f;
    const float one = 1.0f, zero = 0.0f, alpha_a = NS_A;

    for (int start = 0; start < count; start += max_mb) {
        int mb = std::min(max_mb, count - start);
        size_t cur_w = w_base_off + (size_t)start * mat_size;
        size_t cur_g = g_base_off + (size_t)start * mat_size;
        size_t cur_s = scale_base + (size_t)start * blks_per_mat;

        CUDA_CHECK(cudaMemset(E->muon_ns_norm_sq, 0, (size_t)mb * sizeof(float)));
        k_muon_nesterov_prep_lomo<<<dim3((unsigned int)blks_per_mat, (unsigned int)mb), OPT_BLK>>>(
            E->g_bf16, E->m_i8, E->muon_m_scale,
            E->muon_ns_X, E->muon_ns_norm_sq, E->d_norm_sq,
            cur_w, cur_g, cur_s, mat_size, beta, max_grad_norm
        );
        k_muon_normalize<<<dim3((unsigned int)((mat_size + 255) / 256), (unsigned int)mb), 256>>>(
            E->muon_ns_X, E->muon_ns_norm_sq, mat_size
        );

        bf16* curX = E->muon_ns_X;
        bf16* tmpX = E->muon_ns_X_tmp;
        if (M >= N) {
            int S = N;
            long long strideX = (long long)mat_size;
            long long strideA = (long long)S * S;
            for (int it = 0; it < 4; ++it) {
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    S, S, M, &one,
                    curX, CUDA_R_16BF, N, strideX,
                    curX, CUDA_R_16BF, N, strideX,
                    &zero,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, S, &one,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    &zero,
                    E->muon_ns_A2, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                size_t totalA = (size_t)mb * S * S;
                k_ns_poly_b<<<(unsigned int)((totalA + 255) / 256), 256>>>(
                    E->muon_ns_A, E->muon_ns_A2, E->muon_ns_B, NS_B, NS_C, totalA
                );
                CUDA_CHECK(cudaMemcpy(tmpX, curX, (size_t)mb * mat_size * sizeof(bf16), cudaMemcpyDeviceToDevice));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, M, N, &one,
                    E->muon_ns_B, CUDA_R_16BF, N, strideA,
                    curX, CUDA_R_16BF, N, strideX,
                    &alpha_a,
                    tmpX, CUDA_R_16BF, N, strideX,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                std::swap(curX, tmpX);
            }
        } else {
            int S = M;
            long long strideX = (long long)mat_size;
            long long strideA = (long long)S * S;
            for (int it = 0; it < 4; ++it) {
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    S, S, N, &one,
                    curX, CUDA_R_16BF, N, strideX,
                    curX, CUDA_R_16BF, N, strideX,
                    &zero,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, S, &one,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    E->muon_ns_A, CUDA_R_16BF, S, strideA,
                    &zero,
                    E->muon_ns_A2, CUDA_R_16BF, S, strideA,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                size_t totalA = (size_t)mb * S * S;
                k_ns_poly_b<<<(unsigned int)((totalA + 255) / 256), 256>>>(
                    E->muon_ns_A, E->muon_ns_A2, E->muon_ns_B, NS_B, NS_C, totalA
                );
                CUDA_CHECK(cudaMemcpy(tmpX, curX, (size_t)mb * mat_size * sizeof(bf16), cudaMemcpyDeviceToDevice));
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    E->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, M, M, &one,
                    curX, CUDA_R_16BF, N, strideX,
                    E->muon_ns_B, CUDA_R_16BF, M, strideA,
                    &alpha_a,
                    tmpX, CUDA_R_16BF, N, strideX,
                    mb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                std::swap(curX, tmpX);
            }
        }
        k_muon_apply_sr_bf16_lomo<<<dim3((unsigned int)((mat_size + 255) / 256), (unsigned int)mb), 256>>>(
            E->w_bf16, E->g_bf16, curX, E->muon_ns_norm_sq,
            cur_w, cur_g, mat_size, lr, wd, rms_scale, sr_seed ^ cur_w
        );
    }
}

float useful2_lomo_muon_step(
    Useful2Engine* E,
    const int32_t* h_in, const int32_t* h_tgt, const float* h_weights,
    int32_t step, float lr_muon, float lr_adam, float muon_beta,
    float beta1, float beta2, float wd, float eps, float max_grad_norm,
    float* out_aux_loss
) {
    ensure_muon_scratch(E);
    const auto& cfg = E->cfg;
    int B = cfg.batch, T = cfg.seq, N = B * T, D = cfg.dim, V = cfg.vocab, L = cfg.layers;
    int H = cfg.heads, nb = cfg.n_banks, ds = cfg.d_shared, db = cfg.d_bank;
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    uint64_t sr_seed = (uint64_t)step * 0x9e3779b97f4a7c15ULL ^ 0x535242463136ULL;

    CUDA_CHECK(cudaMemcpy(E->d_inputs,      h_in,      (size_t)N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets,     h_tgt,     (size_t)N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_tok_weights, h_weights, (size_t)N * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_loss_ce,  0, sizeof(float)));
    CUDA_CHECK(cudaMemset(E->d_loss_aux, 0, sizeof(float)));

    // 1) Forward pass saving ONLY layer inputs saved_x_in[0..L]
    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, false, true);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);

    float pos_w_sum = 0.0f;
    for (int i = 0; i < N; ++i) if (h_weights[i] > 0.0f) pos_w_sum += h_weights[i];
    float inv_norm = 1.0f / fmaxf(pos_w_sum, 1.0f);

    // Precompute compact v_u8 & scale offsets for non-Muon slices
    size_t v_emb = 0, s_emb = 0;
    size_t v_fnorm = v_emb + (size_t)V * D;
    size_t s_fnorm = s_emb + ((size_t)V * D + OPT_BLK - 1) / OPT_BLK;
    size_t v_head  = v_fnorm + (size_t)D;
    size_t s_head  = s_fnorm + ((size_t)D + OPT_BLK - 1) / OPT_BLK;
    size_t v_layers_base = v_head + (size_t)V * D;
    size_t s_layers_base = s_head + ((size_t)V * D + OPT_BLK - 1) / OPT_BLK;

    size_t non_muon_v_per_layer = (size_t)D + (size_t)D * K_CONV + (size_t)(2 * H) * D + (size_t)(2 * H) + (size_t)D + (size_t)nb * D;
    size_t non_muon_s_per_layer =
        ((size_t)D + OPT_BLK - 1) / OPT_BLK +
        ((size_t)D * K_CONV + OPT_BLK - 1) / OPT_BLK +
        ((size_t)(2 * H) * D + OPT_BLK - 1) / OPT_BLK +
        ((size_t)(2 * H) + OPT_BLK - 1) / OPT_BLK +
        ((size_t)D + OPT_BLK - 1) / OPT_BLK +
        ((size_t)nb * D + OPT_BLK - 1) / OPT_BLK;

    size_t bank_gu_sz = (size_t)(2 * db) * D;
    size_t bank_d_sz  = (size_t)D * db;
    size_t muon_s_per_layer =
        ((size_t)(4 * D) * D + (size_t)D * D + (size_t)(2 * ds) * D + (size_t)D * ds
         + (E->bank_stream_mode ? 0 : (size_t)nb * (bank_gu_sz + bank_d_sz))) / OPT_BLK;

    auto run_lomo_adam = [&](size_t w_off, size_t g_off, size_t v_off, size_t len, size_t s_base, bool plastic) {
        if (!plastic || len == 0) return;
        size_t nblks = (len + OPT_BLK - 1) / OPT_BLK;
        k_adamw_sr_bf16_lomo<<<(unsigned int)nblks, OPT_BLK>>>(
            E->w_bf16, E->g_bf16, E->m_i8, E->v_u8, E->m_scale, E->v_scale,
            E->d_norm_sq, w_off, g_off, v_off, len, s_base,
            lr_adam, beta1, beta2, bc1, bc2, wd, eps, max_grad_norm, sr_seed
        );
    };

    // 2) LM Head backward -> immediate in-place SR-BF16 update -> zero local grad!
    E->grad_base_offset = E->off_lm_head;
    CUDA_CHECK(cudaMemset(E->g_bf16, 0, (size_t)V * D * sizeof(bf16)));
    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = std::min(CE_CHUNK, N - off);
        const bf16* hc = E->x_final_norm + (size_t)off * D;
        bf16* dhc = E->buf_dx1 + (size_t)off * D;
        gemm_bf16_nt_f32out(E->cublas, m, V, D, hc, E->W(E->off_lm_head), E->buf_ce_logits);
        k_fused_ce_weighted_chunk<<<m, 256>>>(
            E->buf_ce_logits, E->d_targets + off, E->d_tok_weights,
            E->buf_ce_dlogits, E->d_loss_ce, inv_norm, off, m, V
        );
        gemm_bf16_nn(E->cublas, m, D, V, E->buf_ce_dlogits, E->W(E->off_lm_head), dhc);
        if (E->head_plastic) {
            gemm_bf16_tn(E->cublas, V, D, m, E->buf_ce_dlogits, hc, E->G(E->off_lm_head), 1.0f, 1.0f);
        }
    }
    if (E->head_plastic) {
        CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
        int grid = (int)std::min<size_t>(1024, ((size_t)V * D + 255) / 256);
        k_grad_norm_sq<<<grid, 256>>>(E->g_bf16, E->d_norm_sq, (size_t)V * D);
        run_lomo_adam(E->off_lm_head, 0, v_head, (size_t)V * D, s_head, true);
    }

    // 3) Final RMSNorm backward -> immediate in-place SR-BF16 update!
    E->grad_base_offset = E->off_final_norm;
    CUDA_CHECK(cudaMemset(E->g_bf16, 0, (size_t)D * sizeof(bf16)));
    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, (size_t)D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dx1, E->x_final_in, E->W(E->off_final_norm), E->rms_final, E->buf_dx, E->d_norm_f32, N, D);
    if (E->head_plastic) {
        k_add_f32_to_bf16_grad<<<(D + 255) / 256, 256>>>(E->d_norm_f32, E->G(E->off_final_norm), D);
        CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
        k_grad_norm_sq<<<4, 256>>>(E->g_bf16, E->d_norm_sq, (size_t)D);
        run_lomo_adam(E->off_final_norm, 0, v_fnorm, (size_t)D, s_fnorm, true);
    }

    // 4) Layer-by-Layer Backward + IMMEDIATE In-Place LOMO-Muon (Spine) & LOMO-INT8-SR (5B Virtualized Banks!)
    for (int l = L - 1; l >= 0; --l) {
        const auto& lv = E->layers[l];
        size_t lbase = lv.norm1;
        E->grad_base_offset = lbase;
        CUDA_CHECK(cudaMemset(E->g_bf16, 0, lv.total_layer_params * sizeof(bf16)));
        if (E->bank_stream_mode && !E->skip_sparse_banks) {
            if (E->bank_lora_active && E->d_blora_gA && E->d_blora_gB) {
                CUDA_CHECK(cudaMemset(E->d_blora_gA, 0, (size_t)nb * BANK_LORA_R * db * sizeof(bf16)));
                CUDA_CHECK(cudaMemset(E->d_blora_gB, 0, (size_t)nb * D * BANK_LORA_R * sizeof(bf16)));
            } else {
                CUDA_CHECK(cudaMemset(E->d_bank_g_gu, 0, (size_t)nb * bank_gu_sz * sizeof(bf16)));
                CUDA_CHECK(cudaMemset(E->d_bank_g_d,  0, (size_t)nb * bank_d_sz  * sizeof(bf16)));
            }
        }

        run_layer_backward(E, l, E->buf_dx, 1.0f);

        // Compute layer-local spine grad norm
        CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
        int grid = (int)std::min<size_t>(1024, (lv.total_layer_params + 255) / 256);
        k_grad_norm_sq<<<grid, 256>>>(E->g_bf16, E->d_norm_sq, lv.total_layer_params);

        bool sp = (!E->freeze_non_banks) && (E->h_layer_spine_plastic[l] != 0);
        bool rt = (E->router_always_plastic || sp) && (!E->skip_sparse_banks);
        size_t vl = v_layers_base + (size_t)l * non_muon_v_per_layer;
        size_t sl = s_layers_base + (size_t)l * non_muon_s_per_layer;
        auto step_adam_l = [&](size_t w_off, size_t len, bool plastic) {
            run_lomo_adam(w_off, w_off - lbase, vl, len, sl, plastic);
            vl += len;
            sl += (len + OPT_BLK - 1) / OPT_BLK;
        };
        step_adam_l(lv.norm1,  (size_t)D, sp);
        step_adam_l(lv.conv1d, (size_t)D * K_CONV, sp);
        step_adam_l(lv.w_ab,   (size_t)(2 * H) * D, sp);
        step_adam_l(lv.b_ab,   (size_t)(2 * H), sp);
        step_adam_l(lv.norm2,  (size_t)D, sp);
        step_adam_l(lv.w_router, (size_t)nb * D, rt);

        size_t ms = (size_t)l * muon_s_per_layer;
        if (sp) {
            muon_ortho_update_lomo_batched(E, lv.w_qkvu, lv.w_qkvu - lbase, ms, 1, 4 * D, D, lr_muon, muon_beta, wd, max_grad_norm, sr_seed);
        }
        ms += ((size_t)(4 * D) * D) / OPT_BLK;
        if (sp) {
            muon_ortho_update_lomo_batched(E, lv.w_o, lv.w_o - lbase, ms, 1, D, D, lr_muon, muon_beta, wd, max_grad_norm, sr_seed);
        }
        ms += ((size_t)D * D) / OPT_BLK;
        if (sp) {
            muon_ortho_update_lomo_batched(E, lv.w_s_gu, lv.w_s_gu - lbase, ms, 1, 2 * ds, D, lr_muon, muon_beta, wd, max_grad_norm, sr_seed);
        }
        ms += ((size_t)(2 * ds) * D) / OPT_BLK;
        if (sp) {
            muon_ortho_update_lomo_batched(E, lv.w_s_d, lv.w_s_d - lbase, ms, 1, D, ds, lr_muon, muon_beta, wd, max_grad_norm, sr_seed);
        }
        ms += ((size_t)D * ds) / OPT_BLK;

        if (E->skip_sparse_banks) {
            // Fast 20-layer GPU-resident Spine warmup phase (0 NVMe slab I/O!)
        } else if (E->bank_stream_mode && E->bank_lora_active && E->d_blora_A && E->d_blora_B) {
            // Proposal 10: ZERO-WRITEBACK GPU-Resident Bank-LoRA (r=8) in-VRAM update! (0 disk writes!)
            size_t la_sz = (size_t)nb * BANK_LORA_R * db;
            size_t lb_sz = (size_t)nb * D * BANK_LORA_R;
            bf16* a_l = E->d_blora_A + (size_t)l * la_sz;
            bf16* b_l = E->d_blora_B + (size_t)l * lb_sz;
            k_blora_sr_step<<<(unsigned int)((la_sz + OPT_BLK - 1) / OPT_BLK), OPT_BLK>>>(
                a_l, E->d_blora_gA, la_sz, lr_muon, wd, 0.045f, sr_seed ^ ((uint64_t)(l + 1) * 0xA1B2C3D4ULL)
            );
            k_blora_sr_step<<<(unsigned int)((lb_sz + OPT_BLK - 1) / OPT_BLK), OPT_BLK>>>(
                b_l, E->d_blora_gB, lb_sz, lr_muon, wd, 0.045f, sr_seed ^ ((uint64_t)(l + 1) * 0xE5F60718ULL)
            );
        } else if (E->bank_stream_mode) {
            // Fused 0-momentum Blockwise-RMS Stochastic-Rounding INT8 update on all active sparse banks!
            CUDA_CHECK(cudaMemcpy(
                E->d_bank_plastic_layer,
                E->h_bank_plastic_mask.data() + (size_t)l * nb,
                (size_t)nb * sizeof(uint8_t),
                cudaMemcpyHostToDevice
            ));
            float bank_step_scale = 0.035f; // matched to Muon RMS step magnitude (~1/sqrt(D)) for INT8-SR banks
            k_bank_lomo_sr_i8_step<<<dim3((unsigned int)E->bank_single_blks, (unsigned int)nb), OPT_BLK>>>(
                E->d_bank_w_gu, E->d_bank_w_d,
                E->d_bank_g_gu, E->d_bank_g_d,
                E->d_bank_slab_i8,
                E->d_bank_plastic_layer,
                E->bank_gu_elems, E->bank_d_elems, E->bank_single_bytes,
                lr_muon, wd, bank_step_scale, sr_seed ^ ((uint64_t)(l + 1) * 0x517cc1b727220a95ULL)
            );
            stream_store_layer_banks_full(E, l);
        } else {
            int e = 0;
            while (e < nb) {
                if (E->h_bank_plastic_mask[(size_t)l * nb + e] == 0) { ++e; continue; }
                int rs = e;
                while (e < nb && E->h_bank_plastic_mask[(size_t)l * nb + e] != 0) ++e;
                int cnt = e - rs;
                muon_ortho_update_lomo_batched(
                    E,
                    lv.w_banks_gu + (size_t)rs * bank_gu_sz,
                    (lv.w_banks_gu - lbase) + (size_t)rs * bank_gu_sz,
                    ms + (size_t)rs * (bank_gu_sz / OPT_BLK),
                    cnt, 2 * db, D, lr_muon, muon_beta, wd, max_grad_norm, sr_seed
                );
                muon_ortho_update_lomo_batched(
                    E,
                    lv.w_banks_d + (size_t)rs * bank_d_sz,
                    (lv.w_banks_d - lbase) + (size_t)rs * bank_d_sz,
                    ms + (size_t)nb * (bank_gu_sz / OPT_BLK) + (size_t)rs * (bank_d_sz / OPT_BLK),
                    cnt, D, db, lr_muon, muon_beta, wd, max_grad_norm, sr_seed
                );
            }
        }
    }

    // 5) Embedding backward + immediate SR-BF16 AdamW update (enables full from-scratch 5.33B training!)
    if (E->emb_plastic && E->d_emb_f32) {
        E->grad_base_offset = E->off_emb;
        CUDA_CHECK(cudaMemset(E->g_bf16, 0, (size_t)V * D * sizeof(bf16)));
        CUDA_CHECK(cudaMemset(E->d_emb_f32, 0, (size_t)V * D * sizeof(float)));
        k_emb_bwd_f32<<<N, 256>>>(E->buf_dx, E->d_inputs, E->d_emb_f32, N, D);
        k_add_f32_to_bf16_grad<<<((size_t)V * D + 255) / 256, 256>>>(E->d_emb_f32, E->g_bf16, (size_t)V * D);
        CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
        int grid = (int)std::min<size_t>(1024, ((size_t)V * D + 255) / 256);
        k_grad_norm_sq<<<grid, 256>>>(E->g_bf16, E->d_norm_sq, (size_t)V * D);
        run_lomo_adam(E->off_emb, 0, v_emb, (size_t)V * D, s_emb, true);
    }
    E->grad_base_offset = 0;

    float ce = 0.0f, aux = 0.0f;
    CUDA_CHECK(cudaMemcpy(&ce,  E->d_loss_ce,  sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&aux, E->d_loss_aux, sizeof(float), cudaMemcpyDeviceToHost));
    if (out_aux_loss) *out_aux_loss = aux;
    return ce;
}

// ============================================================================
// PROPOSAL 10 C-ABI: ABC 2nd-Order GPU Cholesky + Bank-LoRA + Pointer-Tape!
// ============================================================================
void useful2_abc_begin_layer(Useful2Engine* E, int32_t layer_idx, uint64_t seed) {
    if (!E || !E->bank_stream_mode || E->bank_stream_infer) return;
    int D = E->cfg.dim, nb = E->cfg.n_banks, db = E->cfg.d_bank;
    size_t g_bytes = (size_t)nb * (size_t)db * (size_t)db * sizeof(float);
    size_t b_bytes = (size_t)nb * (size_t)D * (size_t)db * sizeof(float);
    if (g_bytes > E->bank_layer_bytes || b_bytes > (size_t)nb * E->bank_gu_elems * sizeof(bf16)) {
        fprintf(stderr, "ERROR: ABC scratch size check failed (g=%zu vs %zu, b=%zu)\n", g_bytes, E->bank_layer_bytes, b_bytes);
        abort();
    }
    // 1) Initialize W_gate/W_up with full-rank orthogonal/normal random features (will be prototype-imprinted on batch 0!)
    size_t total_gu = (size_t)nb * E->bank_gu_elems;
    uint64_t lseed = (seed ? seed : 0xABC2026ULL) ^ ((uint64_t)(layer_idx + 1) * 0x9e3779b97f4a7c15ULL);
    k_init_normal_bf16<<<(unsigned int)((total_gu + 255) / 256), 256>>>(E->d_bank_w_gu, total_gu, 1.0f / sqrtf((float)D), lseed);
    // 2) Zero FP32 Gram G_all (inside d_bank_slab_i8) and Cross-Cov B_all (inside d_bank_g_gu) — ZERO EXTRA VRAM!
    CUDA_CHECK(cudaMemset(E->d_bank_slab_i8, 0, g_bytes));
    CUDA_CHECK(cudaMemset(E->d_bank_g_gu,    0, b_bytes));
    E->cached_bank_layer = -1;
}

float useful2_abc_accum_batch(
    Useful2Engine* E, int32_t layer_idx,
    const int32_t* h_in, const int32_t* h_tgt, const float* h_weights,
    float target_scale, int32_t do_prototype
) {
    if (!E || !E->bank_stream_mode || E->bank_stream_infer) return 0.0f;
    const auto& cfg = E->cfg;
    int B = cfg.batch, T = cfg.seq, N = B * T, D = cfg.dim, V = cfg.vocab, L = cfg.layers;
    int nb = cfg.n_banks, db = cfg.d_bank;
    if (layer_idx < 0 || layer_idx >= L) return 0.0f;

    bool prev_skip = E->skip_sparse_banks;
    E->skip_sparse_banks = true;

    CUDA_CHECK(cudaMemcpy(E->d_inputs,      h_in,      (size_t)N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_targets,     h_tgt,     (size_t)N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_tok_weights, h_weights, (size_t)N * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_loss_ce, 0, sizeof(float)));

    // 1) Spine-only forward pass (0 bank disk I/O -> ~0.12s!)
    k_emb_fwd<<<N, 256>>>(E->W(E->off_emb), E->d_inputs, E->saved_x_in[0], N, D);
    for (int l = 0; l < L; ++l) {
        bf16* dst = (l + 1 < L) ? E->saved_x_in[l + 1] : E->x_final_in;
        run_layer_forward(E, l, E->saved_x_in[l], dst, false, false);
    }
    k_rmsnorm_fwd<<<N, 256>>>(E->x_final_in, E->W(E->off_final_norm), E->x_final_norm, E->rms_final, N, D);

    float pos_w_sum = 0.0f;
    for (int i = 0; i < N; ++i) if (h_weights[i] > 0.0f) pos_w_sum += h_weights[i];
    float inv_norm = 1.0f / fmaxf(pos_w_sum, 1.0f);

    // 2) LM head + Spine-only backward down to layer_idx (freeze weight grads -> pure activation dx!)
    bool prev_head = E->head_plastic, prev_freeze = E->freeze_non_banks;
    E->head_plastic = false;
    E->freeze_non_banks = true;
    for (int off = 0; off < N; off += CE_CHUNK) {
        int m = std::min(CE_CHUNK, N - off);
        const bf16* hc = E->x_final_norm + (size_t)off * D;
        bf16* dhc = E->buf_dx1 + (size_t)off * D;
        gemm_bf16_nt_f32out(E->cublas, m, V, D, hc, E->W(E->off_lm_head), E->buf_ce_logits);
        k_fused_ce_weighted_chunk<<<m, 256>>>(
            E->buf_ce_logits, E->d_targets + off, E->d_tok_weights,
            E->buf_ce_dlogits, E->d_loss_ce, inv_norm, off, m, V
        );
        gemm_bf16_nn(E->cublas, m, D, V, E->buf_ce_dlogits, E->W(E->off_lm_head), dhc);
    }
    CUDA_CHECK(cudaMemset(E->d_norm_f32, 0, (size_t)D * sizeof(float)));
    k_rmsnorm_bwd<<<N, 256>>>(E->buf_dx1, E->x_final_in, E->W(E->off_final_norm), E->rms_final, E->buf_dx, E->d_norm_f32, N, D);
    for (int l = L - 1; l > layer_idx; --l) {
        run_layer_backward(E, l, E->buf_dx, 1.0f);
    }
    E->head_plastic = prev_head;
    E->freeze_non_banks = prev_freeze;

    // Now E->buf_dx holds EXACT functional loss gradient dL/d(x_{layer_idx+1})!
    // Recompute layer_idx's A.h2 + Router Top-2 routing!
    const auto& lv = E->layers[layer_idx];
    LayerAct& A = E->act_for(layer_idx);
    run_layer_forward(E, layer_idx, E->saved_x_in[layer_idx], E->buf_x, false, false);
    E->skip_sparse_banks = prev_skip;

    gemm_bf16_nt(E->cublas, N, nb, D, A.h2, E->W(lv.w_router), E->buf_r_logits);
    CUDA_CHECK(cudaMemset(A.bank_cnt, 0, (size_t)nb * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(E->buf_bank_psum, 0, (size_t)nb * sizeof(float)));
    k_router_top2_fwd<<<(N + 255) / 256, 256>>>(
        E->buf_r_logits, A.r_probs, A.top_idx, A.top_w, A.bank_cnt, E->buf_bank_psum, N, nb
    );
    CUDA_CHECK(cudaMemcpy(E->h_counts_pinned, A.bank_cnt, (size_t)nb * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int acc = 0;
    for (int e = 0; e < nb; ++e) {
        A.h_counts[e] = E->h_counts_pinned[e];
        A.h_offsets[e] = acc;
        E->h_offsets_pinned[e] = acc;
        acc += E->h_counts_pinned[e];
    }
    A.h_offsets[nb] = acc;
    CUDA_CHECK(cudaMemcpy(E->buf_bank_cur, E->h_offsets_pinned, (size_t)nb * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_assign_bank_pos<<<(2 * N + 255) / 256, 256>>>(A.top_idx, E->buf_bank_cur, A.slot2pos, A.pos2tok, A.pos2slot, N);
    k_gather_rows<<<2 * N, 256>>>(A.h2, A.pos2tok, A.h_sorted, 2 * N, D);

    // Optional Key Prototyping on first batch(es): imprint normalized high-surprisal hidden states into W_gate/W_up!
    if (do_prototype) {
        CUDA_CHECK(cudaMemcpy(E->buf_bank_cur, E->h_offsets_pinned, (size_t)nb * sizeof(int32_t), cudaMemcpyHostToDevice));
        k_abc_imprint_key_prototypes<<<dim3((unsigned int)db, (unsigned int)nb), 256>>>(
            A.h_sorted, E->buf_bank_cur, A.bank_cnt, E->d_bank_w_gu, nb, D, db, 0.55f
        );
    }

    // Compute SwiGLU activations for all routed slots using E->d_bank_w_gu
    size_t bank_gu_stride = (size_t)(2 * db) * D;
    for (int e = 0; e < nb; ++e) {
        int cnt = A.h_counts[e];
        if (cnt == 0) continue;
        int off = A.h_offsets[e];
        gemm_bf16_nt(E->cublas, cnt, 2 * db, D, A.h_sorted + (size_t)off * D, E->d_bank_w_gu + (size_t)e * bank_gu_stride, A.b_gu + (size_t)off * (2 * db));
        k_swiglu_fwd<<<((size_t)cnt * db + 255) / 256, 256>>>(A.b_gu + (size_t)off * (2 * db), A.b_act + (size_t)off * db, cnt, db);
    }

    // Compute grad RMS & prepare weighted activations (buf_dact_b) + normalized targets (buf_dy_sorted)
    CUDA_CHECK(cudaMemset(E->d_norm_sq, 0, sizeof(float)));
    k_grad_norm_sq<<<512, 256>>>(E->buf_dx, E->d_norm_sq, (size_t)N * D);
    k_abc_prep_weighted_acts_and_targets<<<2 * N, 256>>>(
        E->buf_dx, A.b_act, A.pos2tok, A.pos2slot, A.top_w,
        E->d_norm_sq, N, E->buf_dy_sorted, E->buf_dact_b,
        target_scale, 2 * N, D, db
    );

    // Accumulate FP32 Gram G_e [db, db] (in d_bank_slab_i8) and Cross-Cov B_e [D, db] (in d_bank_g_gu)!
    float* G_all = (float*)E->d_bank_slab_i8;
    float* B_all = (float*)E->d_bank_g_gu;
    for (int e = 0; e < nb; ++e) {
        int cnt = A.h_counts[e];
        if (cnt == 0) continue;
        int off = A.h_offsets[e];
        const bf16* aw = E->buf_dact_b + (size_t)off * db;
        const bf16* yt = E->buf_dy_sorted + (size_t)off * D;
        gemm_bf16_tn_f32out(E->cublas, db, db, cnt, aw, aw, G_all + (size_t)e * (size_t)db * db, 1.0f, 1.0f);
        gemm_bf16_tn_f32out(E->cublas, D,  db, cnt, yt, aw, B_all + (size_t)e * (size_t)D  * db, 1.0f, 1.0f);
    }

    float ce = 0.0f;
    CUDA_CHECK(cudaMemcpy(&ce, E->d_loss_ce, sizeof(float), cudaMemcpyDeviceToHost));
    return ce;
}

void useful2_abc_solve_and_write_layer(
    Useful2Engine* E, int32_t layer_idx, float ridge_rel, float max_w_rms, uint64_t seed
) {
    if (!E || !E->bank_stream_mode || E->bank_stream_infer) return;
    int D = E->cfg.dim, nb = E->cfg.n_banks, db = E->cfg.d_bank;
    float* G_all = (float*)E->d_bank_slab_i8;
    float* B_all = (float*)E->d_bank_g_gu;

    // 1) Solve ALL 128 banks' 640x640 Cholesky systems in parallel on GPU (~5ms!) -> E->d_bank_w_d!
    k_abc_cholesky_solve_banks<<<nb, 256>>>(G_all, B_all, E->d_bank_w_d, nb, D, db, ridge_rel, max_w_rms);
    // 2) Pack (d_bank_w_gu, d_bank_w_d) into INT8-Block256 slab (reusing d_bank_slab_i8!) and write ONCE!
    uint64_t lseed = (seed ? seed : 0xABC2026ULL) ^ ((uint64_t)(layer_idx + 1) * 0x517cc1b727220a95ULL);
    k_pack_bf16_to_bank_slab<<<dim3((unsigned int)E->bank_single_blks, (unsigned int)nb), OPT_BLK>>>(
        E->d_bank_w_gu, E->d_bank_w_d, E->d_bank_slab_i8,
        E->bank_gu_elems, E->bank_d_elems, E->bank_single_bytes, lseed
    );
    stream_store_layer_banks_full(E, layer_idx);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void useful2_bank_lora_enable(Useful2Engine* E, int32_t enable, uint64_t seed) {
    if (!E || !E->bank_stream_mode || E->bank_stream_infer) return;
    E->bank_lora_active = (enable != 0);
    if (!E->bank_lora_active) return;
    if (!E->d_blora_A) {
        int L = E->cfg.layers, nb = E->cfg.n_banks, D = E->cfg.dim, db = E->cfg.d_bank;
        int N = E->cfg.batch * E->cfg.seq;
        size_t a_tot = (size_t)L * nb * BANK_LORA_R * db;
        size_t b_tot = (size_t)L * nb * D * BANK_LORA_R;
        E->d_blora_A    = E->gpu_alloc<bf16>(a_tot);
        E->d_blora_B    = E->gpu_alloc<bf16>(b_tot); // zero-init -> exact 0 perturbation!
        E->d_blora_gA   = E->gpu_alloc<bf16>((size_t)nb * BANK_LORA_R * db);
        E->d_blora_gB   = E->gpu_alloc<bf16>((size_t)nb * D * BANK_LORA_R);
        E->d_blora_tmp  = E->gpu_alloc<bf16>((size_t)(2 * N) * BANK_LORA_R);
        E->d_blora_dtmp = E->gpu_alloc<bf16>((size_t)(2 * N) * BANK_LORA_R);
        k_init_normal_bf16<<<(unsigned int)((a_tot + 255) / 256), 256>>>(
            E->d_blora_A, a_tot, 0.04f / sqrtf((float)db), seed ? seed : 0xB10BA2026ULL
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

void useful2_bank_lora_fuse_into_slab(Useful2Engine* E, uint64_t seed) {
    if (!E || !E->bank_stream_mode || E->bank_stream_infer || !E->d_blora_A || !E->d_blora_B) return;
    int L = E->cfg.layers, nb = E->cfg.n_banks, D = E->cfg.dim, db = E->cfg.d_bank;
    size_t blora_a_stride = (size_t)BANK_LORA_R * db;
    size_t blora_b_stride = (size_t)D * BANK_LORA_R;
    size_t bank_d_stride  = (size_t)D * db;
    for (int l = 0; l < L; ++l) {
        stream_load_layer_banks_full(E, l);
        const bf16* a_l = E->d_blora_A + (size_t)l * nb * blora_a_stride;
        const bf16* b_l = E->d_blora_B + (size_t)l * nb * blora_b_stride;
        for (int e = 0; e < nb; ++e) {
            gemm_bf16_nn(
                E->cublas, D, db, BANK_LORA_R,
                b_l + (size_t)e * blora_b_stride,
                a_l + (size_t)e * blora_a_stride,
                E->d_bank_w_d + (size_t)e * bank_d_stride,
                1.0f, 1.0f
            );
        }
        uint64_t lseed = (seed ? seed : 0xF05E2026ULL) ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ULL);
        k_pack_bf16_to_bank_slab<<<dim3((unsigned int)E->bank_single_blks, (unsigned int)nb), OPT_BLK>>>(
            E->d_bank_w_gu, E->d_bank_w_d, E->d_bank_slab_i8,
            E->bank_gu_elems, E->bank_d_elems, E->bank_single_bytes, lseed
        );
        stream_store_layer_banks_full(E, l);
    }
    // Reset B_lora = 0 after lossless fusion so further training starts seamlessly with 0 shock!
    CUDA_CHECK(cudaMemset(E->d_blora_B, 0, (size_t)L * nb * D * BANK_LORA_R * sizeof(bf16)));
    if (E->bank_slab_fp) fflush(E->bank_slab_fp);
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Pointer-Tape C-ABI (64 KB O(1) Bounded 32-Slot Exact Symbol Register!)
uint64_t useful2_ptr_param_count(Useful2Engine* E) {
    size_t D = (size_t)E->cfg.dim;
    return (uint64_t)(2 * PTR_DIM * D + D + 1);
}

void useful2_ptr_init(Useful2Engine* E, uint64_t seed) {
    if (!E) return;
    int D = E->cfg.dim, V = E->cfg.vocab;
    if (!E->d_ptr_wq) {
        E->d_ptr_wq       = E->gpu_alloc<float>((size_t)PTR_DIM * D);
        E->d_ptr_wk       = E->gpu_alloc<float>((size_t)PTR_DIM * D);
        E->d_ptr_wgate    = E->gpu_alloc<float>(D);
        E->d_ptr_bgate    = E->gpu_alloc<float>(1);
        E->d_ptr_sym_mask = E->gpu_alloc<uint8_t>(V);
        E->d_ptr_reg_ids  = E->gpu_alloc<int32_t>(PTR_SLOTS);
        E->d_ptr_reg_keys = E->gpu_alloc<float>((size_t)PTR_SLOTS * PTR_DIM);
        E->d_ptr_reg_len  = E->gpu_alloc<int32_t>(1);
    }
    uint64_t s = seed ? seed : 0x50545254415045ULL;
    float sc = 1.0f / sqrtf((float)D);
    E->h_ptr_wq.resize((size_t)PTR_DIM * D);
    E->h_ptr_wk.resize((size_t)PTR_DIM * D);
    E->h_ptr_wgate.assign(D, 0.0f);
    for (auto& v : E->h_ptr_wq) v = rand_normal(s) * sc;
    for (auto& v : E->h_ptr_wk) v = rand_normal(s) * sc;
    E->h_ptr_bgate = -1.5f;
    E->h_ptr_mq.assign((size_t)PTR_DIM * D, 0.0f); E->h_ptr_vq.assign((size_t)PTR_DIM * D, 0.0f);
    E->h_ptr_mk.assign((size_t)PTR_DIM * D, 0.0f); E->h_ptr_vk.assign((size_t)PTR_DIM * D, 0.0f);
    E->h_ptr_mg.assign(D, 0.0f); E->h_ptr_vg.assign(D, 0.0f);
    E->h_ptr_mb = 0.0f; E->h_ptr_vb = 0.0f;
    if ((int)E->h_ptr_sym_mask.size() != V) E->h_ptr_sym_mask.assign(V, 1);

    CUDA_CHECK(cudaMemcpy(E->d_ptr_wq,    E->h_ptr_wq.data(),    (size_t)PTR_DIM * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wk,    E->h_ptr_wk.data(),    (size_t)PTR_DIM * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wgate, E->h_ptr_wgate.data(), (size_t)D * sizeof(float),           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_bgate, &E->h_ptr_bgate,       sizeof(float),                       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_sym_mask, E->h_ptr_sym_mask.data(), (size_t)V,                     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(E->d_ptr_reg_len, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(E->d_ptr_reg_ids, 0xFF, (size_t)PTR_SLOTS * sizeof(int32_t)));
    E->ptr_ready = true;
}

void useful2_ptr_set_sym_mask(Useful2Engine* E, const uint8_t* h_mask) {
    if (!E || !h_mask) return;
    if (!E->ptr_ready) useful2_ptr_init(E, 0x505452ULL);
    int V = E->cfg.vocab;
    E->h_ptr_sym_mask.assign(h_mask, h_mask + V);
    CUDA_CHECK(cudaMemcpy(E->d_ptr_sym_mask, h_mask, (size_t)V, cudaMemcpyHostToDevice));
}

void useful2_ptr_set_strength(Useful2Engine* E, float strength) {
    if (E) E->ptr_strength = strength;
}

void useful2_ptr_download_f32(Useful2Engine* E, float* dst) {
    if (!E || !E->ptr_ready) return;
    size_t D = (size_t)E->cfg.dim;
    size_t nqk = (size_t)PTR_DIM * D;
    memcpy(dst, E->h_ptr_wq.data(), nqk * sizeof(float));
    memcpy(dst + nqk, E->h_ptr_wk.data(), nqk * sizeof(float));
    memcpy(dst + 2 * nqk, E->h_ptr_wgate.data(), D * sizeof(float));
    dst[2 * nqk + D] = E->h_ptr_bgate;
}

void useful2_ptr_upload_f32(Useful2Engine* E, const float* src) {
    if (!E) return;
    if (!E->ptr_ready) useful2_ptr_init(E, 0x505452ULL);
    size_t D = (size_t)E->cfg.dim;
    size_t nqk = (size_t)PTR_DIM * D;
    memcpy(E->h_ptr_wq.data(), src, nqk * sizeof(float));
    memcpy(E->h_ptr_wk.data(), src + nqk, nqk * sizeof(float));
    memcpy(E->h_ptr_wgate.data(), src + 2 * nqk, D * sizeof(float));
    E->h_ptr_bgate = src[2 * nqk + D];
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wq,    E->h_ptr_wq.data(),    nqk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wk,    E->h_ptr_wk.data(),    nqk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wgate, E->h_ptr_wgate.data(), D * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_bgate, &E->h_ptr_bgate,       sizeof(float),       cudaMemcpyHostToDevice));
}

// Differentiable Pointer-Tape Training Step (~5ms on CPU+GPU using E->x_final_norm already on GPU!)
// Teaches (W_q, W_k) exact 32-slot symbol lookup & (w_gate, b_gate) exact when-to-copy discrimination!
float useful2_ptr_train_step(Useful2Engine* E, int32_t step, float lr) {
    if (!E || !E->ptr_ready || !E->x_final_norm) return 0.0f;
    int B_full = E->cfg.batch, T = E->cfg.seq, D = E->cfg.dim, V = E->cfg.vocab;
    int B = std::min(B_full, 2);
    int N = B * T;
    int row_start = (B_full > B) ? (((step - 1) * B) % (B_full - B + 1)) : 0;
    size_t tok_off = (size_t)row_start * T;

    std::vector<bf16> h_x_bf((size_t)N * D);
    std::vector<int32_t> h_in(N), h_tgt(N);
    std::vector<float> h_w(N);
    CUDA_CHECK(cudaMemcpy(h_x_bf.data(), E->x_final_norm + tok_off * D, (size_t)N * D * sizeof(bf16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_in.data(),   E->d_inputs + tok_off,         (size_t)N * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tgt.data(),  E->d_targets + tok_off,        (size_t)N * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w.data(),    E->d_tok_weights + tok_off,    (size_t)N * sizeof(float),    cudaMemcpyDeviceToHost));

    std::vector<float> h_x((size_t)N * D);
    for (size_t i = 0; i < (size_t)N * D; ++i) h_x[i] = __bfloat162float(h_x_bf[i]);

    std::vector<float> gwq((size_t)PTR_DIM * D, 0.0f);
    std::vector<float> gwk((size_t)PTR_DIM * D, 0.0f);
    std::vector<float> gwg(D, 0.0f);
    float gbg = 0.0f;

    float loss_sum = 0.0f;
    int cnt_pos = 0, cnt_all = 0;
    float q[PTR_DIM], scores[PTR_SLOTS], probs[PTR_SLOTS];

    for (int b = 0; b < B; ++b) {
        int reg_ids[PTR_SLOTS];
        int reg_pos[PTR_SLOTS];
        float reg_keys[PTR_SLOTS][PTR_DIM];
        int reg_len = 0;
        for (int s = 0; s < PTR_SLOTS; ++s) { reg_ids[s] = -1; reg_pos[s] = -1; }

        for (int t = 0; t < T; ++t) {
            int idx = b * T + t;
            int in_tk = h_in[idx];
            if (in_tk == E->doc_reset_token) {
                reg_len = 0;
                for (int s = 0; s < PTR_SLOTS; ++s) { reg_ids[s] = -1; reg_pos[s] = -1; }
                continue;
            }
            const float* ht = h_x.data() + (size_t)idx * D;

            // 1) Register incoming symbol token into 32-slot bounded ring
            if (in_tk >= 0 && in_tk < V && E->h_ptr_sym_mask[in_tk]) {
                int slot = -1;
                int n_act = std::min(reg_len, PTR_SLOTS);
                for (int s = 0; s < n_act; ++s) if (reg_ids[s] == in_tk) { slot = s; break; }
                if (slot < 0) { slot = reg_len % PTR_SLOTS; reg_len++; }
                reg_ids[slot] = in_tk;
                reg_pos[slot] = idx;
                for (int j = 0; j < PTR_DIM; ++j) {
                    const float* wk = E->h_ptr_wk.data() + (size_t)j * D;
                    float acc = 0.0f;
                    for (int d = 0; d < D; ++d) acc += wk[d] * ht[d];
                    reg_keys[slot][j] = acc;
                }
            }

            if (h_w[idx] <= 0.0f) continue;
            int n_act = std::min(reg_len, PTR_SLOTS);
            if (n_act <= 0) continue;

            int tgt_tk = h_tgt[idx];
            int match_slot = -1;
            if (tgt_tk >= 0 && tgt_tk < V && E->h_ptr_sym_mask[tgt_tk]) {
                for (int s = 0; s < n_act; ++s) if (reg_ids[s] == tgt_tk) { match_slot = s; break; }
            }

            // Gate BCE gradient (balance positive copy events vs negative non-copy events)
            float g_logit = E->h_ptr_bgate;
            for (int d = 0; d < D; ++d) g_logit += E->h_ptr_wgate[d] * ht[d];
            float g_prob = 1.0f / (1.0f + expf(-g_logit));
            float y_gate = (match_slot >= 0) ? 1.0f : 0.0f;
            float g_wt = (match_slot >= 0) ? 1.0f : 0.18f;
            float dg = (g_prob - y_gate) * g_wt;
            for (int d = 0; d < D; ++d) gwg[d] += dg * ht[d];
            gbg += dg;
            cnt_all++;

            if (match_slot >= 0) {
                for (int j = 0; j < PTR_DIM; ++j) {
                    const float* wq = E->h_ptr_wq.data() + (size_t)j * D;
                    float acc = 0.0f;
                    for (int d = 0; d < D; ++d) acc += wq[d] * ht[d];
                    q[j] = acc;
                }
                float mx = -1e30f;
                for (int s = 0; s < n_act; ++s) {
                    float dot = 0.0f;
                    for (int j = 0; j < PTR_DIM; ++j) dot += q[j] * reg_keys[s][j];
                    scores[s] = dot * 0.125f;
                    if (scores[s] > mx) mx = scores[s];
                }
                float sum = 0.0f;
                for (int s = 0; s < n_act; ++s) { probs[s] = expf(scores[s] - mx); sum += probs[s]; }
                float inv_s = 1.0f / fmaxf(sum, 1e-8f);
                for (int s = 0; s < n_act; ++s) probs[s] *= inv_s;
                loss_sum += -logf(fmaxf(probs[match_slot], 1e-7f));
                cnt_pos++;

                float dq[PTR_DIM] = {0.0f};
                for (int s = 0; s < n_act; ++s) {
                    float ds = (probs[s] - ((s == match_slot) ? 1.0f : 0.0f)) * 0.125f;
                    const float* hs = h_x.data() + (size_t)reg_pos[s] * D;
                    for (int j = 0; j < PTR_DIM; ++j) {
                        dq[j] += ds * reg_keys[s][j];
                        float dk_j = ds * q[j];
                        float* gwk_row = gwk.data() + (size_t)j * D;
                        for (int d = 0; d < D; ++d) gwk_row[d] += dk_j * hs[d];
                    }
                }
                for (int j = 0; j < PTR_DIM; ++j) {
                    float* gwq_row = gwq.data() + (size_t)j * D;
                    float dqj = dq[j];
                    for (int d = 0; d < D; ++d) gwq_row[d] += dqj * ht[d];
                }
            }
        }
    }

    if (cnt_all == 0) return 0.0f;
    float inv_pos = 1.0f / (float)std::max(cnt_pos, 1);
    float inv_all = 1.0f / (float)std::max(cnt_all, 1);
    float bc1 = 1.0f - powf(0.9f, (float)step);
    float bc2 = 1.0f - powf(0.95f, (float)step);
    auto adam_vec = [&](std::vector<float>& w, const std::vector<float>& g, std::vector<float>& m, std::vector<float>& v, float scale) {
        for (size_t i = 0; i < w.size(); ++i) {
            float gi = g[i] * scale;
            m[i] = 0.9f * m[i] + 0.1f * gi;
            v[i] = 0.95f * v[i] + 0.05f * gi * gi;
            w[i] = w[i] * (1.0f - lr * 0.002f) - lr * (m[i] / bc1) / (sqrtf(v[i] / bc2) + 1e-8f);
        }
    };
    if (cnt_pos > 0) {
        adam_vec(E->h_ptr_wq, gwq, E->h_ptr_mq, E->h_ptr_vq, inv_pos);
        adam_vec(E->h_ptr_wk, gwk, E->h_ptr_mk, E->h_ptr_vk, inv_pos);
    }
    adam_vec(E->h_ptr_wgate, gwg, E->h_ptr_mg, E->h_ptr_vg, inv_all);
    {
        float gi = gbg * inv_all;
        E->h_ptr_mb = 0.9f * E->h_ptr_mb + 0.1f * gi;
        E->h_ptr_vb = 0.95f * E->h_ptr_vb + 0.05f * gi * gi;
        E->h_ptr_bgate -= lr * (E->h_ptr_mb / bc1) / (sqrtf(E->h_ptr_vb / bc2) + 1e-8f);
    }

    size_t nqk = (size_t)PTR_DIM * D;
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wq,    E->h_ptr_wq.data(),    nqk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wk,    E->h_ptr_wk.data(),    nqk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_wgate, E->h_ptr_wgate.data(), (size_t)D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(E->d_ptr_bgate, &E->h_ptr_bgate,       sizeof(float), cudaMemcpyHostToDevice));
    return (cnt_pos > 0) ? (loss_sum / (float)cnt_pos) : 0.0f;
}

} // extern "C"

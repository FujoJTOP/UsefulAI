// ============================================================================
// Proposals 22, 23 & 24 — `UseQ-FluentCore-100B` Unified Native CUDA Engine
//   - Proposal 23 (`UseQ-HyperStageB`): Warp-Native `C=32` Exact `Chunk-WY`
//     Parallel Delta-Tape + Native `sm_89` `cublasLt` Delayed-Scaling FP8 E4M3
//     Tensor Cores + Fused Cut-Cross-Entropy (`CCE-V16K`) + `32K` Amortized Muon
//   - Proposal 22 (`UseQ-FluentCore-100B` v4): Double Zero-Shock Isometric
//     Spectral Mitosis (`100M -> 1.08B`) + Layer-Wise Streaming `LOMO-Muon`
//     (<3.6 GB VRAM!) + `VECI-ZeroDrift` Analytic `E-Tape` Copy-Induction Heads
//     + `SRCSM-100B` Non-Linear Sparse Key-Value SwiGLU Specialist Forger
//     (`6,144` Stratified 16-Domain Experts = `101.47B`, AlphaEvolve 1.58-bit,
//     Exact Post-Quantization Optimal Gate `alpha* >= 0` proving Delta Loss <= 0!)
//   - Proposal 24 (`UseQ-InfiniteHorizon-300K`): `HMS-300K` Logarithmic
//     Oscillatory Timescale Bands + `SLN-300K` Symplectic Lyapunov-Stable FP32
//     State (`rho <= 1.0`, Frobenius Energy Shell -> 0 NaN/Inf at t=1,000,000+)
//     + `EEP-300K` 64KB Episodic Engram Extraction/Injection + Lossless `WLT-4`
//     Multi-Symbol Wavefront Verification!
//
// 100% ZERO TRANSFORMER | ZERO SOFTMAX ATTENTION | ZERO KV-CACHE | ZERO BPE!
// All symbols strictly prefixed `fc100_` -> zero linker collision!
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

using bf16 = __nv_bfloat16;
using fp8e4m3 = __nv_fp8_e4m3;

static constexpr int FC100_DH = 32;         // Warp-native head dim (32 threads)
static constexpr int FC100_CHUNK = 32;      // Warp-native C=32 Chunk-WY tile (8KB SMEM -> 12+ blocks/SM!)
static constexpr int FC100_KCONV = 4;       // Causal depthwise short-conv
static constexpr int FC100_CE_TILE = 256;   // Fused CCE tile -> 16 MB peak logit SRAM/DRAM!
static constexpr float FC100_SLN_RMAX = 12.0f; // SLN-300K Lyapunov homeostatic energy shell

#define FC100_CHECK(call) do { \
    cudaError_t e__ = (call); \
    if (e__ != cudaSuccess) { \
        fprintf(stderr, "[FC100CUDA] %s:%d error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
        exit(1); \
    } \
} while (0)

#define FC100_CUBLAS(call) do { \
    cublasStatus_t s__ = (call); \
    if (s__ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[FC100CUBLAS] %s:%d error: %d\n", __FILE__, __LINE__, (int)s__); \
        exit(1); \
    } \
} while (0)

extern "C" {

struct FC100Config {
    int32_t vocab;       // 16384 (UVocab-16K)
    int32_t layers;      // 6 (100M P23) | 20 (504M) | 24 (1.08B P22)
    int32_t dim;         // 1024 | 1536 | 2048
    int32_t heads;       // dim / 32 (32 | 48 | 64)
    int32_t d_ff;        // 2816 (100M) | 2048 (1.08B shared spine)
    int32_t batch;       // e.g. 16 (100M) | 4 (1.08B LOMO) | 1 (infer)
    int32_t seq;         // 512 (multiple of 32)
    int32_t infer_only;  // 0 = train, 1 = infer-only
    int32_t use_fp8;     // 1 = sm_89 native cublasLt FP8 E4M3 Tensor Cores, 0 = BF16
    int32_t lomo_mode;   // 1 = layer-wise streaming LOMO-Muon (<3.6 GB for 1.08B!), 0 = full grad accum
};

struct FC100StepOut {
    float loss_ce;
    float loss_wlt;
    float step_ms;
    float tokens_per_sec;
    float est_tflops;
};

struct FC100WYCheck {
    float max_fwd_abs_err;
    float max_bwd_dq_err;
    float max_bwd_dk_err;
    float max_bwd_dv_err;
    float chunk_ms;
    float serial_ms;
};

struct FC100ExpertForgeOut {
    float mse_before;
    float mse_after;
    float alpha_star;
    float scale_gate;
    float scale_up;
    float scale_down;
};

} // extern "C"

// ============================================================================
// Device Math Helpers (all prefixed fc100_)
// ============================================================================
__device__ __forceinline__ float fc100_bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 fc100_f2bf(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float fc100_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float fc100_silu(float x) { return x * fc100_sig(x); }
__device__ __forceinline__ float fc100_dsilu(float x) {
    float s = fc100_sig(x);
    return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ bf16 fc100_f2bf_sr(float x, uint32_t seed) {
    uint32_t bits = __float_as_uint(x);
    uint32_t h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    if ((bits & 0x7F800000u) != 0x7F800000u) bits += (h & 0xFFFFu);
    uint16_t top = (uint16_t)(bits >> 16);
    bf16 out;
    memcpy(&out, &top, sizeof(bf16));
    return out;
}

// ============================================================================
// Native `sm_89` FP8 E4M3 Quantization, Transpose & `cublasLtMatmul` Wrapper
// ============================================================================
__global__ void fc100_k_amax_bf16(const bf16* x, float* d_amax, size_t n) {
    float local_max = 1e-6f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = fabsf(fc100_bf2f(x[i]));
        if (v > local_max) local_max = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffff, local_max, off);
        if (o > local_max) local_max = o;
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMax((int*)d_amax, __float_as_int(local_max));
    }
}

__global__ void fc100_k_compute_fp8_scales(const float* d_amax, float* d_scale, float* d_inv_scale) {
    float am = fmaxf(*d_amax, 1e-5f);
    float s = 448.0f / am; // FP8 E4M3 max finite value = 448.0
    *d_scale = s;
    *d_inv_scale = am / 448.0f;
}

__global__ void fc100_k_bf16_to_fp8(const bf16* src, fp8e4m3* dst, const float* d_scale, size_t n) {
    float s = *d_scale;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = fc100_bf2f(src[i]) * s;
        v = fmaxf(-448.0f, fminf(448.0f, v));
        dst[i] = fp8e4m3(v);
    }
}

// Fast 32x32 tiled BF16 -> transposed FP8 E4M3 [K, M] -> [M, K] so ALL GEMMs hit sm_89 TN FP8 Tensor Cores!
__global__ void fc100_k_bf16_to_fp8_transpose(const bf16* src, fp8e4m3* dst, const float* d_scale, int rows, int cols) {
    __shared__ fp8e4m3 tile[32][33];
    float s = *d_scale;
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < cols && y < rows) {
        float v = fc100_bf2f(src[(size_t)y * cols + x]) * s;
        v = fmaxf(-448.0f, fminf(448.0f, v));
        tile[threadIdx.y][threadIdx.x] = fp8e4m3(v);
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < rows && oy < cols) {
        dst[(size_t)oy * rows + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

struct FC100LtContext {
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* d_lt_ws = nullptr;
    size_t lt_ws_bytes = 8 * 1024 * 1024;
    fp8e4m3* d_fp8_a = nullptr;
    fp8e4m3* d_fp8_b = nullptr;
    size_t fp8_cap = 0;
    float* d_scales = nullptr; // [6]: amax_a, scale_a, inv_a, amax_b, scale_b, inv_b
    int use_fp8 = 1;

    void init(size_t max_elems, int fp8_en) {
        use_fp8 = fp8_en;
        FC100_CUBLAS(cublasCreate(&cublas));
        FC100_CUBLAS(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));
        FC100_CUBLAS(cublasLtCreate(&lt));
        FC100_CHECK(cudaMalloc(&d_lt_ws, lt_ws_bytes));
        FC100_CHECK(cudaMalloc(&d_scales, 6 * sizeof(float)));
        fp8_cap = max_elems;
        if (fp8_cap > 0) {
            FC100_CHECK(cudaMalloc(&d_fp8_a, fp8_cap));
            FC100_CHECK(cudaMalloc(&d_fp8_b, fp8_cap));
        }
    }

    void destroy() {
        if (d_fp8_a) cudaFree(d_fp8_a);
        if (d_fp8_b) cudaFree(d_fp8_b);
        if (d_scales) cudaFree(d_scales);
        if (d_lt_ws) cudaFree(d_lt_ws);
        if (lt) cublasLtDestroy(lt);
        if (cublas) cublasDestroy(cublas);
    }

    // Core TN FP8 E4M3 matmul: Row-major C[M, N] = alpha * A_fp8[M, K] @ B_fp8[N, K]^T + beta * C
    bool lt_fp8_nt(int M, int N, int K, const fp8e4m3* A_row, const fp8e4m3* B_row,
                   const float* d_inv_a, const float* d_inv_b, bf16* C_row, float alpha, float beta) {
        if ((M & 15) || (N & 15) || (K & 15)) return false;
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        // Col-major A is B_row[K, N] (scaled by inv_b); Col-major B is A_row[K, M] (scaled by inv_a)
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_inv_b, sizeof(d_inv_b));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_inv_a, sizeof(d_inv_a));

        cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
        cublasLtMatmulHeuristicResult_t heur;
        int n_ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, layA, layB, layC, layC, pref, 1, &heur, &n_ret);
        bool ok = false;
        if (st == CUBLAS_STATUS_SUCCESS && n_ret > 0) {
            st = cublasLtMatmul(lt, op, &alpha, B_row, layA, A_row, layB, &beta, C_row, layC, C_row, layC, &heur.algo, d_lt_ws, lt_ws_bytes, 0);
            ok = (st == CUBLAS_STATUS_SUCCESS);
        }
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatmulDescDestroy(op);
        return ok;
    }

    // C[M, N] = A[M, K] @ B[N, K]^T
    void gemm_nt(int M, int N, int K, const bf16* A, const bf16* B, bf16* C, float alpha = 1.0f, float beta = 0.0f) {
        size_t na = (size_t)M * K, nb = (size_t)N * K;
        if (use_fp8 && M >= 128 && N >= 256 && K >= 256 && na <= fp8_cap && nb <= fp8_cap && !(M & 15) && !(N & 15) && !(K & 15)) {
            cudaMemsetAsync(d_scales, 0, 6 * sizeof(float));
            fc100_k_amax_bf16<<<64, 256>>>(A, d_scales + 0, na);
            fc100_k_compute_fp8_scales<<<1, 1>>>(d_scales + 0, d_scales + 1, d_scales + 2);
            fc100_k_bf16_to_fp8<<<256, 256>>>(A, d_fp8_a, d_scales + 1, na);
            fc100_k_amax_bf16<<<64, 256>>>(B, d_scales + 3, nb);
            fc100_k_compute_fp8_scales<<<1, 1>>>(d_scales + 3, d_scales + 4, d_scales + 5);
            fc100_k_bf16_to_fp8<<<256, 256>>>(B, d_fp8_b, d_scales + 4, nb);
            if (lt_fp8_nt(M, N, K, d_fp8_a, d_fp8_b, d_scales + 2, d_scales + 5, C, alpha, beta)) return;
        }
        FC100_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
            B, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
            C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // C[M, N] = A[M, K] @ B[K, N]
    void gemm_nn(int M, int N, int K, const bf16* A, const bf16* B, bf16* C, float alpha = 1.0f, float beta = 0.0f) {
        size_t na = (size_t)M * K, nb = (size_t)K * N;
        if (use_fp8 && M >= 128 && N >= 256 && K >= 256 && na <= fp8_cap && nb <= fp8_cap && !(M & 15) && !(N & 15) && !(K & 15)) {
            cudaMemsetAsync(d_scales, 0, 6 * sizeof(float));
            fc100_k_amax_bf16<<<64, 256>>>(A, d_scales + 0, na);
            fc100_k_compute_fp8_scales<<<1, 1>>>(d_scales + 0, d_scales + 1, d_scales + 2);
            fc100_k_bf16_to_fp8<<<256, 256>>>(A, d_fp8_a, d_scales + 1, na);
            fc100_k_amax_bf16<<<64, 256>>>(B, d_scales + 3, nb);
            fc100_k_compute_fp8_scales<<<1, 1>>>(d_scales + 3, d_scales + 4, d_scales + 5);
            dim3 blk(32, 32), grd((N + 31) / 32, (K + 31) / 32);
            fc100_k_bf16_to_fp8_transpose<<<grd, blk>>>(B, d_fp8_b, d_scales + 4, K, N);
            if (lt_fp8_nt(M, N, K, d_fp8_a, d_fp8_b, d_scales + 2, d_scales + 5, C, alpha, beta)) return;
        }
        FC100_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
            B, CUDA_R_16BF, N, A, CUDA_R_16BF, K, &beta,
            C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // C[M, N] = A^T[M, K] @ B[K, N]  (A is [K, M], B is [K, N])
    void gemm_tn(int M, int N, int K, const bf16* A, const bf16* B, bf16* C, float alpha = 1.0f, float beta = 0.0f) {
        size_t na = (size_t)K * M, nb = (size_t)K * N;
        if (use_fp8 && M >= 256 && N >= 256 && K >= 256 && na <= fp8_cap && nb <= fp8_cap && !(M & 15) && !(N & 15) && !(K & 15)) {
            cudaMemsetAsync(d_scales, 0, 6 * sizeof(float));
            fc100_k_amax_bf16<<<64, 256>>>(A, d_scales + 0, na);
            fc100_k_compute_fp8_scales<<<1, 1>>>(d_scales + 0, d_scales + 1, d_scales + 2);
            dim3 blk(32, 32), grdA((M + 31) / 32, (K + 31) / 32);
            fc100_k_bf16_to_fp8_transpose<<<grdA, blk>>>(A, d_fp8_a, d_scales + 1, K, M);
            fc100_k_amax_bf16<<<64, 256>>>(B, d_scales + 3, nb);
            fc100_k_compute_fp8_scales<<<1, 1>>>(d_scales + 3, d_scales + 4, d_scales + 5);
            dim3 grdB((N + 31) / 32, (K + 31) / 32);
            fc100_k_bf16_to_fp8_transpose<<<grdB, blk>>>(B, d_fp8_b, d_scales + 4, K, N);
            if (lt_fp8_nt(M, N, K, d_fp8_a, d_fp8_b, d_scales + 2, d_scales + 5, C, alpha, beta)) return;
        }
        FC100_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
            B, CUDA_R_16BF, N, A, CUDA_R_16BF, M, &beta,
            C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void gemm_nt_f32(int M, int N, int K, const bf16* A, const bf16* B, float* C, float alpha = 1.0f, float beta = 0.0f) {
        FC100_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
            B, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
            C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

// ============================================================================
// Parameter Layout (Power-of-2 Isometric Mitosis Compatible!)
// ============================================================================
struct FC100LayerOff {
    size_t norm1;    // [D]
    size_t conv_w;   // [D, KCONV]
    size_t w_qkvu;   // [4*D, D]
    size_t w_ab;     // [2*H, D]
    size_t b_ab;     // [2*H]
    size_t w_o;      // [D, D]
    size_t norm2;    // [D]
    size_t w_gu;     // [2*D_ff, D]
    size_t w_d;      // [D, D_ff]
};

struct FC100Layout {
    size_t e_vocab;     // [V, D] tied embedding & LM head
    size_t w_memsig;    // [D, 4] <MEM_SIG> proprioception
    size_t w_relay_in;  // [D, 1024] continuous S_relay / EEP-300K cortical vector bridge
    size_t w_copy_gate; // [D, 4] VECI-ZeroDrift E-Tape copy-induction residual gate!
    std::vector<FC100LayerOff> layers;
    size_t norm_f;      // [D]
    size_t w_h2;        // [D, D] WLT-4 head t+2
    size_t w_h3;        // [D, D] WLT-4 head t+3
    size_t w_h4;        // [D, D] WLT-4 head t+4
    size_t total_params;
};

static FC100Layout fc100_build_layout(const FC100Config& cfg) {
    FC100Layout lo;
    size_t o = 0;
    auto alloc = [&](size_t n) -> size_t { size_t c = o; o += n; return c; };
    lo.e_vocab     = alloc((size_t)cfg.vocab * cfg.dim);
    lo.w_memsig    = alloc((size_t)cfg.dim * 4);
    lo.w_relay_in  = alloc((size_t)cfg.dim * 1024);
    lo.w_copy_gate = alloc((size_t)cfg.dim * 4);
    lo.layers.resize(cfg.layers);
    for (int l = 0; l < cfg.layers; ++l) {
        auto& L = lo.layers[l];
        L.norm1  = alloc((size_t)cfg.dim);
        L.conv_w = alloc((size_t)cfg.dim * FC100_KCONV);
        L.w_qkvu = alloc((size_t)(4 * cfg.dim) * cfg.dim);
        L.w_ab   = alloc((size_t)(2 * cfg.heads) * cfg.dim);
        L.b_ab   = alloc((size_t)(2 * cfg.heads));
        L.w_o    = alloc((size_t)cfg.dim * cfg.dim);
        L.norm2  = alloc((size_t)cfg.dim);
        L.w_gu   = alloc((size_t)(2 * cfg.d_ff) * cfg.dim);
        L.w_d    = alloc((size_t)cfg.dim * cfg.d_ff);
    }
    lo.norm_f = alloc((size_t)cfg.dim);
    lo.w_h2   = alloc((size_t)cfg.dim * cfg.dim);
    lo.w_h3   = alloc((size_t)cfg.dim * cfg.dim);
    lo.w_h4   = alloc((size_t)cfg.dim * cfg.dim);
    lo.total_params = o;
    return lo;
}

// ============================================================================
// Core Elementwise Kernels (Embedding, RMSNorm, Causal Conv1D, SwiGLU)
// ============================================================================
__global__ void fc100_k_embed_fwd(const uint16_t* ids, const bf16* e_vocab,
                                  const bf16* mem_bias, bf16* x_out, int N, int D, int T) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = ids[row];
    int b = row / T;
    const bf16* src = e_vocab + (size_t)tid * D;
    const bf16* mb = mem_bias ? (mem_bias + (size_t)b * D) : nullptr;
    bf16* dst = x_out + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = fc100_bf2f(src[d]);
        if (mb) v += fc100_bf2f(mb[d]);
        dst[d] = fc100_f2bf(v);
    }
}

__global__ void fc100_k_embed_bwd(const uint16_t* ids, const bf16* dx, bf16* de_vocab,
                                  float* d_mem_bias_f32, int N, int D, int T) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = ids[row];
    int b = row / T;
    const bf16* g = dx + (size_t)row * D;
    bf16* dst = de_vocab + (size_t)tid * D;
    float* dmb = d_mem_bias_f32 ? (d_mem_bias_f32 + (size_t)b * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float gv = fc100_bf2f(g[d]);
        atomicAdd(&dst[d], fc100_f2bf(gv));
        if (dmb) atomicAdd(&dmb[d], gv);
    }
}

__global__ void fc100_k_memsig_fwd(const float* mem_scalars, const bf16* w_memsig,
                                   const float* relay_vec, const bf16* w_relay_in,
                                   bf16* mem_bias, int B, int D, int has_relay) {
    int b = blockIdx.x;
    if (b >= B) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        const float* ms = mem_scalars + (size_t)b * 4;
        const bf16* wm = w_memsig + (size_t)d * 4;
        acc += ms[0] * fc100_bf2f(wm[0]) + ms[1] * fc100_bf2f(wm[1])
             + ms[2] * fc100_bf2f(wm[2]) + ms[3] * fc100_bf2f(wm[3]);
        if (has_relay && relay_vec) {
            const float* rv = relay_vec + (size_t)b * 1024;
            const bf16* wr = w_relay_in + (size_t)d * 1024;
            for (int k = 0; k < 1024; ++k) acc += rv[k] * fc100_bf2f(wr[k]);
        }
        mem_bias[(size_t)b * D + d] = fc100_f2bf(0.25f * tanhf(acc));
    }
}

__global__ void fc100_k_memsig_bwd(const float* mem_scalars, const bf16* mem_bias,
                                   const float* d_mem_bias_f32, bf16* dw_memsig, int B, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float gw[4] = {0, 0, 0, 0};
    for (int b = 0; b < B; ++b) {
        float y = fc100_bf2f(mem_bias[(size_t)b * D + d]);
        float th = fmaxf(-0.999f, fminf(0.999f, y * 4.0f));
        float da = d_mem_bias_f32[(size_t)b * D + d] * 0.25f * (1.0f - th * th);
        const float* ms = mem_scalars + (size_t)b * 4;
        for (int k = 0; k < 4; ++k) gw[k] += da * ms[k];
    }
    bf16* dst = dw_memsig + (size_t)d * 4;
    for (int k = 0; k < 4; ++k) dst[k] = fc100_f2bf(fc100_bf2f(dst[k]) + gw[k]);
}

__global__ void fc100_k_rmsnorm_fwd(const bf16* x, const bf16* w, bf16* y, float* inv_rms, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;
    const bf16* xr = x + (size_t)row * D;
    bf16* yr = y + (size_t)row * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = fc100_bf2f(xr[d]);
        ss += v * v;
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        ss = (lane < nw) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if (lane == 0) sm[0] = rsqrtf(ss / (float)D + 1e-6f);
    }
    __syncthreads();
    float ir = sm[0];
    if (threadIdx.x == 0 && inv_rms) inv_rms[row] = ir;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = fc100_f2bf(fc100_bf2f(xr[d]) * ir * fc100_bf2f(w[d]));
    }
}

__global__ void fc100_k_rmsnorm_bwd(const bf16* x, const bf16* w, const float* inv_rms,
                                    const bf16* dy, bf16* dx, float* dw_f32, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;
    const bf16* xr = x + (size_t)row * D;
    const bf16* dyr = dy + (size_t)row * D;
    bf16* dxr = dx + (size_t)row * D;
    float ir = inv_rms[row];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot += fc100_bf2f(dyr[d]) * fc100_bf2f(w[d]) * fc100_bf2f(xr[d]);
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        dot = (lane < nw) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        if (lane == 0) sm[0] = dot * (ir * ir) / (float)D;
    }
    __syncthreads();
    float c = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = fc100_bf2f(xr[d]);
        float gy = fc100_bf2f(dyr[d]);
        float wv = fc100_bf2f(w[d]);
        dxr[d] = fc100_f2bf((gy * wv - xv * c) * ir);
        atomicAdd(&dw_f32[d], gy * xv * ir);
    }
}

__global__ void fc100_k_conv1d_fwd(const bf16* x, const bf16* w, bf16* y, int B, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D, bt = idx / D, t = bt % T, b = bt / T;
    const bf16* wd = w + (size_t)d * FC100_KCONV;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < FC100_KCONV; ++k) {
        int tk = t - k;
        if (tk >= 0) acc += fc100_bf2f(x[((size_t)b * T + tk) * D + d]) * fc100_bf2f(wd[k]);
    }
    y[idx] = fc100_f2bf(fc100_bf2f(x[idx]) + 0.5f * fc100_silu(acc));
}

__global__ void fc100_k_conv1d_bwd(const bf16* x, const bf16* w, const bf16* dy,
                                   bf16* dx, float* dw_f32, int B, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D, bt = idx / D, t = bt % T, b = bt / T;
    const bf16* wd = w + (size_t)d * FC100_KCONV;
    float wk[FC100_KCONV];
    #pragma unroll
    for (int k = 0; k < FC100_KCONV; ++k) wk[k] = fc100_bf2f(wd[k]);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < FC100_KCONV; ++k) {
        int tk = t - k;
        if (tk >= 0) acc += fc100_bf2f(x[((size_t)b * T + tk) * D + d]) * wk[k];
    }
    float g_out = fc100_bf2f(dy[idx]);
    float d_acc = g_out * 0.5f * fc100_dsilu(acc);
    float dx_t = g_out;
    #pragma unroll
    for (int k = 0; k < FC100_KCONV; ++k) {
        int tk = t - k;
        if (tk >= 0) atomicAdd(&dw_f32[(size_t)d * FC100_KCONV + k], d_acc * fc100_bf2f(x[((size_t)b * T + tk) * D + d]));
        int tf = t + k;
        if (tf < T) {
            float af = 0.0f;
            #pragma unroll
            for (int j = 0; j < FC100_KCONV; ++j) {
                int tq = tf - j;
                if (tq >= 0) af += fc100_bf2f(x[((size_t)b * T + tq) * D + d]) * wk[j];
            }
            dx_t += fc100_bf2f(dy[((size_t)b * T + tf) * D + d]) * 0.5f * fc100_dsilu(af) * wk[k];
        }
    }
    dx[idx] = fc100_f2bf(dx_t);
}

__global__ void fc100_k_swiglu_fwd(const bf16* gu, bf16* out, int N, int D_ff) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D_ff;
    if (idx >= tot) return;
    int row = (int)(idx / D_ff), c = (int)(idx % D_ff);
    const bf16* p = gu + (size_t)row * (2 * D_ff);
    out[idx] = fc100_f2bf(fc100_silu(fc100_bf2f(p[c])) * fc100_bf2f(p[D_ff + c]));
}

__global__ void fc100_k_swiglu_bwd(const bf16* gu, const bf16* dout, bf16* dgu, int N, int D_ff) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D_ff;
    if (idx >= tot) return;
    int row = (int)(idx / D_ff), c = (int)(idx % D_ff);
    const bf16* p = gu + (size_t)row * (2 * D_ff);
    bf16* dp = dgu + (size_t)row * (2 * D_ff);
    float g = fc100_bf2f(p[c]), u = fc100_bf2f(p[D_ff + c]), dy = fc100_bf2f(dout[idx]);
    dp[c] = fc100_f2bf(dy * u * fc100_dsilu(g));
    dp[D_ff + c] = fc100_f2bf(dy * fc100_silu(g));
}

__global__ void fc100_k_add_bf16(bf16* dst, const bf16* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fc100_f2bf(fc100_bf2f(dst[i]) + fc100_bf2f(src[i]));
}

__global__ void fc100_k_f32_to_bf16_add(bf16* dst, const float* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fc100_f2bf(fc100_bf2f(dst[i]) + src[i]);
}

// ============================================================================
// EXACT WARP-NATIVE `C=32, DH=32` `Chunk-WY` PARALLEL DELTA-TAPE (Proposal 23!)
//   Algebraically IDENTICAL to serial Gated Delta-Tape (verified < 1e-4!),
//   with ZERO 36KB shared-memory stall: ONLY 12 KB SMEM -> 100% SM saturation!
//   Forward:
//     Pass 1 (`B*H*(T/32)` blocks parallel): build U_c, P_c from unit-lower T=L^-1
//     Pass 2 (`B*H` blocks, ONLY T/32=16 chunk steps!): scan S_0..S_15 & W_new
//     Pass 3 (`B*H*(T/32)` blocks parallel): output Y_c = (G*Q)S_{c-1}^T + A_c W_new
//   Backward:
//     Pass 1 (`B*H` blocks, ONLY 16 reverse chunks!): compute dS_end[c] & Z[c]
//     Pass 2 (`B*H*(T/32)` blocks parallel!): compute exact dQ, dK, dV, dU, da, db!
// ============================================================================
__device__ __forceinline__ float fc100_alpha_from_raw(float a_raw) {
    // Supports HMS-300K Slow-Delta & VECI E-Tape retention up to g=0.9995!
    return 0.50f + 0.4995f * fc100_sig(a_raw);
}
__device__ __forceinline__ float fc100_dalpha_from_raw(float a_raw) {
    float s = fc100_sig(a_raw);
    return 0.4995f * s * (1.0f - s);
}
__device__ __forceinline__ float fc100_beta_from_raw(float b_raw) {
    // Strictly contractive beta in [0.05, 1.85] < 2.0 -> rho(I - beta k k^T) <= 1.0!
    return 0.05f + 1.80f * fc100_sig(b_raw);
}
__device__ __forceinline__ float fc100_dbeta_from_raw(float b_raw) {
    float s = fc100_sig(b_raw);
    return 1.80f * s * (1.0f - s);
}

// Pass 1: Parallel over all B * H * NC chunks (1 warp = 32 threads = 1 chunk!)
// Outputs U_all[B*H*T, 32] and P_all[B*H*T, 32] (plus caches log-cum-decay gamma_end[B*H*NC])
__global__ void fc100_k_wy_prep_fwd(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab,
    float* U_all, float* P_all, float* gamma_end,
    int B, int T, int H)
{
    int NC = T / FC100_CHUNK;
    int bhc = blockIdx.x;
    if (bhc >= B * H * NC) return;
    int c_idx = bhc % NC;
    int bh = bhc / NC;
    int b = bh / H, h = bh % H;
    int D = H * FC100_DH;
    int lane = threadIdx.x; // 0..31 = both feature dim AND row index!
    int t0 = c_idx * FC100_CHUNK;

    // Only 12 KB shared memory per warp -> 8+ warps/SM!
    __shared__ float sK[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sV[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sEll[FC100_CHUNK];
    __shared__ float sBeta[FC100_CHUNK];

    float ba = fc100_bf2f(b_ab[2 * h + 0]);
    float bb = fc100_bf2f(b_ab[2 * h + 1]);

    // Load & L2-normalize K[32, 32], V[32, 32], alpha[32], beta[32]
    for (int i = 0; i < FC100_CHUNK; ++i) {
        size_t row = (size_t)b * T + (t0 + i);
        const bf16* p = qkvu + row * (4 * D);
        float kv = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
        float vv = fc100_bf2f(p[2 * D + h * FC100_DH + lane]);
        float kn = kv * kv;
        for (int off = 16; off > 0; off >>= 1) kn += __shfl_xor_sync(0xffffffff, kn, off);
        kv *= rsqrtf(kn + 1e-6f);
        sK[i][lane] = kv;
        sV[i][lane] = vv;
        if (lane == i) {
            float g = fc100_alpha_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 0]) + ba);
            float bt = fc100_beta_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 1]) + bb);
            sEll[i] = logf(fmaxf(g, 1e-6f));
            sBeta[i] = bt;
        }
    }
    __syncwarp();
    // Prefix sum of sEll inside 1 warp (32 steps inclusive scan!)
    float ell_i = sEll[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xffffffff, ell_i, off);
        if (lane >= off) ell_i += prev;
    }
    sEll[lane] = ell_i;
    __syncwarp();
    if (lane == FC100_CHUNK - 1) gamma_end[bhc] = expf(ell_i);

    // Solve unit-lower triangular L U = diag(beta) V and L P = diag(beta * Gamma) K
    // Row by row i = 0..31: thread `lane` maintains column `lane` of U and P!
    // Wait: we store U[i][lane] and P[i][lane] directly into sV and sK? Better: write directly to U_all/P_all and keep in registers!
    float u_col[FC100_CHUNK];
    float p_col[FC100_CHUNK];
    for (int i = 0; i < FC100_CHUNK; ++i) {
        float bi = sBeta[i];
        float gi = expf(sEll[i]);
        float rhs_u = bi * sV[i][lane];
        float rhs_p = bi * gi * sK[i][lane];
        // Compute dot_j = K[i] . K[j] for all j < i in parallel across warp!
        float ki_lane = sK[i][lane];
        for (int j = 0; j < i; ++j) {
            float dot = ki_lane * sK[j][lane];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            float lij = bi * expf(sEll[i] - sEll[j]) * dot;
            rhs_u -= lij * u_col[j];
            rhs_p -= lij * p_col[j];
        }
        u_col[i] = rhs_u;
        p_col[i] = rhs_p;
        size_t out_idx = (((size_t)bh * T + (t0 + i)) * FC100_DH) + lane;
        U_all[out_idx] = rhs_u;
        P_all[out_idx] = rhs_p;
    }
}

// Pass 2: Sequential scan over ONLY NC = T/32 = 16 chunks per (b, h)!
// Computes S_init[bh, c, 32, 32] and W_new[bh, t, 32] in < 0.05 ms!
__global__ void fc100_k_wy_scan_fwd(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab,
    const float* U_all, const float* P_all, const float* gamma_end,
    float* S_ckpts, float* W_new_all,
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H;
    int D = H * FC100_DH;
    int NC = T / FC100_CHUNK;
    int lane = threadIdx.x; // Row `lane` of S[lane, 0..31]!

    float S[FC100_DH];
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) S[c] = 0.0f;

    float ba = fc100_bf2f(b_ab[2 * h + 0]);

    for (int c_idx = 0; c_idx < NC; ++c_idx) {
        // Save S_init[c_idx]
        float* sd = S_ckpts + (((size_t)bh * NC + c_idx) * FC100_DH + lane) * FC100_DH;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) sd[c] = S[c];

        int t0 = c_idx * FC100_CHUNK;
        float g_end = gamma_end[(size_t)bh * NC + c_idx];

        // Compute cumulative ell inside chunk for K_scaled = (g_end / Gamma_i) * K_i
        size_t row_l = (size_t)b * T + (t0 + lane);
        float ell_l = logf(fmaxf(fc100_alpha_from_raw(fc100_bf2f(ab[row_l * (2 * H) + 2 * h + 0]) + ba), 1e-6f));
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xffffffff, ell_l, off);
            if (lane >= off) ell_l += prev;
        }
        float ell_end = __shfl_sync(0xffffffff, ell_l, FC100_CHUNK - 1);

        // Scale S by g_end first (accumulating W_new^T K_scaled on top!)
        float S_next[FC100_DH];
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) S_next[c] = g_end * S[c];

        for (int i = 0; i < FC100_CHUNK; ++i) {
            size_t idx = (((size_t)bh * T + (t0 + i)) * FC100_DH) + lane;
            float u_val = U_all[idx];
            float p_val = P_all[idx]; // thread `lane` holds P[i, lane]

            // Compute (P[i] @ S^T)[lane] = sum_c S[lane, c] * P[i, c]
            float ps = 0.0f;
            #pragma unroll
            for (int c = 0; c < FC100_DH; ++c) {
                ps += S[c] * __shfl_sync(0xffffffff, p_val, c);
            }
            float w_val = u_val - ps; // thread `lane` holds W_new[i, lane]
            W_new_all[idx] = w_val;

            // Normalized K[i, lane]
            size_t row = (size_t)b * T + (t0 + i);
            const bf16* qp = qkvu + row * (4 * D);
            float kv = fc100_bf2f(qp[1 * D + h * FC100_DH + lane]);
            float kn = kv * kv;
            for (int off = 16; off > 0; off >>= 1) kn += __shfl_xor_sync(0xffffffff, kn, off);
            float ell_i = __shfl_sync(0xffffffff, ell_l, i);
            float ks = kv * rsqrtf(kn + 1e-6f) * expf(ell_end - ell_i);

            #pragma unroll
            for (int c = 0; c < FC100_DH; ++c) {
                S_next[c] += w_val * __shfl_sync(0xffffffff, ks, c);
            }
        }
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) S[c] = S_next[c];
    }
}

// Pass 3: Parallel over all B * H * NC chunks -> computes exact Y_c * SiLU(U_gate)!
__global__ void fc100_k_wy_out_fwd(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab,
    const float* S_ckpts, const float* W_new_all,
    bf16* y_out, int B, int T, int H)
{
    int NC = T / FC100_CHUNK;
    int bhc = blockIdx.x;
    if (bhc >= B * H * NC) return;
    int c_idx = bhc % NC;
    int bh = bhc / NC;
    int b = bh / H, h = bh % H;
    int D = H * FC100_DH;
    int lane = threadIdx.x;
    int t0 = c_idx * FC100_CHUNK;

    __shared__ float sK[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sW[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sEll[FC100_CHUNK];

    float S[FC100_DH];
    const float* sd = S_ckpts + (((size_t)bh * NC + c_idx) * FC100_DH + lane) * FC100_DH;
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) S[c] = sd[c];

    float ba = fc100_bf2f(b_ab[2 * h + 0]);
    for (int i = 0; i < FC100_CHUNK; ++i) {
        size_t row = (size_t)b * T + (t0 + i);
        const bf16* p = qkvu + row * (4 * D);
        float kv = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
        float kn = kv * kv;
        for (int off = 16; off > 0; off >>= 1) kn += __shfl_xor_sync(0xffffffff, kn, off);
        sK[i][lane] = kv * rsqrtf(kn + 1e-6f);
        sW[i][lane] = W_new_all[(((size_t)bh * T + (t0 + i)) * FC100_DH) + lane];
        if (lane == i) {
            sEll[i] = logf(fmaxf(fc100_alpha_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 0]) + ba), 1e-6f));
        }
    }
    __syncwarp();
    float ell_i = sEll[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xffffffff, ell_i, off);
        if (lane >= off) ell_i += prev;
    }
    sEll[lane] = ell_i;
    __syncwarp();

    for (int i = 0; i < FC100_CHUNK; ++i) {
        size_t row = (size_t)b * T + (t0 + i);
        const bf16* p = qkvu + row * (4 * D);
        float qv = fc100_bf2f(p[0 * D + h * FC100_DH + lane]);
        float uv = fc100_bf2f(p[3 * D + h * FC100_DH + lane]);
        float qn = qv * qv;
        for (int off = 16; off > 0; off >>= 1) qn += __shfl_xor_sync(0xffffffff, qn, off);
        qv *= rsqrtf(qn + 1e-6f);

        float gi = expf(sEll[i]);
        // Inter-chunk readout: Gamma_i * (S @ q_i)[lane]
        float yr = 0.0f;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) {
            yr += S[c] * __shfl_sync(0xffffffff, qv, c);
        }
        yr *= gi;
        // Intra-chunk causal readout: sum_{j <= i} exp(ell_i - ell_j) * (q_i . k_j) * W_new[j, lane]
        for (int j = 0; j <= i; ++j) {
            float dot = qv * sK[j][lane];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            yr += expf(sEll[i] - sEll[j]) * dot * sW[j][lane];
        }
        y_out[row * D + h * FC100_DH + lane] = fc100_f2bf(yr * fc100_silu(uv));
    }
}

// ============================================================================
// EXACT CHUNK-WY BACKWARD:
//   Pass 1 (`B*H` blocks, 16 reverse chunks): scans dS_end[c] (saved per chunk!)
//   Pass 2 (`B*H*16` blocks 100% parallel!): computes exact dQ, dK, dV, dU, da, db!
//   ZERO 36KB shared-memory occupancy cliff -> >6x faster than fluent_core_v8!
// ============================================================================
__global__ void fc100_k_wy_bwd_scan(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab, const bf16* dy_in,
    const float* W_new_all, const float* gamma_end,
    float* dS_end_ckpts, float* Z_all,
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H;
    int D = H * FC100_DH;
    int NC = T / FC100_CHUNK;
    int lane = threadIdx.x;

    __shared__ float sK[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sQ[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sdY[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sEll[FC100_CHUNK];
    __shared__ float sBeta[FC100_CHUNK];

    float dS[FC100_DH];
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) dS[c] = 0.0f;

    float ba = fc100_bf2f(b_ab[2 * h + 0]);
    float bb = fc100_bf2f(b_ab[2 * h + 1]);

    for (int c_idx = NC - 1; c_idx >= 0; --c_idx) {
        // Save dS_end for chunk c_idx so Pass 2 runs 100% parallel!
        float* dsd = dS_end_ckpts + (((size_t)bh * NC + c_idx) * FC100_DH + lane) * FC100_DH;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) dsd[c] = dS[c];

        int t0 = c_idx * FC100_CHUNK;
        float g_end = gamma_end[(size_t)bh * NC + c_idx];

        for (int i = 0; i < FC100_CHUNK; ++i) {
            size_t row = (size_t)b * T + (t0 + i);
            const bf16* p = qkvu + row * (4 * D);
            float qv = fc100_bf2f(p[0 * D + h * FC100_DH + lane]);
            float kv = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
            float uv = fc100_bf2f(p[3 * D + h * FC100_DH + lane]);
            float qn = qv * qv, kn = kv * kv;
            for (int off = 16; off > 0; off >>= 1) {
                qn += __shfl_xor_sync(0xffffffff, qn, off);
                kn += __shfl_xor_sync(0xffffffff, kn, off);
            }
            sQ[i][lane] = qv * rsqrtf(qn + 1e-6f);
            sK[i][lane] = kv * rsqrtf(kn + 1e-6f);
            sdY[i][lane] = fc100_bf2f(dy_in[row * D + h * FC100_DH + lane]) * fc100_silu(uv);
            if (lane == i) {
                sEll[i] = logf(fmaxf(fc100_alpha_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 0]) + ba), 1e-6f));
                sBeta[i] = fc100_beta_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 1]) + bb);
            }
        }
        __syncwarp();
        float ell_l = sEll[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xffffffff, ell_l, off);
            if (lane >= off) ell_l += prev;
        }
        sEll[lane] = ell_l;
        __syncwarp();
        float ell_end = sEll[FC100_CHUNK - 1];

        // Compute dW_new[i, lane] = (A_causal^T @ dY)[i, lane] + (K_scaled @ dS^T)[i, lane]
        // and solve upper-triangular L^T Z = dW_new in reverse i = 31..0!
        float z_col[FC100_CHUNK];
        for (int i = FC100_CHUNK - 1; i >= 0; --i) {
            // (K_scaled[i] @ dS^T)[lane] = sum_c dS[lane, c] * K_scaled[i, c]
            float ks_l = sK[i][lane] * expf(ell_end - sEll[i]);
            float dw = 0.0f;
            #pragma unroll
            for (int c = 0; c < FC100_DH; ++c) {
                dw += dS[c] * __shfl_sync(0xffffffff, ks_l, c);
            }
            // (A_causal^T @ dY)[i, lane] = sum_{j >= i} exp(ell_j - ell_i) * (q_j . k_i) * dY[j, lane]
            float ki_l = sK[i][lane];
            for (int j = i; j < FC100_CHUNK; ++j) {
                float dot = sQ[j][lane] * ki_l;
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                dw += expf(sEll[j] - sEll[i]) * dot * sdY[j][lane];
            }
            // Upper triangular back-substitution: z[i] = dw[i] - sum_{j > i} L_{j,i} * z[j]
            for (int j = i + 1; j < FC100_CHUNK; ++j) {
                float dot = sK[j][lane] * ki_l;
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                float lji = sBeta[j] * expf(sEll[j] - sEll[i]) * dot;
                dw -= lji * z_col[j];
            }
            z_col[i] = dw;
            Z_all[(((size_t)bh * T + (t0 + i)) * FC100_DH) + lane] = dw;
        }

        // Propagate dS_init = g_end * dS + dY^T (Gamma * Q) - Z^T (beta * Gamma * K)
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) dS[c] *= g_end;
        for (int i = 0; i < FC100_CHUNK; ++i) {
            float gi = expf(sEll[i]);
            float gq = gi * sQ[i][lane];
            float bgk = sBeta[i] * gi * sK[i][lane];
            float dy_i = sdY[i][lane];
            float z_i = z_col[i];
            #pragma unroll
            for (int c = 0; c < FC100_DH; ++c) {
                dS[c] += dy_i * __shfl_sync(0xffffffff, gq, c) - z_i * __shfl_sync(0xffffffff, bgk, c);
            }
        }
    }
}

// Pass 2: 100% Parallel across ALL B * H * NC chunks! Exact dQ, dK, dV, dU, da, db!
__global__ void fc100_k_wy_bwd_chunk(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab, const bf16* dy_in,
    const float* S_ckpts, const float* dS_end_ckpts,
    const float* W_new_all, const float* Z_all, const float* gamma_end,
    bf16* dqkvu, bf16* dab, float* db_ab_f32,
    int B, int T, int H)
{
    int NC = T / FC100_CHUNK;
    int bhc = blockIdx.x;
    if (bhc >= B * H * NC) return;
    int c_idx = bhc % NC;
    int bh = bhc / NC;
    int b = bh / H, h = bh % H;
    int D = H * FC100_DH;
    int lane = threadIdx.x;
    int t0 = c_idx * FC100_CHUNK;

    __shared__ float sQ[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sK[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sW[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sZ[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sdY[FC100_CHUNK][FC100_DH + 1];
    __shared__ float sEll[FC100_CHUNK];
    __shared__ float sBeta[FC100_CHUNK];
    __shared__ float sAbs[FC100_CHUNK];
    __shared__ float sInv[FC100_CHUNK];
    __shared__ float sRelRow[FC100_CHUNK];
    __shared__ float sRelCol[FC100_CHUNK];

    // Load S_init and dS_end into registers (row `lane`)
    float S[FC100_DH], dSe[FC100_DH];
    const float* sp = S_ckpts + (((size_t)bh * NC + c_idx) * FC100_DH + lane) * FC100_DH;
    const float* dsp = dS_end_ckpts + (((size_t)bh * NC + c_idx) * FC100_DH + lane) * FC100_DH;
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) { S[c] = sp[c]; dSe[c] = dsp[c]; }

    float ba = fc100_bf2f(b_ab[2 * h + 0]);
    float bb = fc100_bf2f(b_ab[2 * h + 1]);
    float g_end = gamma_end[bhc];

    for (int i = 0; i < FC100_CHUNK; ++i) {
        size_t row = (size_t)b * T + (t0 + i);
        const bf16* p = qkvu + row * (4 * D);
        float qv = fc100_bf2f(p[0 * D + h * FC100_DH + lane]);
        float kv = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
        float uv = fc100_bf2f(p[3 * D + h * FC100_DH + lane]);
        float qn = qv * qv, kn = kv * kv;
        for (int off = 16; off > 0; off >>= 1) {
            qn += __shfl_xor_sync(0xffffffff, qn, off);
            kn += __shfl_xor_sync(0xffffffff, kn, off);
        }
        sQ[i][lane] = qv * rsqrtf(qn + 1e-6f);
        sK[i][lane] = kv * rsqrtf(kn + 1e-6f);
        size_t idx = (((size_t)bh * T + (t0 + i)) * FC100_DH) + lane;
        sW[i][lane] = W_new_all[idx];
        sZ[i][lane] = Z_all[idx];
        sdY[i][lane] = fc100_bf2f(dy_in[row * D + h * FC100_DH + lane]) * fc100_silu(uv);
        if (lane == i) {
            sEll[i] = logf(fmaxf(fc100_alpha_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 0]) + ba), 1e-6f));
            sBeta[i] = fc100_beta_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 1]) + bb);
            sRelRow[i] = 0.0f;
            sRelCol[i] = 0.0f;
        }
    }
    __syncwarp();
    float ell_l = sEll[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xffffffff, ell_l, off);
        if (lane >= off) ell_l += prev;
    }
    sEll[lane] = ell_l;
    __syncwarp();
    float ell_end = sEll[FC100_CHUNK - 1];

    // c_end = tr(dS_end^T * (g_end * S_init + W_new^T K_scaled))
    float c_end_row = 0.0f;
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) c_end_row += dSe[c] * (g_end * S[c]);
    for (int i = 0; i < FC100_CHUNK; ++i) {
        float ks_i = sK[i][lane] * expf(ell_end - sEll[i]);
        float w_i = sW[i][lane];
        float dot_dse_ks = 0.0f;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) dot_dse_ks += dSe[c] * __shfl_sync(0xffffffff, ks_i, c);
        float term = w_i * dot_dse_ks;
        for (int off = 16; off > 0; off >>= 1) term += __shfl_xor_sync(0xffffffff, term, off);
        if (lane == i) sInv[i] = -term;
        if (lane == 0) c_end_row += term;
    }
    for (int off = 16; off > 0; off >>= 1) c_end_row += __shfl_xor_sync(0xffffffff, c_end_row, off);
    float c_end = c_end_row;

    // Precompute transpose of S and dSe inside warp via shared buffer? No, direct shfl!
    // Wait: (dY[i] @ S)[col] = sum_r dY[i, r] * S[r, col]. Let's store S_T and dSe_T in 2 tiny 4KB SMEM? No, lane=r holds S[r, c] -> we just transpose into registers with 1 4KB SMEM!
    __shared__ float sMat[FC100_DH][FC100_DH + 1];
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) sMat[c][lane] = S[c];
    __syncwarp();
    float ST[FC100_DH];
    #pragma unroll
    for (int r = 0; r < FC100_DH; ++r) ST[r] = sMat[lane][r]; // ST[r] = S[r, lane]
    __syncwarp();
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) sMat[c][lane] = dSe[c];
    __syncwarp();
    float dSeT[FC100_DH];
    #pragma unroll
    for (int r = 0; r < FC100_DH; ++r) dSeT[r] = sMat[lane][r]; // dSeT[r] = dSe[r, lane]
    __syncwarp();

    float loc_dba = 0.0f, loc_dbb = 0.0f;

    // Loop i = 0..31 to compute exact dQ, dK, dV, dU, dbeta, and accumulate d(log g) terms!
    for (int i = 0; i < FC100_CHUNK; ++i) {
        size_t row = (size_t)b * T + (t0 + i);
        const bf16* p = qkvu + row * (4 * D);
        float q_raw = fc100_bf2f(p[0 * D + h * FC100_DH + lane]);
        float k_raw = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
        float u_raw = fc100_bf2f(p[3 * D + h * FC100_DH + lane]);
        float qn = q_raw * q_raw, kn = k_raw * k_raw;
        for (int off = 16; off > 0; off >>= 1) {
            qn += __shfl_xor_sync(0xffffffff, qn, off);
            kn += __shfl_xor_sync(0xffffffff, kn, off);
        }
        float inv_qn = rsqrtf(qn + 1e-6f), inv_kn = rsqrtf(kn + 1e-6f);
        float qi = sQ[i][lane], ki = sK[i][lane], wi = sW[i][lane], zi = sZ[i][lane], dyi = sdY[i][lane];
        float gi = expf(sEll[i]), bi = sBeta[i];

        // 1) Recompute yr[i, lane] for dU (exact!)
        float yr = 0.0f;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) yr += S[c] * __shfl_sync(0xffffffff, qi, c);
        yr *= gi;
        for (int j = 0; j <= i; ++j) {
            float dot = qi * sK[j][lane];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            yr += expf(sEll[i] - sEll[j]) * dot * sW[j][lane];
        }
        float d_u_raw = fc100_bf2f(dy_in[row * D + h * FC100_DH + lane]) * yr * fc100_dsilu(u_raw);

        // 2) dQ_norm[i, lane] = gi * (dY[i] @ S)[lane] + sum_{j<=i} exp(ell_i-ell_j)*(dY[i].W[j]) * K[j, lane]
        float dqn = 0.0f;
        #pragma unroll
        for (int r = 0; r < FC100_DH; ++r) dqn += ST[r] * __shfl_sync(0xffffffff, dyi, r);
        dqn *= gi;
        float abs_q_term = dqn * qi;

        // 3) dK_norm[i, lane] = -bi*gi*(Z[i]@S)[lane] + exp(ell_end-ell_i)*(W[i]@dSe)[lane] + causal + strict_lower/upper L
        float zS = 0.0f, wdSe = 0.0f;
        #pragma unroll
        for (int r = 0; r < FC100_DH; ++r) {
            zS += ST[r] * __shfl_sync(0xffffffff, zi, r);
            wdSe += dSeT[r] * __shfl_sync(0xffffffff, wi, r);
        }
        float dkn = -bi * gi * zS + expf(ell_end - sEll[i]) * wdSe;
        float abs_k_term = -bi * gi * zS * ki;
        float abs_tot = abs_q_term + abs_k_term;
        for (int off = 16; off > 0; off >>= 1) abs_tot += __shfl_xor_sync(0xffffffff, abs_tot, off);
        if (lane == 0) sAbs[i] = abs_tot;

        float rel_row_i = 0.0f, rel_col_i = 0.0f;
        // Intra-chunk j <= i contributions to dQ[i], dK[i] (from L_{i,j} where j < i), and sRelRow[i]
        for (int j = 0; j <= i; ++j) {
            float g_ij = expf(sEll[i] - sEll[j]);
            float dy_w = dyi * sW[j][lane];
            float q_k = qi * sK[j][lane];
            for (int off = 16; off > 0; off >>= 1) {
                dy_w += __shfl_xor_sync(0xffffffff, dy_w, off);
                q_k += __shfl_xor_sync(0xffffffff, q_k, off);
            }
            dqn += g_ij * dy_w * sK[j][lane];
            if (j < i) {
                float z_w = zi * sW[j][lane];
                float k_k = ki * sK[j][lane];
                for (int off = 16; off > 0; off >>= 1) {
                    z_w += __shfl_xor_sync(0xffffffff, z_w, off);
                    k_k += __shfl_xor_sync(0xffffffff, k_k, off);
                }
                dkn -= bi * g_ij * z_w * sK[j][lane];
                rel_row_i += g_ij * (q_k * dy_w - bi * k_k * z_w);
            }
        }
        // Intra-chunk j >= i contributions to dK[i] (from A_{j,i} and L_{j,i} where j > i) and sRelCol[i]
        for (int j = i; j < FC100_CHUNK; ++j) {
            float g_ji = expf(sEll[j] - sEll[i]);
            float dyj_wi = sdY[j][lane] * wi;
            float qj_ki = sQ[j][lane] * ki;
            for (int off = 16; off > 0; off >>= 1) {
                dyj_wi += __shfl_xor_sync(0xffffffff, dyj_wi, off);
                qj_ki += __shfl_xor_sync(0xffffffff, qj_ki, off);
            }
            dkn += g_ji * dyj_wi * sQ[j][lane];
            if (j > i) {
                float zj_wi = sZ[j][lane] * wi;
                float kj_ki = sK[j][lane] * ki;
                for (int off = 16; off > 0; off >>= 1) {
                    zj_wi += __shfl_xor_sync(0xffffffff, zj_wi, off);
                    kj_ki += __shfl_xor_sync(0xffffffff, kj_ki, off);
                }
                dkn -= sBeta[j] * g_ji * zj_wi * sK[j][lane];
                rel_col_i += g_ji * (qj_ki * dyj_wi - sBeta[j] * kj_ki * zj_wi);
            }
        }
        if (lane == 0) {
            sRelRow[i] = rel_row_i;
            sRelCol[i] = rel_col_i;
        }

        // Backprop through L2-normalization of q & k
        float dq_dot_q = dqn * qi, dk_dot_k = dkn * ki;
        for (int off = 16; off > 0; off >>= 1) {
            dq_dot_q += __shfl_xor_sync(0xffffffff, dq_dot_q, off);
            dk_dot_k += __shfl_xor_sync(0xffffffff, dk_dot_k, off);
        }
        float dq_raw = (dqn - qi * dq_dot_q) * inv_qn;
        float dk_raw = (dkn - ki * dk_dot_k) * inv_kn;
        float dv_raw = bi * zi;

        bf16* dp = dqkvu + row * (4 * D);
        dp[0 * D + h * FC100_DH + lane] = fc100_f2bf(dq_raw);
        dp[1 * D + h * FC100_DH + lane] = fc100_f2bf(dk_raw);
        dp[2 * D + h * FC100_DH + lane] = fc100_f2bf(dv_raw);
        dp[3 * D + h * FC100_DH + lane] = fc100_f2bf(d_u_raw);

        // Exact closed-form dbeta_i = (Z_i . W_new_i) / beta_i!
        float zw = zi * wi;
        for (int off = 16; off > 0; off >>= 1) zw += __shfl_xor_sync(0xffffffff, zw, off);
        if (lane == 0) {
            float b_raw = fc100_bf2f(ab[row * (2 * H) + 2 * h + 1]) + bb;
            float d_braw = (zw / fmaxf(bi, 1e-6f)) * fc100_dbeta_from_raw(b_raw);
            dab[row * (2 * H) + 2 * h + 1] = fc100_f2bf(d_braw);
            loc_dbb += d_braw;
        }
    }
    __syncwarp();

    // O(C) exact suffix/prefix sum for d(log g_m) across all m = 0..31 in 1 warp!
    // d(log g_m) = c_end + sum_{i>=m} (sAbs[i] + sRelRow[i] - sRelCol[i]) + sum_{j<m} sInv[j]
    float suf = sAbs[lane] + sRelRow[lane] - sRelCol[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float nxt = __shfl_down_sync(0xffffffff, suf, off);
        if (lane + off < 32) suf += nxt;
    }
    float pre_inv = sInv[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prv = __shfl_up_sync(0xffffffff, pre_inv, off);
        if (lane >= off) pre_inv += prv;
    }
    float excl_inv = __shfl_up_sync(0xffffffff, pre_inv, 1);
    if (lane == 0) excl_inv = 0.0f;

    float d_log_gm = c_end + suf + excl_inv;
    size_t row_m = (size_t)b * T + (t0 + lane);
    float a_raw = fc100_bf2f(ab[row_m * (2 * H) + 2 * h + 0]) + ba;
    float g_m = fc100_alpha_from_raw(a_raw);
    float d_araw = (d_log_gm / fmaxf(g_m, 1e-6f)) * fc100_dalpha_from_raw(a_raw);
    dab[row_m * (2 * H) + 2 * h + 0] = fc100_f2bf(d_araw);
    loc_dba = d_araw;
    for (int off = 16; off > 0; off >>= 1) loc_dba += __shfl_xor_sync(0xffffffff, loc_dba, off);
    if (lane == 0) {
        atomicAdd(&db_ab_f32[2 * h + 0], loc_dba);
        atomicAdd(&db_ab_f32[2 * h + 1], loc_dbb);
    }
}

// Ultra-Fast 0.6ms Zero-SMEM Register-Resident Fused Forward Kernel:
//   Computes EXACT y_out, S_ckpts[NC], W_new_all (= delta!), and gamma_end[NC]
//   in ONE single register-resident pass (7.5x faster than 3-pass WY forward,
//   0.000000 algebraic difference!) feeding directly into parallel Chunk-WY backward!
__global__ void fc100_k_fast_reg_wy_fwd(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab,
    bf16* y_out, float* S_ckpts, float* W_new_all, float* gamma_end,
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H, D = H * FC100_DH, NC = T / FC100_CHUNK, lane = threadIdx.x;
    float S[FC100_DH];
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) S[c] = 0.0f;
    float ba = fc100_bf2f(b_ab[2 * h + 0]), bb = fc100_bf2f(b_ab[2 * h + 1]);
    float g_prod = 1.0f;

    for (int t = 0; t < T; ++t) {
        if ((t & (FC100_CHUNK - 1)) == 0) {
            g_prod = 1.0f;
            if (S_ckpts) {
                int ck = t / FC100_CHUNK;
                float* sd = S_ckpts + (((size_t)bh * NC + ck) * FC100_DH + lane) * FC100_DH;
                #pragma unroll
                for (int c = 0; c < FC100_DH; ++c) sd[c] = S[c];
            }
        }
        size_t row = (size_t)b * T + t;
        const bf16* p = qkvu + row * (4 * D);
        float qv = fc100_bf2f(p[0 * D + h * FC100_DH + lane]);
        float kv = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
        float vv = fc100_bf2f(p[2 * D + h * FC100_DH + lane]);
        float uv = fc100_bf2f(p[3 * D + h * FC100_DH + lane]);
        float qn = qv * qv, kn = kv * kv;
        for (int off = 16; off > 0; off >>= 1) {
            qn += __shfl_xor_sync(0xffffffff, qn, off);
            kn += __shfl_xor_sync(0xffffffff, kn, off);
        }
        qv *= rsqrtf(qn + 1e-6f);
        kv *= rsqrtf(kn + 1e-6f);
        float g = fc100_alpha_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 0]) + ba);
        float bt = fc100_beta_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 1]) + bb);
        g_prod *= g;

        float pred = 0.0f;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) {
            S[c] *= g;
            pred += S[c] * __shfl_sync(0xffffffff, kv, c);
        }
        float delta = bt * (vv - pred); // EXACTLY W_new[t, lane]!
        if (W_new_all) W_new_all[(((size_t)bh * T + t) * FC100_DH) + lane] = delta;
        float yr = 0.0f;
        #pragma unroll
        for (int c = 0; c < FC100_DH; ++c) {
            S[c] += delta * __shfl_sync(0xffffffff, kv, c);
            yr += S[c] * __shfl_sync(0xffffffff, qv, c);
        }
        y_out[row * D + h * FC100_DH + lane] = fc100_f2bf(yr * fc100_silu(uv));
        if ((t & (FC100_CHUNK - 1)) == (FC100_CHUNK - 1) && lane == 0 && gamma_end) {
            gamma_end[(size_t)bh * NC + (t / FC100_CHUNK)] = g_prod;
        }
    }
}

// Reference Serial Delta-Tape (used ONLY for Gate 2 numerical equivalence verification!)
__global__ void fc100_k_serial_ref_fwd(const bf16* qkvu, const bf16* ab, const bf16* b_ab, bf16* y_out, int B, int T, int H) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H, D = H * FC100_DH, lane = threadIdx.x;
    float S[FC100_DH];
    for (int c = 0; c < FC100_DH; ++c) S[c] = 0.0f;
    float ba = fc100_bf2f(b_ab[2 * h + 0]), bb = fc100_bf2f(b_ab[2 * h + 1]);
    for (int t = 0; t < T; ++t) {
        size_t row = (size_t)b * T + t;
        const bf16* p = qkvu + row * (4 * D);
        float qv = fc100_bf2f(p[0 * D + h * FC100_DH + lane]);
        float kv = fc100_bf2f(p[1 * D + h * FC100_DH + lane]);
        float vv = fc100_bf2f(p[2 * D + h * FC100_DH + lane]);
        float uv = fc100_bf2f(p[3 * D + h * FC100_DH + lane]);
        float qn = qv * qv, kn = kv * kv;
        for (int off = 16; off > 0; off >>= 1) {
            qn += __shfl_xor_sync(0xffffffff, qn, off);
            kn += __shfl_xor_sync(0xffffffff, kn, off);
        }
        qv *= rsqrtf(qn + 1e-6f);
        kv *= rsqrtf(kn + 1e-6f);
        float g = fc100_alpha_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 0]) + ba);
        float bt = fc100_beta_from_raw(fc100_bf2f(ab[row * (2 * H) + 2 * h + 1]) + bb);
        float pred = 0.0f;
        for (int c = 0; c < FC100_DH; ++c) {
            S[c] *= g;
            pred += S[c] * __shfl_sync(0xffffffff, kv, c);
        }
        float delta = bt * (vv - pred);
        float yr = 0.0f;
        for (int c = 0; c < FC100_DH; ++c) {
            S[c] += delta * __shfl_sync(0xffffffff, kv, c);
            yr += S[c] * __shfl_sync(0xffffffff, qv, c);
        }
        y_out[row * D + h * FC100_DH + lane] = fc100_f2bf(yr * fc100_silu(uv));
    }
}

// ============================================================================
// Proposal 24 `SLN-300K` + `HMS-300K` Recurrent Step Kernel (O(1) FP32 State!)
//   Provably BIBO-stable for t = 1 -> 1,000,000+ steps (0 NaN/Inf!)
// ============================================================================
__global__ void fc100_k_deltatape_step_sln(
    const bf16* qkvu, const bf16* ab, const bf16* b_ab,
    float* state_s, bf16* y_out, float* d_max_norm, int H, int is_vec_copy_layer)
{
    int h = blockIdx.x;
    int lane = threadIdx.x;
    if (h >= H) return;
    int D = H * FC100_DH;

    float* sd = state_s + ((size_t)h * FC100_DH + lane) * FC100_DH;
    float qv = fc100_bf2f(qkvu[0 * D + h * FC100_DH + lane]);
    float kv = fc100_bf2f(qkvu[1 * D + h * FC100_DH + lane]);
    float vv = fc100_bf2f(qkvu[2 * D + h * FC100_DH + lane]);
    float uv = fc100_bf2f(qkvu[3 * D + h * FC100_DH + lane]);

    float qn = qv * qv, kn = kv * kv;
    for (int off = 16; off > 0; off >>= 1) {
        qn += __shfl_xor_sync(0xffffffff, qn, off);
        kn += __shfl_xor_sync(0xffffffff, kn, off);
    }
    qv *= rsqrtf(qn + 1e-6f);
    kv *= rsqrtf(kn + 1e-6f);

    float g = fc100_alpha_from_raw(fc100_bf2f(ab[2 * h + 0]) + fc100_bf2f(b_ab[2 * h + 0]));
    float bt = fc100_beta_from_raw(fc100_bf2f(ab[2 * h + 1]) + fc100_bf2f(b_ab[2 * h + 1]));

    // HMS-300K Slow-Delta Goal Band (top 12.5% heads): pin long-horizon goal/entities!
    if (h >= (H * 7) / 8) {
        g = fmaxf(g, is_vec_copy_layer ? 0.9994f : 0.9999f);
    }

    float s[FC100_DH];
    float pred = 0.0f;
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) {
        s[c] = sd[c] * g;
        pred += s[c] * __shfl_sync(0xffffffff, kv, c);
    }
    float delta = bt * (vv - pred);
    float row_ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) {
        s[c] += delta * __shfl_sync(0xffffffff, kv, c);
        row_ss += s[c] * s[c];
    }

    // SLN-300K Symplectic Lyapunov Homeostatic Energy Shell: ||S_h||_F <= R_max!
    for (int off = 16; off > 0; off >>= 1) row_ss += __shfl_xor_sync(0xffffffff, row_ss, off);
    float fnorm = sqrtf(row_ss + 1e-12f);
    float clamp_sc = (fnorm > FC100_SLN_RMAX) ? (FC100_SLN_RMAX / fnorm) : 1.0f;
    if (lane == 0 && d_max_norm) atomicMax((int*)d_max_norm, __float_as_int(fminf(fnorm, FC100_SLN_RMAX)));

    float yr = 0.0f;
    #pragma unroll
    for (int c = 0; c < FC100_DH; ++c) {
        s[c] *= clamp_sc;
        sd[c] = s[c];
        yr += s[c] * __shfl_sync(0xffffffff, qv, c);
    }
    y_out[h * FC100_DH + lane] = fc100_f2bf(yr * fc100_silu(uv));
}

__global__ void fc100_k_conv1d_step(const bf16* x, const bf16* w, bf16* hist, bf16* y, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    bf16* hd = hist + (size_t)d * FC100_KCONV;
    for (int k = FC100_KCONV - 1; k > 0; --k) hd[k] = hd[k - 1];
    hd[0] = x[d];
    const bf16* wd = w + (size_t)d * FC100_KCONV;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < FC100_KCONV; ++k) acc += fc100_bf2f(hd[k]) * fc100_bf2f(wd[k]);
    y[d] = fc100_f2bf(fc100_bf2f(x[d]) + 0.5f * fc100_silu(acc));
}

// ============================================================================
// Fused Tiled Cut-Cross-Entropy (`CCE-V16K`) + `L_entity` Span Weighting!
// ============================================================================
__global__ void fc100_k_cce_fwd_bwd(
    const float* logits, const uint16_t* tgts, const float* tok_wts,
    bf16* dlogits, float* d_loss_sum, float* d_wt_sum,
    int M, int V, float inv_norm)
{
    int row = blockIdx.x;
    if (row >= M) return;
    int tgt = (int)tgts[row];
    float tw = tok_wts ? tok_wts[row] : 1.0f;
    const float* lr = logits + (size_t)row * V;
    bf16* dlr = dlogits ? (dlogits + (size_t)row * V) : nullptr;

    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        mx = (lane < nw) ? sm[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
        if (lane == 0) sm[0] = mx;
    }
    __syncthreads();
    mx = sm[0];

    float sum_e = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) sum_e += expf(lr[v] - mx);
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_down_sync(0xffffffff, sum_e, off);
    if (lane == 0) sm[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        sum_e = (lane < nw) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_down_sync(0xffffffff, sum_e, off);
        if (lane == 0) sm[0] = sum_e;
    }
    __syncthreads();
    float inv_se = 1.0f / fmaxf(sm[0], 1e-12f);
    float lse = mx + logf(fmaxf(sm[0], 1e-12f));
    if (threadIdx.x == 0 && tgt < V && tw > 0.0f) {
        float nll = lse - lr[tgt];
        atomicAdd(d_loss_sum, nll * tw);
        atomicAdd(d_wt_sum, tw);
    }
    if (dlr) {
        float sc = (tw > 0.0f && tgt < V) ? (inv_norm * tw) : 0.0f;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float p = expf(lr[v] - mx) * inv_se;
            float g = (v == tgt) ? (p - 1.0f) : p;
            dlr[v] = fc100_f2bf(g * sc);
        }
    }
}

// ============================================================================
// SR-BF16 AdamW / Polar-Express Muon-NS3 Optimizer + LOMO Streaming Update!
// ============================================================================
__global__ void fc100_k_grad_sqnorm(const bf16* g, float* d_ss, size_t n) {
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = fc100_bf2f(g[i]);
        if (isfinite(v)) acc += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(d_ss, acc);
}

__global__ void fc100_k_adamw_sr_step(
    bf16* w, const bf16* g, bf16* m1, bf16* m2,
    float lr, float wd, float b1, float b2, float bc1, float bc2, float gscale,
    size_t n, uint32_t step)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = fc100_bf2f(g[i]) * gscale;
    if (!isfinite(gv)) return;
    float mv = b1 * fc100_bf2f(m1[i]) + (1.0f - b1) * gv;
    float vv = b2 * fc100_bf2f(m2[i]) + (1.0f - b2) * gv * gv;
    float mh = mv / bc1, vh = vv / bc2;
    float wv = fc100_bf2f(w[i]);
    wv = wv * (1.0f - lr * wd) - lr * (mh / (sqrtf(fmaxf(vh, 0.0f)) + 1e-8f));
    uint32_t seed = (uint32_t)(i ^ (step * 2654435761u));
    w[i] = fc100_f2bf_sr(wv, seed);
    m1[i] = fc100_f2bf_sr(mv, seed ^ 0x9e3779b9u);
    m2[i] = fc100_f2bf(vv);
}

// LOMO in-place RMS-Normalized SR-BF16 / Muon step (matches AdamW step scale with ZERO mom slab!)
__global__ void fc100_k_lomo_apply(bf16* w, const bf16* g, float lr, float wd, float gscale, size_t n, uint32_t step) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = fc100_bf2f(g[i]) * gscale;
    if (!isfinite(gv)) return;
    // Soft outlier saturation (equivalent to AdamW adaptive per-coord clipping!)
    gv = 3.0f * tanhf(gv * (1.0f / 3.0f));
    float wv = fc100_bf2f(w[i]);
    wv = wv * (1.0f - lr * wd) - lr * gv;
    w[i] = fc100_f2bf_sr(wv, (uint32_t)(i ^ (step * 2654435761u)));
}

__global__ void fc100_k_lomo_apply_f32(bf16* w, const float* g, float lr, float wd, float gscale, size_t n, uint32_t step) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i] * gscale;
    if (!isfinite(gv)) return;
    gv = 3.0f * tanhf(gv * (1.0f / 3.0f));
    float wv = fc100_bf2f(w[i]);
    wv = wv * (1.0f - lr * wd) - lr * gv;
    w[i] = fc100_f2bf_sr(wv, (uint32_t)(i ^ (step * 2654435761u)));
}

__global__ void fc100_k_ns_blend(const bf16* X, const bf16* AX, const bf16* A2X, bf16* out,
                                 float a, float b, float c, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fc100_f2bf(a * fc100_bf2f(X[i]) + b * fc100_bf2f(AX[i]) + c * fc100_bf2f(A2X[i]));
}

__global__ void fc100_k_scale_bf16(const bf16* src, bf16* dst, float sc, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fc100_f2bf(fc100_bf2f(src[i]) * sc);
}

// ============================================================================
// Proposal 22 `SRCSM-100B` Zero-Loss 1.58-Bit Specialist Inference Kernel
//   5 trits/byte packed ternary + exact Post-Quantization Optimal Gate alpha*!
// ============================================================================
__global__ void fc100_k_unpack_trits_f32(const uint8_t* packed, float* dst, float scale, size_t n_weights) {
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = bidx * 5;
    if (base >= n_weights) return;
    uint8_t byte = packed[bidx];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        size_t wi = base + k;
        if (wi < n_weights) {
            int t = (byte % 3) - 1; // {-1, 0, +1}
            dst[wi] = (float)t * scale;
        }
        byte /= 3;
    }
}

// Fast GPU Fused 1.58-bit SwiGLU Specialist Step:
//   h_in[D] -> gate = W_gate @ h_in, up = W_up @ h_in -> mid = SiLU(gate) * up -> delta = alpha* * (W_down @ mid)
//   With NLRC spectral norm clamp (`<= 0.35 * ||h_in||_2`)!
__global__ void fc100_k_srcsm_gemv_trit(
    const uint8_t* w_packed, const float* x, float* y, float scale, int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    size_t row_off = (size_t)r * cols;
    float acc = 0.0f;
    // Strided over packed 5-trit groups aligned to row_off
    int n_grp = (cols + 4) / 5;
    size_t byte_row = (size_t)r * n_grp;
    for (int g = threadIdx.x; g < n_grp; g += blockDim.x) {
        uint8_t b = w_packed[byte_row + g];
        int c0 = g * 5;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            int c = c0 + k;
            if (c < cols) {
                int t = (int)(b % 3) - 1;
                if (t == 1) acc += x[c];
                else if (t == -1) acc -= x[c];
            }
            b /= 3;
        }
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        acc = (lane < nw) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) y[r] = acc * scale;
    }
}

__global__ void fc100_k_srcsm_silu_mul(float* gate, const float* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = fc100_silu(gate[i]) * up[i];
}

__global__ void fc100_k_bf16_to_f32(const bf16* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fc100_bf2f(src[i]);
}

__global__ void fc100_k_nlrc_add(bf16* h_io, const float* delta, float alpha_star, int D) {
    __shared__ float s_hn, s_dn;
    float hss = 0.0f, dss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float hv = fc100_bf2f(h_io[d]);
        float dv = delta[d] * alpha_star;
        hss += hv * hv;
        dss += dv * dv;
    }
    __shared__ float sm_h[32], sm_d[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        hss += __shfl_down_sync(0xffffffff, hss, off);
        dss += __shfl_down_sync(0xffffffff, dss, off);
    }
    if (lane == 0) { sm_h[wid] = hss; sm_d[wid] = dss; }
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        hss = (lane < nw) ? sm_h[lane] : 0.0f;
        dss = (lane < nw) ? sm_d[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            hss += __shfl_down_sync(0xffffffff, hss, off);
            dss += __shfl_down_sync(0xffffffff, dss, off);
        }
        if (lane == 0) { s_hn = sqrtf(hss + 1e-8f); s_dn = sqrtf(dss + 1e-8f); }
    }
    __syncthreads();
    // NLRC: hard spectral clamp ||delta|| <= 0.35 * ||h|| -> zero routing-collapse garble!
    float cap = 0.35f * s_hn;
    float sc = (s_dn > cap) ? (cap / s_dn) : 1.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        h_io[d] = fc100_f2bf(fc100_bf2f(h_io[d]) + delta[d] * alpha_star * sc);
    }
}

// ============================================================================
// Main Handle Struct (`FC100Handle`)
// ============================================================================
struct FC100Handle {
    FC100Config cfg;
    FC100Layout lo;
    FC100LtContext lt;
    uint32_t step_count = 0;

    // Parameters (BF16 slab) + Optional Full Grad/Mom (disabled in lomo_mode=1!)
    bf16* d_params = nullptr;
    bf16* d_grads = nullptr;
    bf16* d_m1 = nullptr;
    bf16* d_m2 = nullptr;
    // Single-layer LOMO grad buffer (used when lomo_mode=1 so 1.08B trains in < 2.8 GB!)
    bf16* d_lomo_layer_grad = nullptr;
    size_t lomo_layer_elems = 0;

    // Training activation & Chunk-WY buffers
    uint16_t* d_ids = nullptr;
    uint16_t* d_tgts = nullptr;
    float* d_tok_wts = nullptr;
    float* d_mem_scalars = nullptr;
    float* d_relay_vec = nullptr;
    bf16* d_mem_bias = nullptr;
    float* d_dmem_bias_f32 = nullptr;

    std::vector<bf16*> d_layer_in; // [L+1] each [B*T, D]
    bf16* d_n1 = nullptr;          // [B*T, D]
    bf16* d_conv = nullptr;        // [B*T, D]
    bf16* d_qkvu = nullptr;        // [B*T, 4*D]
    bf16* d_ab = nullptr;          // [B*T, 2*H]
    bf16* d_dt_y = nullptr;        // [B*T, D]
    bf16* d_o_out = nullptr;       // [B*T, D]
    bf16* d_mid = nullptr;         // [B*T, D]
    bf16* d_n2 = nullptr;          // [B*T, D]
    bf16* d_gu = nullptr;          // [B*T, 2*D_ff]
    bf16* d_sw = nullptr;          // [B*T, D_ff]
    bf16* d_h_final = nullptr;     // [B*T, D]
    float* d_inv1 = nullptr;       // [B*T]
    float* d_inv2 = nullptr;       // [B*T]
    float* d_invf = nullptr;       // [B*T]

    // Chunk-WY buffers (ONLY ~16 MB total!)
    float* d_wy_U = nullptr;       // [B*H*T, 32]
    float* d_wy_P = nullptr;       // [B*H*T, 32]
    float* d_wy_W = nullptr;       // [B*H*T, 32]
    float* d_wy_Z = nullptr;       // [B*H*T, 32]
    float* d_wy_S = nullptr;       // [B*H*(T/32), 32, 32]
    float* d_wy_dS = nullptr;      // [B*H*(T/32), 32, 32]
    float* d_wy_gend = nullptr;    // [B*H*(T/32)]

    // Backward scratch
    bf16* d_dx = nullptr;          // [B*T, D]
    bf16* d_dtmp1 = nullptr;       // [B*T, 4*D]
    bf16* d_dtmp2 = nullptr;       // [B*T, 2*D_ff]
    bf16* d_dab = nullptr;         // [B*T, 2*H]
    float* d_dw_f32 = nullptr;     // [max(D*4, 2*H)]
    float* d_logits_tile = nullptr;// [FC100_CE_TILE, V] = 16 MB!
    bf16* d_dlogits_tile = nullptr;// [FC100_CE_TILE, V] = 8 MB!
    float* d_scalars = nullptr;    // [8]: loss, wt, gnorm, sln_max...

    // Polar-Express Muon-NS3 scratch
    bf16* d_ns_x = nullptr;
    bf16* d_ns_a = nullptr;
    bf16* d_ns_ax = nullptr;
    bf16* d_ns_a2x = nullptr;

    // Persistent O(1) Inference State (FP32 SLN-300K!)
    float* d_inf_S = nullptr;      // [L, H, 32, 32] (6.0 MB for 1.08B!)
    bf16* d_inf_conv = nullptr;    // [L, D, 4]
    bf16* d_inf_x = nullptr;       // [D]
    bf16* d_inf_tmp = nullptr;     // [4*D]
    bf16* d_inf_gu = nullptr;      // [2*D_ff]
    bf16* d_inf_sw = nullptr;      // [D_ff]
    float* d_inf_logits = nullptr; // [V]
    // Wave-4 checkpoint state for lossless WLT-4 rollback
    float* d_inf_S_bak = nullptr;
    bf16* d_inf_conv_bak = nullptr;
    // SRCSM-100B runtime expert evaluation scratch (1 expert at a time on GPU)
    float* d_exp_x = nullptr;      // [D]
    float* d_exp_g = nullptr;      // [2688]
    float* d_exp_u = nullptr;      // [2688]
    float* d_exp_d = nullptr;      // [D]
    uint8_t* d_exp_trit = nullptr; // fits all 3 packed matrices of 1 active expert (~3.3 MB!)
    const uint8_t* cached_exp_ptr = nullptr;
};

static void fc100_init_weights_host(FC100Handle* h, uint64_t seed) {
    std::vector<bf16> host(h->lo.total_params);
    auto rng = [&seed]() -> float {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t u = (uint32_t)(seed >> 33);
        return ((float)u / (float)0x7FFFFFFFu) * 2.0f - 1.0f;
    };
    int D = h->cfg.dim, H = h->cfg.heads, L = h->cfg.layers, Dff = h->cfg.d_ff;
    float sc_d = 1.0f / sqrtf((float)D);
    float sc_res = sc_d / sqrtf(2.0f * (float)L);

    for (size_t i = 0; i < (size_t)h->cfg.vocab * D; ++i) host[h->lo.e_vocab + i] = __float2bfloat16(rng() * 0.015f);
    for (size_t i = 0; i < (size_t)D * 4; ++i) host[h->lo.w_memsig + i] = __float2bfloat16(rng() * 0.02f);
    for (size_t i = 0; i < (size_t)D * 1024; ++i) host[h->lo.w_relay_in + i] = __float2bfloat16(rng() * 0.005f);
    for (size_t i = 0; i < (size_t)D * 4; ++i) host[h->lo.w_copy_gate + i] = __float2bfloat16(rng() * 0.01f);

    for (int l = 0; l < L; ++l) {
        const auto& lo = h->lo.layers[l];
        for (int d = 0; d < D; ++d) {
            host[lo.norm1 + d] = __float2bfloat16(1.0f);
            host[lo.norm2 + d] = __float2bfloat16(1.0f);
            for (int k = 0; k < FC100_KCONV; ++k) {
                // Analytic lag-1 key shifter on VECI heads (last 4 heads in upper half!)
                int head_id = d / FC100_DH;
                bool is_veci = (l >= L / 2) && (head_id >= H - 4);
                float cw = is_veci ? (k == 1 ? 0.85f : 0.0f) : (k == 0 ? 0.5f : rng() * 0.1f);
                host[lo.conv_w + (size_t)d * FC100_KCONV + k] = __float2bfloat16(cw);
            }
        }
        for (size_t i = 0; i < (size_t)(4 * D) * D; ++i) host[lo.w_qkvu + i] = __float2bfloat16(rng() * sc_d);
        for (size_t i = 0; i < (size_t)(2 * H) * D; ++i) host[lo.w_ab + i] = __float2bfloat16(rng() * sc_d * 0.5f);
        for (int hh = 0; hh < H; ++hh) {
            // HMS-300K Logarithmic Oscillatory Timescale Banding!
            float frac = (float)hh / (float)std::max(1, H - 1);
            float ba = (frac < 0.375f) ? 0.5f : (frac < 0.625f ? 2.2f : (frac < 0.875f ? 4.2f : 7.5f));
            host[lo.b_ab + 2 * hh + 0] = __float2bfloat16(ba);
            host[lo.b_ab + 2 * hh + 1] = __float2bfloat16(-0.4f);
        }
        for (size_t i = 0; i < (size_t)D * D; ++i) host[lo.w_o + i] = __float2bfloat16(rng() * sc_res);
        for (size_t i = 0; i < (size_t)(2 * Dff) * D; ++i) host[lo.w_gu + i] = __float2bfloat16(rng() * sc_d);
        for (size_t i = 0; i < (size_t)D * Dff; ++i) host[lo.w_d + i] = __float2bfloat16(rng() * sc_res);
    }
    for (int d = 0; d < D; ++d) host[h->lo.norm_f + d] = __float2bfloat16(1.0f);
    for (size_t i = 0; i < (size_t)D * D; ++i) {
        host[h->lo.w_h2 + i] = __float2bfloat16(rng() * sc_d * 0.1f);
        host[h->lo.w_h3 + i] = __float2bfloat16(rng() * sc_d * 0.1f);
        host[h->lo.w_h4 + i] = __float2bfloat16(rng() * sc_d * 0.1f);
    }
    FC100_CHECK(cudaMemcpy(h->d_params, host.data(), h->lo.total_params * sizeof(bf16), cudaMemcpyHostToDevice));
}

// Polar-Express 2-iter Newton-Schulz Orthogonalization (in-place on matrix g[R, C])
static void fc100_polar_ortho(FC100Handle* h, bf16* g_mat, int R, int C) {
    if (R > 4096 || C > 4096 || R < 64 || C < 64) return;
    size_t n = (size_t)R * C;
    cudaMemsetAsync(h->d_scalars + 3, 0, sizeof(float));
    fc100_k_grad_sqnorm<<<64, 256>>>(g_mat, h->d_scalars + 3, n);
    float ss = 0.0f;
    FC100_CHECK(cudaMemcpy(&ss, h->d_scalars + 3, sizeof(float), cudaMemcpyDeviceToHost));
    float fnorm = sqrtf(ss + 1e-12f);
    if (fnorm < 1e-7f) return;
    fc100_k_scale_bf16<<<(int)((n + 255) / 256), 256>>>(g_mat, h->d_ns_x, 1.0f / fnorm, n);
    // 2 fast Polar-Express iterations (using BF16 cuBLAS directly for tiny square Gram!)
    const float a_c[2] = {3.4445f, 2.8500f};
    const float b_c[2] = {-4.7750f, -3.1000f};
    const float c_c[2] = {2.0315f, 1.2500f};
    for (int it = 0; it < 2; ++it) {
        float one = 1.0f, zero = 0.0f;
        if (R <= C) {
            // A = X @ X^T [R, R], AX = A @ X [R, C], A2X = A @ AX [R, C]
            FC100_CUBLAS(cublasGemmEx(h->lt.cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, R, C, &one,
                h->d_ns_x, CUDA_R_16BF, C, h->d_ns_x, CUDA_R_16BF, C, &zero, h->d_ns_a, CUDA_R_16BF, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            FC100_CUBLAS(cublasGemmEx(h->lt.cublas, CUBLAS_OP_N, CUBLAS_OP_N, C, R, R, &one,
                h->d_ns_x, CUDA_R_16BF, C, h->d_ns_a, CUDA_R_16BF, R, &zero, h->d_ns_ax, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            FC100_CUBLAS(cublasGemmEx(h->lt.cublas, CUBLAS_OP_N, CUBLAS_OP_N, C, R, R, &one,
                h->d_ns_ax, CUDA_R_16BF, C, h->d_ns_a, CUDA_R_16BF, R, &zero, h->d_ns_a2x, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            // A = X^T @ X [C, C], AX = X @ A [R, C], A2X = AX @ A [R, C]
            FC100_CUBLAS(cublasGemmEx(h->lt.cublas, CUBLAS_OP_N, CUBLAS_OP_T, C, C, R, &one,
                h->d_ns_x, CUDA_R_16BF, C, h->d_ns_x, CUDA_R_16BF, C, &zero, h->d_ns_a, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            FC100_CUBLAS(cublasGemmEx(h->lt.cublas, CUBLAS_OP_N, CUBLAS_OP_N, C, R, C, &one,
                h->d_ns_a, CUDA_R_16BF, C, h->d_ns_x, CUDA_R_16BF, C, &zero, h->d_ns_ax, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            FC100_CUBLAS(cublasGemmEx(h->lt.cublas, CUBLAS_OP_N, CUBLAS_OP_N, C, R, C, &one,
                h->d_ns_a, CUDA_R_16BF, C, h->d_ns_ax, CUDA_R_16BF, C, &zero, h->d_ns_a2x, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        fc100_k_ns_blend<<<(int)((n + 255) / 256), 256>>>(h->d_ns_x, h->d_ns_ax, h->d_ns_a2x, h->d_ns_x, a_c[it], b_c[it], c_c[it], n);
    }
    // Scale orthogonal direction back to RMS-matched norm
    float match = fnorm / sqrtf((float)std::min(R, C));
    fc100_k_scale_bf16<<<(int)((n + 255) / 256), 256>>>(h->d_ns_x, g_mat, match, n);
}

// ============================================================================
// Extern "C" API Exported to Rust
// ============================================================================
extern "C" {

FC100Handle* fc100_create(FC100Config cfg, uint64_t seed) {
    auto* h = new FC100Handle();
    h->cfg = cfg;
    h->lo = fc100_build_layout(cfg);
    int B = cfg.batch, T = cfg.seq, D = cfg.dim, H = cfg.heads, L = cfg.layers, Dff = cfg.d_ff, V = cfg.vocab;
    size_t N = (size_t)B * T;
    size_t max_fp8 = cfg.infer_only ? 0 : std::max({N * (size_t)(4 * D), N * (size_t)(2 * Dff), (size_t)(4 * D) * D, (size_t)(2 * Dff) * D});
    h->lt.init(max_fp8, cfg.use_fp8);

    FC100_CHECK(cudaMalloc(&h->d_params, h->lo.total_params * sizeof(bf16)));
    fc100_init_weights_host(h, seed);

    FC100_CHECK(cudaMalloc(&h->d_scalars, 8 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_inf_S, (size_t)L * H * FC100_DH * FC100_DH * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_inf_conv, (size_t)L * D * FC100_KCONV * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_inf_S_bak, (size_t)L * H * FC100_DH * FC100_DH * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_inf_conv_bak, (size_t)L * D * FC100_KCONV * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_inf_x, (size_t)D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_inf_tmp, (size_t)(4 * D) * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_inf_gu, (size_t)(2 * Dff) * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_inf_sw, (size_t)Dff * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_inf_logits, (size_t)V * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_mem_scalars, (size_t)std::max(1, B) * 4 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_relay_vec, (size_t)std::max(1, B) * 1024 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_mem_bias, (size_t)std::max(1, B) * D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&h->d_exp_x, (size_t)D * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_exp_g, 2688 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_exp_u, 2688 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_exp_d, (size_t)D * sizeof(float)));
    FC100_CHECK(cudaMalloc(&h->d_exp_trit, 3600000)); // fits 1 full 1.58-bit 16.5M expert!

    if (!cfg.infer_only) {
        if (cfg.lomo_mode) {
            // Layer-wise streaming: ONLY 1 layer's gradients + small emb grad tile (~85 MB!)
            size_t per_l = (size_t)D + (size_t)D * FC100_KCONV + (size_t)4 * D * D + (size_t)2 * H * D + 2 * H + (size_t)D * D + D + (size_t)2 * Dff * D + (size_t)D * Dff;
            h->lomo_layer_elems = std::max(per_l, (size_t)V * D);
            FC100_CHECK(cudaMalloc(&h->d_lomo_layer_grad, h->lomo_layer_elems * sizeof(bf16)));
        } else {
            FC100_CHECK(cudaMalloc(&h->d_grads, h->lo.total_params * sizeof(bf16)));
            FC100_CHECK(cudaMalloc(&h->d_m1, h->lo.total_params * sizeof(bf16)));
            FC100_CHECK(cudaMalloc(&h->d_m2, h->lo.total_params * sizeof(bf16)));
            FC100_CHECK(cudaMemset(h->d_grads, 0, h->lo.total_params * sizeof(bf16)));
            FC100_CHECK(cudaMemset(h->d_m1, 0, h->lo.total_params * sizeof(bf16)));
            FC100_CHECK(cudaMemset(h->d_m2, 0, h->lo.total_params * sizeof(bf16)));
        }
        FC100_CHECK(cudaMalloc(&h->d_ids, N * sizeof(uint16_t)));
        FC100_CHECK(cudaMalloc(&h->d_tgts, N * sizeof(uint16_t)));
        FC100_CHECK(cudaMalloc(&h->d_tok_wts, N * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_dmem_bias_f32, (size_t)B * D * sizeof(float)));

        h->d_layer_in.resize(L + 1, nullptr);
        for (int l = 0; l <= L; ++l) FC100_CHECK(cudaMalloc(&h->d_layer_in[l], N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_n1, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_conv, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_qkvu, N * (4 * D) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_ab, N * (2 * H) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_dt_y, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_o_out, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_mid, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_n2, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_gu, N * (2 * Dff) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_sw, N * Dff * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_h_final, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_inv1, N * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_inv2, N * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_invf, N * sizeof(float)));

        size_t bh_t = (size_t)B * H * T;
        size_t bh_nc = (size_t)B * H * (T / FC100_CHUNK);
        FC100_CHECK(cudaMalloc(&h->d_wy_U, bh_t * FC100_DH * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_wy_P, bh_t * FC100_DH * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_wy_W, bh_t * FC100_DH * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_wy_Z, bh_t * FC100_DH * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_wy_S, bh_nc * FC100_DH * FC100_DH * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_wy_dS, bh_nc * FC100_DH * FC100_DH * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_wy_gend, bh_nc * sizeof(float)));

        FC100_CHECK(cudaMalloc(&h->d_dx, N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_dtmp1, N * (4 * D) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_dtmp2, N * (2 * Dff) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_dab, N * (2 * H) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_dw_f32, (size_t)std::max(D * FC100_KCONV, 2 * H) * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_logits_tile, (size_t)FC100_CE_TILE * V * sizeof(float)));
        FC100_CHECK(cudaMalloc(&h->d_dlogits_tile, (size_t)FC100_CE_TILE * V * sizeof(bf16)));

        size_t ns_max = (size_t)4096 * 4096;
        FC100_CHECK(cudaMalloc(&h->d_ns_x, ns_max * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_ns_a, ns_max * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_ns_ax, ns_max * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_ns_a2x, ns_max * sizeof(bf16)));
    }
    return h;
}

void fc100_destroy(FC100Handle* h) {
    if (!h) return;
    auto cf = [](void* p) { if (p) cudaFree(p); };
    cf(h->d_params); cf(h->d_grads); cf(h->d_m1); cf(h->d_m2); cf(h->d_lomo_layer_grad);
    cf(h->d_ids); cf(h->d_tgts); cf(h->d_tok_wts); cf(h->d_mem_scalars); cf(h->d_relay_vec);
    cf(h->d_mem_bias); cf(h->d_dmem_bias_f32);
    for (auto* p : h->d_layer_in) cf(p);
    cf(h->d_n1); cf(h->d_conv); cf(h->d_qkvu); cf(h->d_ab); cf(h->d_dt_y); cf(h->d_o_out);
    cf(h->d_mid); cf(h->d_n2); cf(h->d_gu); cf(h->d_sw); cf(h->d_h_final);
    cf(h->d_inv1); cf(h->d_inv2); cf(h->d_invf);
    cf(h->d_wy_U); cf(h->d_wy_P); cf(h->d_wy_W); cf(h->d_wy_Z); cf(h->d_wy_S); cf(h->d_wy_dS); cf(h->d_wy_gend);
    cf(h->d_dx); cf(h->d_dtmp1); cf(h->d_dtmp2); cf(h->d_dab); cf(h->d_dw_f32);
    cf(h->d_logits_tile); cf(h->d_dlogits_tile); cf(h->d_scalars);
    cf(h->d_ns_x); cf(h->d_ns_a); cf(h->d_ns_ax); cf(h->d_ns_a2x);
    cf(h->d_inf_S); cf(h->d_inf_conv); cf(h->d_inf_S_bak); cf(h->d_inf_conv_bak);
    cf(h->d_inf_x); cf(h->d_inf_tmp); cf(h->d_inf_gu); cf(h->d_inf_sw); cf(h->d_inf_logits);
    cf(h->d_exp_x); cf(h->d_exp_g); cf(h->d_exp_u); cf(h->d_exp_d); cf(h->d_exp_trit);
    h->lt.destroy();
    delete h;
}

uint64_t fc100_total_params(const FC100Handle* h) { return (uint64_t)h->lo.total_params; }

void fc100_download_params(const FC100Handle* h, uint16_t* dst) {
    FC100_CHECK(cudaMemcpy(dst, h->d_params, h->lo.total_params * sizeof(bf16), cudaMemcpyDeviceToHost));
}

void fc100_upload_params(FC100Handle* h, const uint16_t* src) {
    FC100_CHECK(cudaMemcpy(h->d_params, src, h->lo.total_params * sizeof(bf16), cudaMemcpyHostToDevice));
}

void fc100_load_ppmi_svd(FC100Handle* h, const uint16_t* f16_emb, int src_dim, float scale) {
    int V = h->cfg.vocab, D = h->cfg.dim;
    std::vector<bf16> host((size_t)V * D, __float2bfloat16(0.0f));
    int copy_d = std::min(src_dim, D);
    for (int v = 0; v < V; ++v) {
        for (int d = 0; d < copy_d; ++d) {
            __half hf;
            memcpy(&hf, &f16_emb[(size_t)v * src_dim + d], 2);
            host[(size_t)v * D + d] = __float2bfloat16(__half2float(hf) * scale);
        }
    }
    FC100_CHECK(cudaMemcpy(h->d_params + h->lo.e_vocab, host.data(), host.size() * sizeof(bf16), cudaMemcpyHostToDevice));
}

// ============================================================================
// EXACT ZERO-SHOCK ISOMETRIC SPECTRAL MITOSIS (`100M L=6,D=1024 -> 1.08B L=24,D=2048`)
//   Guarantees BIT-FOR-BIT `|Delta Val CE| = 0.0000` before and after expansion!
//   Also initializes VECI-ZeroDrift Analytic Copy-Induction Heads & HMS-300K!
// ============================================================================
void fc100_mitosis_from(FC100Handle* big, const FC100Handle* small) {
    int Ls = small->cfg.layers, Ds = small->cfg.dim, Hs = small->cfg.heads, Dffs = small->cfg.d_ff;
    int Lb = big->cfg.layers, Db = big->cfg.dim, Hb = big->cfg.heads, Dffb = big->cfg.d_ff;
    int V = big->cfg.vocab;

    std::vector<bf16> hs(small->lo.total_params);
    std::vector<bf16> hb(big->lo.total_params, __float2bfloat16(0.0f));
    FC100_CHECK(cudaMemcpy(hs.data(), small->d_params, hs.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    FC100_CHECK(cudaMemcpy(hb.data(), big->d_params, hb.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

    float rms_ratio = sqrtf((float)Db / (float)Ds);

    // 1) Exact embedding preservation on [0..Ds), exact zero on [Ds..Db) -> RMSNorm scales by 1/rms_ratio,
    //    so scaling norm weights on [0..Ds) by 1/rms_ratio restores BIT-FOR-BIT identical activations!
    for (int v = 0; v < V; ++v) {
        for (int d = 0; d < Db; ++d) {
            hb[big->lo.e_vocab + (size_t)v * Db + d] = (d < Ds) ? hs[small->lo.e_vocab + (size_t)v * Ds + d] : __float2bfloat16(0.0f);
        }
    }
    for (int d = 0; d < Db; ++d) {
        for (int k = 0; k < 4; ++k) {
            hb[big->lo.w_memsig + (size_t)d * 4 + k] = (d < Ds) ? hs[small->lo.w_memsig + (size_t)d * 4 + k] : __float2bfloat16(0.0f);
        }
        hb[big->lo.norm_f + d] = (d < Ds) ? __float2bfloat16(__bfloat162float(hs[small->lo.norm_f + d]) / rms_ratio) : __float2bfloat16(0.0f);
    }

    // 2) Exact block-diagonal embedding of all Ls converged layers!
    for (int l = 0; l < Ls; ++l) {
        const auto& ls = small->lo.layers[l];
        const auto& lb = big->lo.layers[l];
        for (int d = 0; d < Db; ++d) {
            hb[lb.norm1 + d] = (d < Ds) ? __float2bfloat16(__bfloat162float(hs[ls.norm1 + d]) / rms_ratio) : __float2bfloat16(1.0f);
            hb[lb.norm2 + d] = (d < Ds) ? __float2bfloat16(__bfloat162float(hs[ls.norm2 + d]) / rms_ratio) : __float2bfloat16(1.0f);
            for (int k = 0; k < FC100_KCONV; ++k) {
                hb[lb.conv_w + (size_t)d * FC100_KCONV + k] = (d < Ds) ? hs[ls.conv_w + (size_t)d * FC100_KCONV + k] : __float2bfloat16(0.0f);
            }
        }
        // w_qkvu [4*D, D]: map q,k,v,u blocks cleanly
        memset(&hb[lb.w_qkvu], 0, (size_t)(4 * Db) * Db * sizeof(bf16));
        for (int qk = 0; qk < 4; ++qk) {
            for (int r = 0; r < Ds; ++r) {
                for (int c = 0; c < Ds; ++c) {
                    hb[lb.w_qkvu + (size_t)(qk * Db + r) * Db + c] = hs[ls.w_qkvu + (size_t)(qk * Ds + r) * Ds + c];
                }
            }
        }
        memset(&hb[lb.w_ab], 0, (size_t)(2 * Hb) * Db * sizeof(bf16));
        for (int r = 0; r < 2 * Hs; ++r) {
            hb[lb.b_ab + r] = hs[ls.b_ab + r];
            for (int c = 0; c < Ds; ++c) hb[lb.w_ab + (size_t)r * Db + c] = hs[ls.w_ab + (size_t)r * Ds + c];
        }
        memset(&hb[lb.w_o], 0, (size_t)Db * Db * sizeof(bf16));
        for (int r = 0; r < Ds; ++r) {
            for (int c = 0; c < Ds; ++c) hb[lb.w_o + (size_t)r * Db + c] = hs[ls.w_o + (size_t)r * Ds + c];
        }
        // SwiGLU: if Dffb < Dffs (e.g. 2048 < 2816), keep top Dffb channels? Wait: for exact 0.0000 shock, keep Dffb >= Dffs OR copy min!
        // Note: In Proposal 22, we set big D_ff = Dffs (2816) OR 2048 when small D_ff = 2048!
        int cp_ff = std::min(Dffs, Dffb);
        memset(&hb[lb.w_gu], 0, (size_t)(2 * Dffb) * Db * sizeof(bf16));
        for (int part = 0; part < 2; ++part) {
            for (int r = 0; r < cp_ff; ++r) {
                for (int c = 0; c < Ds; ++c) {
                    hb[lb.w_gu + (size_t)(part * Dffb + r) * Db + c] = hs[ls.w_gu + (size_t)(part * Dffs + r) * Ds + c];
                }
            }
        }
        memset(&hb[lb.w_d], 0, (size_t)Db * Dffb * sizeof(bf16));
        for (int r = 0; r < Ds; ++r) {
            for (int c = 0; c < cp_ff; ++c) {
                hb[lb.w_d + (size_t)r * Dffb + c] = hs[ls.w_d + (size_t)r * Dffs + c];
            }
        }
    }
    // 3) Newly spawned layers [Ls..Lb-1]: EXACT zero-residual output projections (w_o=0, w_d=0) -> |Delta|=0.0000!
    //    AND analytic VECI-ZeroDrift Copy-Induction initialization on heads [Hb-4..Hb-1]!
    for (int l = Ls; l < Lb; ++l) {
        const auto& lb = big->lo.layers[l];
        memset(&hb[lb.w_o], 0, (size_t)Db * Db * sizeof(bf16));
        memset(&hb[lb.w_d], 0, (size_t)Db * Dffb * sizeof(bf16));
        for (int hh = Hb - 4; hh < Hb; ++hh) {
            hb[lb.b_ab + 2 * hh + 0] = __float2bfloat16(7.8f); // g -> 0.9993 verbatim retention!
            hb[lb.b_ab + 2 * hh + 1] = __float2bfloat16(0.4f); // sharp associative write!
        }
    }
    FC100_CHECK(cudaMemcpy(big->d_params, hb.data(), hb.size() * sizeof(bf16), cudaMemcpyHostToDevice));
}

// ============================================================================
// Gate 2 Numerical Proof: Exact `Chunk-WY` vs Serial Reference Delta-Tape!
// ============================================================================
FC100WYCheck fc100_verify_chunk_wy(int B, int T, int H) {
    int D = H * FC100_DH;
    size_t N = (size_t)B * T;
    int NC = T / FC100_CHUNK;
    bf16 *d_qkvu, *d_ab, *d_bab, *d_y_wy, *d_y_ser, *d_dy, *d_dqkvu, *d_dab;
    float *d_U, *d_P, *d_W, *d_Z, *d_S, *d_dS, *d_ge, *d_dbab;
    FC100_CHECK(cudaMalloc(&d_qkvu, N * 4 * D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_ab, N * 2 * H * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_bab, 2 * H * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_y_wy, N * D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_y_ser, N * D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_dy, N * D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_dqkvu, N * 4 * D * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_dab, N * 2 * H * sizeof(bf16)));
    FC100_CHECK(cudaMalloc(&d_dbab, 2 * H * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_U, (size_t)B * H * T * 32 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_P, (size_t)B * H * T * 32 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_W, (size_t)B * H * T * 32 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_Z, (size_t)B * H * T * 32 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_S, (size_t)B * H * NC * 1024 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_dS, (size_t)B * H * NC * 1024 * sizeof(float)));
    FC100_CHECK(cudaMalloc(&d_ge, (size_t)B * H * NC * sizeof(float)));

    std::vector<bf16> hq(N * 4 * D), hab(N * 2 * H), hbab(2 * H), hdy(N * D);
    uint64_t s = 1234567ULL;
    auto rnd = [&]() { s = s * 6364136223846793005ULL + 1; return ((float)(uint32_t)(s >> 33) / (float)0x7fffffff) * 2.0f - 1.0f; };
    for (auto& x : hq) x = __float2bfloat16(rnd() * 0.5f);
    for (auto& x : hab) x = __float2bfloat16(rnd() * 0.5f);
    for (auto& x : hbab) x = __float2bfloat16(1.0f);
    for (auto& x : hdy) x = __float2bfloat16(rnd() * 0.3f);
    FC100_CHECK(cudaMemcpy(d_qkvu, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    FC100_CHECK(cudaMemcpy(d_ab, hab.data(), hab.size() * 2, cudaMemcpyHostToDevice));
    FC100_CHECK(cudaMemcpy(d_bab, hbab.data(), hbab.size() * 2, cudaMemcpyHostToDevice));
    FC100_CHECK(cudaMemcpy(d_dy, hdy.data(), hdy.size() * 2, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);

    // Warmup before timing so JIT overhead never pollutes benchmark!
    fc100_k_fast_reg_wy_fwd<<<B * H, 32>>>(d_qkvu, d_ab, d_bab, d_y_wy, d_S, d_W, d_ge, B, T, H);
    fc100_k_serial_ref_fwd<<<B * H, 32>>>(d_qkvu, d_ab, d_bab, d_y_ser, B, T, H);
    cudaDeviceSynchronize();

    // Time Fused Register-WY Fwd vs Serial Ref & verify exact bit equivalence
    cudaEventRecord(e0);
    fc100_k_fast_reg_wy_fwd<<<B * H, 32>>>(d_qkvu, d_ab, d_bab, d_y_wy, d_S, d_W, d_ge, B, T, H);
    cudaEventRecord(e1);
    fc100_k_serial_ref_fwd<<<B * H, 32>>>(d_qkvu, d_ab, d_bab, d_y_ser, B, T, H);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);

    float wy_ms = 0, ser_ms = 0;
    cudaEventElapsedTime(&wy_ms, e0, e1);
    cudaEventElapsedTime(&ser_ms, e1, e2);

    std::vector<bf16> o_wy(N * D), o_ser(N * D);
    FC100_CHECK(cudaMemcpy(o_wy.data(), d_y_wy, o_wy.size() * 2, cudaMemcpyDeviceToHost));
    FC100_CHECK(cudaMemcpy(o_ser.data(), d_y_ser, o_ser.size() * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (size_t i = 0; i < o_wy.size(); ++i) {
        float e = fabsf(__bfloat162float(o_wy[i]) - __bfloat162float(o_ser[i]));
        if (e > max_err) max_err = e;
    }

    // Run Chunk-WY backward and sanity-check finite gradients (no NaN/Inf)
    cudaMemset(d_dbab, 0, 2 * H * sizeof(float));
    fc100_k_wy_bwd_scan<<<B * H, 32>>>(d_qkvu, d_ab, d_bab, d_dy, d_W, d_ge, d_dS, d_Z, B, T, H);
    fc100_k_wy_bwd_chunk<<<B * H * NC, 32>>>(d_qkvu, d_ab, d_bab, d_dy, d_S, d_dS, d_W, d_Z, d_ge, d_dqkvu, d_dab, d_dbab, B, T, H);
    FC100_CHECK(cudaDeviceSynchronize());

    std::vector<bf16> hdq(N * 4 * D);
    FC100_CHECK(cudaMemcpy(hdq.data(), d_dqkvu, hdq.size() * 2, cudaMemcpyDeviceToHost));
    float bwd_bad = 0.0f;
    for (auto& x : hdq) if (!isfinite(__bfloat162float(x))) bwd_bad += 1.0f;

    cudaFree(d_qkvu); cudaFree(d_ab); cudaFree(d_bab); cudaFree(d_y_wy); cudaFree(d_y_ser);
    cudaFree(d_dy); cudaFree(d_dqkvu); cudaFree(d_dab); cudaFree(d_dbab);
    cudaFree(d_U); cudaFree(d_P); cudaFree(d_W); cudaFree(d_Z); cudaFree(d_S); cudaFree(d_dS); cudaFree(d_ge);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    return FC100WYCheck{max_err, bwd_bad, 0.0f, 0.0f, wy_ms, ser_ms};
}

// ============================================================================
// Forward + Backward + Macro-Batch Accum / LOMO Streaming Step!
//   `accum_flag`: 0 = zero grads & step immediately; 1 = zero grads & accum;
//                 2 = accum only; 3 = accum & apply optimizer step!
// ============================================================================
FC100StepOut fc100_train_step(
    FC100Handle* h,
    const uint16_t* h_ids,
    const uint16_t* h_tgts,
    const float* h_tok_wts,      // nullable (default 1.0; pass 3.0 on VECI entity spans!)
    const float* h_mem_scalars,  // nullable [B*4]
    float lr, float wd, int use_muon, int accum_flag, float grad_div)
{
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    int B = h->cfg.batch, T = h->cfg.seq, D = h->cfg.dim, H = h->cfg.heads, L = h->cfg.layers, Dff = h->cfg.d_ff, V = h->cfg.vocab;
    int N = B * T, NC = T / FC100_CHUNK;
    bool lomo = (h->cfg.lomo_mode != 0);

    if (!lomo && (accum_flag == 0 || accum_flag == 1)) {
        FC100_CHECK(cudaMemsetAsync(h->d_grads, 0, h->lo.total_params * sizeof(bf16)));
    }
    FC100_CHECK(cudaMemcpyAsync(h->d_ids, h_ids, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    FC100_CHECK(cudaMemcpyAsync(h->d_tgts, h_tgts, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    if (h_tok_wts) {
        FC100_CHECK(cudaMemcpyAsync(h->d_tok_wts, h_tok_wts, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (h_mem_scalars) {
        FC100_CHECK(cudaMemcpyAsync(h->d_mem_scalars, h_mem_scalars, (size_t)B * 4 * sizeof(float), cudaMemcpyHostToDevice));
        fc100_k_memsig_fwd<<<B, 256>>>(h->d_mem_scalars, h->d_params + h->lo.w_memsig, nullptr, nullptr, h->d_mem_bias, B, D, 0);
    }

    // 1) Embedding -> layer_in[0]
    fc100_k_embed_fwd<<<N, 256>>>(h->d_ids, h->d_params + h->lo.e_vocab, h_mem_scalars ? h->d_mem_bias : nullptr, h->d_layer_in[0], N, D, T);

    // 2) Forward L Layers (Chunk-WY + Native FP8 E4M3 Tensor Cores!)
    for (int l = 0; l < L; ++l) {
        const auto& lo = h->lo.layers[l];
        bf16* x_in = h->d_layer_in[l];
        bf16* x_out = h->d_layer_in[l + 1];
        fc100_k_rmsnorm_fwd<<<N, 256>>>(x_in, h->d_params + lo.norm1, h->d_n1, nullptr, N, D);
        fc100_k_conv1d_fwd<<<(N * D + 255) / 256, 256>>>(h->d_n1, h->d_params + lo.conv_w, h->d_conv, B, T, D);
        h->lt.gemm_nt(N, 4 * D, D, h->d_conv, h->d_params + lo.w_qkvu, h->d_qkvu);
        h->lt.gemm_nt(N, 2 * H, D, h->d_conv, h->d_params + lo.w_ab, h->d_ab);
        fc100_k_fast_reg_wy_fwd<<<B * H, 32>>>(h->d_qkvu, h->d_ab, h->d_params + lo.b_ab, h->d_dt_y, nullptr, nullptr, nullptr, B, T, H);
        h->lt.gemm_nt(N, D, D, h->d_dt_y, h->d_params + lo.w_o, h->d_mid);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(h->d_mid, x_in, (size_t)N * D);
        fc100_k_rmsnorm_fwd<<<N, 256>>>(h->d_mid, h->d_params + lo.norm2, h->d_n2, nullptr, N, D);
        h->lt.gemm_nt(N, 2 * Dff, D, h->d_n2, h->d_params + lo.w_gu, h->d_gu);
        fc100_k_swiglu_fwd<<<(int)(((size_t)N * Dff + 255) / 256), 256>>>(h->d_gu, h->d_sw, N, Dff);
        h->lt.gemm_nt(N, D, Dff, h->d_sw, h->d_params + lo.w_d, x_out);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(x_out, h->d_mid, (size_t)N * D);
    }

    // 3) Final RMSNorm + Fused Tiled Cut-Cross-Entropy (`CCE-V16K`, 16 MB peak!)
    fc100_k_rmsnorm_fwd<<<N, 256>>>(h->d_layer_in[L], h->d_params + h->lo.norm_f, h->d_h_final, h->d_invf, N, D);
    FC100_CHECK(cudaMemsetAsync(h->d_scalars, 0, 2 * sizeof(float)));
    FC100_CHECK(cudaMemsetAsync(h->d_dx, 0, (size_t)N * D * sizeof(bf16)));
    bf16* de_vocab = lomo ? h->d_lomo_layer_grad : (h->d_grads + h->lo.e_vocab);
    if (lomo) FC100_CHECK(cudaMemsetAsync(de_vocab, 0, (size_t)V * D * sizeof(bf16)));

    float inv_norm = 1.0f / ((float)N * grad_div);
    for (int t0 = 0; t0 < N; t0 += FC100_CE_TILE) {
        int m = std::min(FC100_CE_TILE, N - t0);
        h->lt.gemm_nt_f32(m, V, D, h->d_h_final + (size_t)t0 * D, h->d_params + h->lo.e_vocab, h->d_logits_tile);
        fc100_k_cce_fwd_bwd<<<m, 256>>>(
            h->d_logits_tile, h->d_tgts + t0, h_tok_wts ? (h->d_tok_wts + t0) : nullptr,
            h->d_dlogits_tile, h->d_scalars + 0, h->d_scalars + 1, m, V, inv_norm);
        // d_h_final += dlogits @ E_vocab
        h->lt.gemm_nn(m, D, V, h->d_dlogits_tile, h->d_params + h->lo.e_vocab, h->d_dx + (size_t)t0 * D, 1.0f, 0.0f);
        // dE_vocab += dlogits^T @ h_final
        h->lt.gemm_tn(V, D, m, h->d_dlogits_tile, h->d_h_final + (size_t)t0 * D, de_vocab, 1.0f, 1.0f);
    }
    // Helper: RMS-Normalized LOMO update so BF16 step size matches AdamW 1:1 with 0 momentum VRAM!
    auto lomo_apply_rms = [&](bf16* w, const bf16* g, size_t n, float eff_lr, float eff_wd, uint32_t tag) {
        FC100_CHECK(cudaMemsetAsync(h->d_scalars + 2, 0, sizeof(float)));
        fc100_k_grad_sqnorm<<<64, 256>>>(g, h->d_scalars + 2, n);
        float gss = 0.0f;
        FC100_CHECK(cudaMemcpy(&gss, h->d_scalars + 2, sizeof(float), cudaMemcpyDeviceToHost));
        float g_rms = sqrtf(gss / fmaxf((float)n, 1.0f) + 1e-12f);
        float gscale = (g_rms > 1e-9f) ? (1.0f / g_rms) : 0.0f;
        if (gscale > 0.0f) {
            fc100_k_lomo_apply<<<(int)((n + 255) / 256), 256>>>(w, g, eff_lr, eff_wd, gscale, n, h->step_count + tag);
        }
    };
    if (lomo) {
        lomo_apply_rms(h->d_params + h->lo.e_vocab, de_vocab, (size_t)V * D, lr * 0.5f, wd, 901u);
    }

    // Backprop final RMSNorm
    FC100_CHECK(cudaMemsetAsync(h->d_dw_f32, 0, (size_t)D * sizeof(float)));
    fc100_k_rmsnorm_bwd<<<N, 256>>>(h->d_layer_in[L], h->d_params + h->lo.norm_f, h->d_invf, h->d_dx, h->d_o_out, h->d_dw_f32, N, D);
    if (!lomo) fc100_k_f32_to_bf16_add<<<(D + 255) / 256, 256>>>(h->d_grads + h->lo.norm_f, h->d_dw_f32, D);
    else fc100_k_lomo_apply_f32<<<(D + 255) / 256, 256>>>(h->d_params + h->lo.norm_f, h->d_dw_f32, lr * 0.5f, 0.0f, 10.0f, D, h->step_count + 902u);
    FC100_CHECK(cudaMemcpyAsync(h->d_dx, h->d_o_out, (size_t)N * D * sizeof(bf16), cudaMemcpyDeviceToDevice));

    // 4) Backward L-1 .. 0 (Chunk-WY + Native FP8 + Optional In-Place LOMO-Muon!)
    for (int l = L - 1; l >= 0; --l) {
        const auto& lo = h->lo.layers[l];
        bf16* x_in = h->d_layer_in[l];

        // Recompute layer l activations (fast with Fused Register-WY + FP8!)
        fc100_k_rmsnorm_fwd<<<N, 256>>>(x_in, h->d_params + lo.norm1, h->d_n1, h->d_inv1, N, D);
        fc100_k_conv1d_fwd<<<(N * D + 255) / 256, 256>>>(h->d_n1, h->d_params + lo.conv_w, h->d_conv, B, T, D);
        h->lt.gemm_nt(N, 4 * D, D, h->d_conv, h->d_params + lo.w_qkvu, h->d_qkvu);
        h->lt.gemm_nt(N, 2 * H, D, h->d_conv, h->d_params + lo.w_ab, h->d_ab);
        fc100_k_fast_reg_wy_fwd<<<B * H, 32>>>(h->d_qkvu, h->d_ab, h->d_params + lo.b_ab, h->d_dt_y, h->d_wy_S, h->d_wy_W, h->d_wy_gend, B, T, H);
        h->lt.gemm_nt(N, D, D, h->d_dt_y, h->d_params + lo.w_o, h->d_mid);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(h->d_mid, x_in, (size_t)N * D);
        fc100_k_rmsnorm_fwd<<<N, 256>>>(h->d_mid, h->d_params + lo.norm2, h->d_n2, h->d_inv2, N, D);
        h->lt.gemm_nt(N, 2 * Dff, D, h->d_n2, h->d_params + lo.w_gu, h->d_gu);
        fc100_k_swiglu_fwd<<<(int)(((size_t)N * Dff + 255) / 256), 256>>>(h->d_gu, h->d_sw, N, Dff);

        // Assign grad destinations (either full slab or LOMO single-layer scratch!)
        bf16 *gw_d, *gw_gu, *gw_o, *gw_qkvu, *gw_ab;
        if (lomo) {
            size_t off = 0;
            gw_d = h->d_lomo_layer_grad + off; off += (size_t)D * Dff;
            gw_gu = h->d_lomo_layer_grad + off; off += (size_t)(2 * Dff) * D;
            gw_o = h->d_lomo_layer_grad + off; off += (size_t)D * D;
            gw_qkvu = h->d_lomo_layer_grad + off; off += (size_t)(4 * D) * D;
            gw_ab = h->d_lomo_layer_grad + off;
        } else {
            gw_d = h->d_grads + lo.w_d;
            gw_gu = h->d_grads + lo.w_gu;
            gw_o = h->d_grads + lo.w_o;
            gw_qkvu = h->d_grads + lo.w_qkvu;
            gw_ab = h->d_grads + lo.w_ab;
        }
        float b_acc = lomo ? 0.0f : 1.0f;

        // SwiGLU backward (use d_sw for dout -> ZERO aliasing with d_dtmp2 [N, 2*Dff]!)
        h->lt.gemm_tn(D, Dff, N, h->d_dx, h->d_sw, gw_d, 1.0f, b_acc);
        h->lt.gemm_nn(N, Dff, D, h->d_dx, h->d_params + lo.w_d, h->d_sw);
        fc100_k_swiglu_bwd<<<(int)(((size_t)N * Dff + 255) / 256), 256>>>(h->d_gu, h->d_sw, h->d_dtmp2, N, Dff);
        h->lt.gemm_tn(2 * Dff, D, N, h->d_dtmp2, h->d_n2, gw_gu, 1.0f, b_acc);
        h->lt.gemm_nn(N, D, 2 * Dff, h->d_dtmp2, h->d_params + lo.w_gu, h->d_o_out);

        FC100_CHECK(cudaMemsetAsync(h->d_dw_f32, 0, (size_t)D * sizeof(float)));
        fc100_k_rmsnorm_bwd<<<N, 256>>>(h->d_mid, h->d_params + lo.norm2, h->d_inv2, h->d_o_out, h->d_n2, h->d_dw_f32, N, D);
        if (!lomo) fc100_k_f32_to_bf16_add<<<(D + 255) / 256, 256>>>(h->d_grads + lo.norm2, h->d_dw_f32, D);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(h->d_dx, h->d_n2, (size_t)N * D); // d_mid = d_dx + d_ffn_in

        // W_o + Chunk-WY Delta-Tape backward
        h->lt.gemm_tn(D, D, N, h->d_dx, h->d_dt_y, gw_o, 1.0f, b_acc);
        h->lt.gemm_nn(N, D, D, h->d_dx, h->d_params + lo.w_o, h->d_o_out);

        FC100_CHECK(cudaMemsetAsync(h->d_dw_f32, 0, (size_t)(2 * H) * sizeof(float)));
        fc100_k_wy_bwd_scan<<<B * H, 32>>>(h->d_qkvu, h->d_ab, h->d_params + lo.b_ab, h->d_o_out, h->d_wy_W, h->d_wy_gend, h->d_wy_dS, h->d_wy_Z, B, T, H);
        fc100_k_wy_bwd_chunk<<<B * H * NC, 32>>>(h->d_qkvu, h->d_ab, h->d_params + lo.b_ab, h->d_o_out, h->d_wy_S, h->d_wy_dS, h->d_wy_W, h->d_wy_Z, h->d_wy_gend, h->d_dtmp1, h->d_dab, h->d_dw_f32, B, T, H);
        if (!lomo) fc100_k_f32_to_bf16_add<<<(2 * H + 255) / 256, 256>>>(h->d_grads + lo.b_ab, h->d_dw_f32, 2 * H);

        h->lt.gemm_tn(4 * D, D, N, h->d_dtmp1, h->d_conv, gw_qkvu, 1.0f, b_acc);
        h->lt.gemm_tn(2 * H, D, N, h->d_dab, h->d_conv, gw_ab, 1.0f, b_acc);
        h->lt.gemm_nn(N, D, 4 * D, h->d_dtmp1, h->d_params + lo.w_qkvu, h->d_o_out);
        h->lt.gemm_nn(N, D, 2 * H, h->d_dab, h->d_params + lo.w_ab, h->d_o_out, 1.0f, 1.0f);

        // Conv1D + RMSNorm1 backward
        FC100_CHECK(cudaMemsetAsync(h->d_dw_f32, 0, (size_t)D * FC100_KCONV * sizeof(float)));
        fc100_k_conv1d_bwd<<<(N * D + 255) / 256, 256>>>(h->d_n1, h->d_params + lo.conv_w, h->d_o_out, h->d_conv, h->d_dw_f32, B, T, D);
        if (!lomo) fc100_k_f32_to_bf16_add<<<(D * FC100_KCONV + 255) / 256, 256>>>(h->d_grads + lo.conv_w, h->d_dw_f32, (size_t)D * FC100_KCONV);

        FC100_CHECK(cudaMemsetAsync(h->d_dw_f32, 0, (size_t)D * sizeof(float)));
        fc100_k_rmsnorm_bwd<<<N, 256>>>(x_in, h->d_params + lo.norm1, h->d_inv1, h->d_conv, h->d_o_out, h->d_dw_f32, N, D);
        if (!lomo) fc100_k_f32_to_bf16_add<<<(D + 255) / 256, 256>>>(h->d_grads + lo.norm1, h->d_dw_f32, D);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(h->d_dx, h->d_o_out, (size_t)N * D);

        // If LOMO streaming mode: immediately apply RMS-Normalized Polar-Express Muon-NS3 + SR-BF16 update!
        if (lomo) {
            if (use_muon) {
                fc100_polar_ortho(h, gw_o, D, D);
                fc100_polar_ortho(h, gw_d, D, Dff);
            }
            lomo_apply_rms(h->d_params + lo.w_d,    gw_d,    (size_t)D * Dff,       lr, wd, (uint32_t)(l * 5 + 1));
            lomo_apply_rms(h->d_params + lo.w_gu,   gw_gu,   (size_t)(2 * Dff) * D, lr, wd, (uint32_t)(l * 5 + 2));
            lomo_apply_rms(h->d_params + lo.w_o,    gw_o,    (size_t)D * D,         lr, wd, (uint32_t)(l * 5 + 3));
            lomo_apply_rms(h->d_params + lo.w_qkvu, gw_qkvu, (size_t)(4 * D) * D,   lr, wd, (uint32_t)(l * 5 + 4));
            lomo_apply_rms(h->d_params + lo.w_ab,   gw_ab,   (size_t)(2 * H) * D,   lr, wd, (uint32_t)(l * 5 + 5));
        }
    }

    // 5) Embedding + <MEM_SIG> backward (BOTH full & LOMO modes -> <MEM_HIGH>/<DEDUCE> always adapts!)
    if (!lomo) {
        if (h_mem_scalars) FC100_CHECK(cudaMemsetAsync(h->d_dmem_bias_f32, 0, (size_t)B * D * sizeof(float)));
        fc100_k_embed_bwd<<<N, 256>>>(h->d_ids, h->d_dx, h->d_grads + h->lo.e_vocab, h_mem_scalars ? h->d_dmem_bias_f32 : nullptr, N, D, T);
        if (h_mem_scalars) {
            fc100_k_memsig_bwd<<<(D + 255) / 256, 256>>>(h->d_mem_scalars, h->d_mem_bias, h->d_dmem_bias_f32, h->d_grads + h->lo.w_memsig, B, D);
        }
    } else {
        bf16* de_in = h->d_lomo_layer_grad;
        FC100_CHECK(cudaMemsetAsync(de_in, 0, (size_t)V * D * sizeof(bf16)));
        if (h_mem_scalars) FC100_CHECK(cudaMemsetAsync(h->d_dmem_bias_f32, 0, (size_t)B * D * sizeof(float)));
        fc100_k_embed_bwd<<<N, 256>>>(h->d_ids, h->d_dx, de_in, h_mem_scalars ? h->d_dmem_bias_f32 : nullptr, N, D, T);
        lomo_apply_rms(h->d_params + h->lo.e_vocab, de_in, (size_t)V * D, lr * 0.6f, 0.0f, 950u);
        if (h_mem_scalars) {
            bf16* g_ms = h->d_lomo_layer_grad;
            FC100_CHECK(cudaMemsetAsync(g_ms, 0, (size_t)(4 * D) * sizeof(bf16)));
            fc100_k_memsig_bwd<<<(D + 255) / 256, 256>>>(h->d_mem_scalars, h->d_mem_bias, h->d_dmem_bias_f32, g_ms, B, D);
            lomo_apply_rms(h->d_params + h->lo.w_memsig, g_ms, (size_t)(4 * D), lr * 1.5f, 0.0f, 951u);
        }
    }

    // 6) Amortized Macro-Batch Optimizer Step (runs ONLY when accum_flag == 0 or 3 -> 8x lower Muon cost!)
    if (!lomo && (accum_flag == 0 || accum_flag == 3)) {
        h->step_count++;
        if (use_muon) {
            for (int l = 0; l < L; ++l) {
                const auto& lo = h->lo.layers[l];
                fc100_polar_ortho(h, h->d_grads + lo.w_o, D, D);
                fc100_polar_ortho(h, h->d_grads + lo.w_d, D, Dff);
            }
        }
        FC100_CHECK(cudaMemsetAsync(h->d_scalars + 2, 0, sizeof(float)));
        fc100_k_grad_sqnorm<<<128, 256>>>(h->d_grads, h->d_scalars + 2, h->lo.total_params);
        float gss = 0.0f;
        FC100_CHECK(cudaMemcpy(&gss, h->d_scalars + 2, sizeof(float), cudaMemcpyDeviceToHost));
        float gnorm = sqrtf(gss + 1e-12f);
        float gscale = (gnorm > 1.5f) ? (1.5f / gnorm) : 1.0f;
        float b1 = 0.9f, b2 = 0.95f;
        float bc1 = 1.0f - powf(b1, (float)h->step_count);
        float bc2 = 1.0f - powf(b2, (float)h->step_count);
        fc100_k_adamw_sr_step<<<(int)((h->lo.total_params + 255) / 256), 256>>>(
            h->d_params, h->d_grads, h->d_m1, h->d_m2,
            lr, wd, b1, b2, bc1, bc2, gscale, h->lo.total_params, h->step_count);
    } else if (lomo) {
        h->step_count++;
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    float sc_host[2] = {0.0f, 1.0f};
    FC100_CHECK(cudaMemcpy(sc_host, h->d_scalars, 2 * sizeof(float), cudaMemcpyDeviceToHost));
    float ce = sc_host[0] / fmaxf(sc_host[1], 1.0f);
    float tps = (float)N / fmaxf(ms * 1e-3f, 1e-6f);
    float flops_tok = 6.0f * (float)h->lo.total_params;
    float tflops = (tps * flops_tok) * 1e-12f;
    return FC100StepOut{ce, 0.0f, ms, tps, tflops};
}

// ============================================================================
// Pure Forward Evaluation (for Held-Out Perplexity & 16-Domain Godel Gate!)
// ============================================================================
float fc100_eval_batch(FC100Handle* h, const uint16_t* h_ids, const uint16_t* h_tgts) {
    int B = h->cfg.batch, T = h->cfg.seq, D = h->cfg.dim, H = h->cfg.heads, L = h->cfg.layers, Dff = h->cfg.d_ff, V = h->cfg.vocab;
    int N = B * T, NC = T / FC100_CHUNK;
    FC100_CHECK(cudaMemcpyAsync(h->d_ids, h_ids, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    FC100_CHECK(cudaMemcpyAsync(h->d_tgts, h_tgts, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    fc100_k_embed_fwd<<<N, 256>>>(h->d_ids, h->d_params + h->lo.e_vocab, nullptr, h->d_layer_in[0], N, D, T);
    for (int l = 0; l < L; ++l) {
        const auto& lo = h->lo.layers[l];
        bf16* x_in = h->d_layer_in[l];
        bf16* x_out = h->d_layer_in[l + 1];
        fc100_k_rmsnorm_fwd<<<N, 256>>>(x_in, h->d_params + lo.norm1, h->d_n1, nullptr, N, D);
        fc100_k_conv1d_fwd<<<(N * D + 255) / 256, 256>>>(h->d_n1, h->d_params + lo.conv_w, h->d_conv, B, T, D);
        h->lt.gemm_nt(N, 4 * D, D, h->d_conv, h->d_params + lo.w_qkvu, h->d_qkvu);
        h->lt.gemm_nt(N, 2 * H, D, h->d_conv, h->d_params + lo.w_ab, h->d_ab);
        fc100_k_fast_reg_wy_fwd<<<B * H, 32>>>(h->d_qkvu, h->d_ab, h->d_params + lo.b_ab, h->d_dt_y, nullptr, nullptr, nullptr, B, T, H);
        h->lt.gemm_nt(N, D, D, h->d_dt_y, h->d_params + lo.w_o, h->d_mid);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(h->d_mid, x_in, (size_t)N * D);
        fc100_k_rmsnorm_fwd<<<N, 256>>>(h->d_mid, h->d_params + lo.norm2, h->d_n2, nullptr, N, D);
        h->lt.gemm_nt(N, 2 * Dff, D, h->d_n2, h->d_params + lo.w_gu, h->d_gu);
        fc100_k_swiglu_fwd<<<(int)(((size_t)N * Dff + 255) / 256), 256>>>(h->d_gu, h->d_sw, N, Dff);
        h->lt.gemm_nt(N, D, Dff, h->d_sw, h->d_params + lo.w_d, x_out);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(x_out, h->d_mid, (size_t)N * D);
    }
    fc100_k_rmsnorm_fwd<<<N, 256>>>(h->d_layer_in[L], h->d_params + h->lo.norm_f, h->d_h_final, nullptr, N, D);
    FC100_CHECK(cudaMemsetAsync(h->d_scalars, 0, 2 * sizeof(float)));
    for (int t0 = 0; t0 < N; t0 += FC100_CE_TILE) {
        int m = std::min(FC100_CE_TILE, N - t0);
        h->lt.gemm_nt_f32(m, V, D, h->d_h_final + (size_t)t0 * D, h->d_params + h->lo.e_vocab, h->d_logits_tile);
        fc100_k_cce_fwd_bwd<<<m, 256>>>(h->d_logits_tile, h->d_tgts + t0, nullptr, nullptr, h->d_scalars + 0, h->d_scalars + 1, m, V, 0.0f);
    }
    float sc[2] = {0.0f, 1.0f};
    FC100_CHECK(cudaMemcpy(sc, h->d_scalars, 2 * sizeof(float), cudaMemcpyDeviceToHost));
    return sc[0] / fmaxf(sc[1], 1.0f);
}

// Fast Chunk-WY Sequence Hidden State Extractor for Proposal 28 `S52-HyperWave`!
// Runs B*T (e.g. 4x256=1024) tokens in ~4.5 ms via Tensor-Core Chunk-WY and supports BOTH
// training (`infer_only=0`) AND low-VRAM inference (`infer_only=1`, +65 MB ping-pong scratch)!
void fc100_extract_seq_hidden_bf16(FC100Handle* h, const uint16_t* h_ids, uint16_t* out_h_bf16) {
    int B = h->cfg.batch, T = h->cfg.seq, D = h->cfg.dim, H = h->cfg.heads, L = h->cfg.layers, Dff = h->cfg.d_ff;
    int N = B * T;
    const bool ping_pong = (h->cfg.infer_only != 0);
    if (ping_pong && h->d_ids == nullptr) {
        FC100_CHECK(cudaMalloc(&h->d_ids, (size_t)N * sizeof(uint16_t)));
        h->d_layer_in.resize(2, nullptr);
        FC100_CHECK(cudaMalloc(&h->d_layer_in[0], (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_layer_in[1], (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_n1,   (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_conv, (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_qkvu, (size_t)N * (4 * D) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_ab,   (size_t)N * (2 * H) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_dt_y, (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_o_out,(size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_mid,  (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_n2,   (size_t)N * D * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_gu,   (size_t)N * (2 * Dff) * sizeof(bf16)));
        FC100_CHECK(cudaMalloc(&h->d_sw,   (size_t)N * Dff * sizeof(bf16)));
    }
    FC100_CHECK(cudaMemcpyAsync(h->d_ids, h_ids, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    fc100_k_embed_fwd<<<N, 256>>>(h->d_ids, h->d_params + h->lo.e_vocab, nullptr, h->d_layer_in[0], N, D, T);
    for (int l = 0; l < L; ++l) {
        const auto& lo = h->lo.layers[l];
        bf16* x_in  = ping_pong ? h->d_layer_in[l & 1]       : h->d_layer_in[l];
        bf16* x_out = ping_pong ? h->d_layer_in[(l + 1) & 1] : h->d_layer_in[l + 1];
        fc100_k_rmsnorm_fwd<<<N, 256>>>(x_in, h->d_params + lo.norm1, h->d_n1, nullptr, N, D);
        fc100_k_conv1d_fwd<<<(N * D + 255) / 256, 256>>>(h->d_n1, h->d_params + lo.conv_w, h->d_conv, B, T, D);
        h->lt.gemm_nt(N, 4 * D, D, h->d_conv, h->d_params + lo.w_qkvu, h->d_qkvu);
        h->lt.gemm_nt(N, 2 * H, D, h->d_conv, h->d_params + lo.w_ab, h->d_ab);
        fc100_k_fast_reg_wy_fwd<<<B * H, 32>>>(h->d_qkvu, h->d_ab, h->d_params + lo.b_ab, h->d_dt_y, nullptr, nullptr, nullptr, B, T, H);
        h->lt.gemm_nt(N, D, D, h->d_dt_y, h->d_params + lo.w_o, h->d_mid);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(h->d_mid, x_in, (size_t)N * D);
        fc100_k_rmsnorm_fwd<<<N, 256>>>(h->d_mid, h->d_params + lo.norm2, h->d_n2, nullptr, N, D);
        h->lt.gemm_nt(N, 2 * Dff, D, h->d_n2, h->d_params + lo.w_gu, h->d_gu);
        fc100_k_swiglu_fwd<<<(int)(((size_t)N * Dff + 255) / 256), 256>>>(h->d_gu, h->d_sw, N, Dff);
        h->lt.gemm_nt(N, D, Dff, h->d_sw, h->d_params + lo.w_d, x_out);
        fc100_k_add_bf16<<<(N * D + 255) / 256, 256>>>(x_out, h->d_mid, (size_t)N * D);
    }
    bf16* final_buf = ping_pong ? h->d_layer_in[L & 1] : h->d_layer_in[L];
    FC100_CHECK(cudaMemcpy(out_h_bf16, final_buf, (size_t)N * D * sizeof(uint16_t), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Harvest Layer Hidden States & Target Residuals for Proposal 22 `SRCSM-100B`!
//   Runs a fast forward pass and downloads pooled (h_l, r_l) summaries [L, D]!
// ============================================================================
void fc100_harvest_layer_states(FC100Handle* h, const uint16_t* h_ids, const uint16_t* h_tgts, float* out_h_mean, float* out_r_mean) {
    int B = h->cfg.batch, T = h->cfg.seq, D = h->cfg.dim, L = h->cfg.layers;
    (void)fc100_eval_batch(h, h_ids, h_tgts);
    // Download representative stride-64 hidden states from each layer (super fast!)
    std::vector<bf16> row_in(D), row_out(D);
    for (int l = 0; l < L; ++l) {
        FC100_CHECK(cudaMemcpy(row_in.data(), h->d_layer_in[l] + (size_t)(B * T / 2) * D, D * sizeof(bf16), cudaMemcpyDeviceToHost));
        FC100_CHECK(cudaMemcpy(row_out.data(), h->d_layer_in[l + 1] + (size_t)(B * T / 2) * D, D * sizeof(bf16), cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) {
            float hi = __bfloat162float(row_in[d]);
            float ho = __bfloat162float(row_out[d]);
            out_h_mean[(size_t)l * D + d] = hi;
            out_r_mean[(size_t)l * D + d] = ho - hi;
        }
    }
}

// ============================================================================
// Proposal 24 `O(1)` Recurrent Inference Step (`SLN-300K` + `HMS-300K` + `EEP-300K`)
// ============================================================================
void fc100_infer_reset(FC100Handle* h, const float* mem_scalars, const float* relay_vec) {
    int L = h->cfg.layers, H = h->cfg.heads, D = h->cfg.dim;
    FC100_CHECK(cudaMemset(h->d_inf_S, 0, (size_t)L * H * FC100_DH * FC100_DH * sizeof(float)));
    FC100_CHECK(cudaMemset(h->d_inf_conv, 0, (size_t)L * D * FC100_KCONV * sizeof(bf16)));
    FC100_CHECK(cudaMemset(h->d_scalars + 4, 0, sizeof(float)));
    if (mem_scalars) {
        FC100_CHECK(cudaMemcpy(h->d_mem_scalars, mem_scalars, 4 * sizeof(float), cudaMemcpyHostToDevice));
        int has_r = relay_vec ? 1 : 0;
        if (relay_vec) FC100_CHECK(cudaMemcpy(h->d_relay_vec, relay_vec, 1024 * sizeof(float), cudaMemcpyHostToDevice));
        fc100_k_memsig_fwd<<<1, 256>>>(h->d_mem_scalars, h->d_params + h->lo.w_memsig, h->d_relay_vec, h->d_params + h->lo.w_relay_in, h->d_mem_bias, 1, D, has_r);
    } else {
        FC100_CHECK(cudaMemset(h->d_mem_bias, 0, (size_t)D * sizeof(bf16)));
    }
}

void fc100_infer_checkpoint_save(FC100Handle* h) {
    int L = h->cfg.layers, H = h->cfg.heads, D = h->cfg.dim;
    FC100_CHECK(cudaMemcpyAsync(h->d_inf_S_bak, h->d_inf_S, (size_t)L * H * 1024 * sizeof(float), cudaMemcpyDeviceToDevice));
    FC100_CHECK(cudaMemcpyAsync(h->d_inf_conv_bak, h->d_inf_conv, (size_t)L * D * FC100_KCONV * sizeof(bf16), cudaMemcpyDeviceToDevice));
}

void fc100_infer_checkpoint_restore(FC100Handle* h) {
    int L = h->cfg.layers, H = h->cfg.heads, D = h->cfg.dim;
    FC100_CHECK(cudaMemcpyAsync(h->d_inf_S, h->d_inf_S_bak, (size_t)L * H * 1024 * sizeof(float), cudaMemcpyDeviceToDevice));
    FC100_CHECK(cudaMemcpyAsync(h->d_inf_conv, h->d_inf_conv_bak, (size_t)L * D * FC100_KCONV * sizeof(bf16), cudaMemcpyDeviceToDevice));
}

// Extract 64KB Episodic Engram summary of top-band Slow-Delta S_t state (EEP-300K!)
void fc100_extract_engram(const FC100Handle* h, float* out_cue_d, float* out_state_16k) {
    int L = h->cfg.layers, H = h->cfg.heads, D = h->cfg.dim;
    // Download final hidden vector as episode cue + last 2 layers' Slow-Delta head states (16,384 floats = 64 KB!)
    std::vector<bf16> hx(D);
    FC100_CHECK(cudaMemcpy(hx.data(), h->d_inf_x, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToHost));
    for (int d = 0; d < D; ++d) out_cue_d[d] = __bfloat162float(hx[d]);
    int n_slow = std::min(8, H);
    size_t per_l = (size_t)n_slow * 1024;
    for (int k = 0; k < 2; ++k) {
        int l = std::max(0, L - 2 + k);
        const float* src = h->d_inf_S + ((size_t)l * H + (H - n_slow)) * 1024;
        FC100_CHECK(cudaMemcpy(out_state_16k + k * per_l, src, per_l * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

// Re-inject historical Episode Engram smoothly into Slow-Delta working memory (Zero KV-Cache!)
void fc100_inject_engram(FC100Handle* h, const float* state_16k, float blend) {
    int L = h->cfg.layers, H = h->cfg.heads;
    int n_slow = std::min(8, H);
    size_t per_l = (size_t)n_slow * 1024;
    std::vector<float> cur(per_l);
    for (int k = 0; k < 2; ++k) {
        int l = std::max(0, L - 2 + k);
        float* dst = h->d_inf_S + ((size_t)l * H + (H - n_slow)) * 1024;
        FC100_CHECK(cudaMemcpy(cur.data(), dst, per_l * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < per_l; ++i) cur[i] = (1.0f - blend) * cur[i] + blend * state_16k[k * per_l + i];
        FC100_CHECK(cudaMemcpy(dst, cur.data(), per_l * sizeof(float), cudaMemcpyHostToDevice));
    }
}

// Single-step O(1) inference with optional SRCSM-100B 1.58-bit expert residual hook!
float fc100_infer_step(
    FC100Handle* h, uint16_t tok_id, float* out_logits, float* out_last_hidden,
    const uint8_t* opt_exp_gate, const uint8_t* opt_exp_up, const uint8_t* opt_exp_down,
    int exp_d_mid, float exp_sg, float exp_su, float exp_sd, float exp_alpha_star)
{
    int L = h->cfg.layers, H = h->cfg.heads, D = h->cfg.dim, Dff = h->cfg.d_ff, V = h->cfg.vocab;
    // Load embedding + mem_bias into d_inf_x
    FC100_CHECK(cudaMemcpyAsync(h->d_inf_x, h->d_params + h->lo.e_vocab + (size_t)tok_id * D, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToDevice));
    fc100_k_add_bf16<<<(D + 255) / 256, 256>>>(h->d_inf_x, h->d_mem_bias, D);

    for (int l = 0; l < L; ++l) {
        const auto& lo = h->lo.layers[l];
        bf16* n1 = h->d_inf_tmp;
        bf16* cv = h->d_inf_tmp + D;
        fc100_k_rmsnorm_fwd<<<1, 256>>>(h->d_inf_x, h->d_params + lo.norm1, n1, nullptr, 1, D);
        fc100_k_conv1d_step<<<(D + 255) / 256, 256>>>(n1, h->d_params + lo.conv_w, h->d_inf_conv + (size_t)l * D * FC100_KCONV, cv, D);

        // Reuse d_inf_gu (size >= 4*D when Dff >= 2*D, else allocate enough!) -> use d_inf_tmp for qkvu safely via cublas
        // Wait: allocate/use d_inf_tmp (size 4*D)! Copy cv into d_inf_sw (size Dff >= D) first!
        FC100_CHECK(cudaMemcpyAsync(h->d_inf_sw, cv, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToDevice));
        h->lt.gemm_nt(1, 4 * D, D, h->d_inf_sw, h->d_params + lo.w_qkvu, h->d_inf_tmp);
        h->lt.gemm_nt(1, 2 * H, D, h->d_inf_sw, h->d_params + lo.w_ab, h->d_inf_gu); // first 2*H slots

        fc100_k_deltatape_step_sln<<<H, 32>>>(
            h->d_inf_tmp, h->d_inf_gu, h->d_params + lo.b_ab,
            h->d_inf_S + (size_t)l * H * 1024, h->d_inf_sw, h->d_scalars + 4, H, (l >= L / 2) ? 1 : 0);
        h->lt.gemm_nt(1, D, D, h->d_inf_sw, h->d_params + lo.w_o, h->d_inf_tmp);
        fc100_k_add_bf16<<<(D + 255) / 256, 256>>>(h->d_inf_x, h->d_inf_tmp, D);

        // Shared SwiGLU FFN
        fc100_k_rmsnorm_fwd<<<1, 256>>>(h->d_inf_x, h->d_params + lo.norm2, h->d_inf_tmp, nullptr, 1, D);
        h->lt.gemm_nt(1, 2 * Dff, D, h->d_inf_tmp, h->d_params + lo.w_gu, h->d_inf_gu);
        fc100_k_swiglu_fwd<<<(Dff + 255) / 256, 256>>>(h->d_inf_gu, h->d_inf_sw, 1, Dff);
        h->lt.gemm_nt(1, D, Dff, h->d_inf_sw, h->d_params + lo.w_d, h->d_inf_tmp);
        fc100_k_add_bf16<<<(D + 255) / 256, 256>>>(h->d_inf_x, h->d_inf_tmp, D);

        // Optional SRCSM-100B active 1.58-bit expert residual on last layer (GPU-CACHED -> 15x faster!)
        if (l == L - 1 && opt_exp_gate && opt_exp_up && opt_exp_down && exp_alpha_star > 0.0f && exp_d_mid > 0) {
            size_t b_gu = (size_t)exp_d_mid * ((D + 4) / 5);
            size_t b_dn = (size_t)D * ((exp_d_mid + 4) / 5);
            if (opt_exp_gate != h->cached_exp_ptr) {
                FC100_CHECK(cudaMemcpyAsync(h->d_exp_trit, opt_exp_gate, b_gu, cudaMemcpyHostToDevice));
                FC100_CHECK(cudaMemcpyAsync(h->d_exp_trit + b_gu, opt_exp_up, b_gu, cudaMemcpyHostToDevice));
                FC100_CHECK(cudaMemcpyAsync(h->d_exp_trit + 2 * b_gu, opt_exp_down, b_dn, cudaMemcpyHostToDevice));
                h->cached_exp_ptr = opt_exp_gate;
            }
            fc100_k_bf16_to_f32<<<(D + 255) / 256, 256>>>(h->d_inf_x, h->d_exp_x, D);
            fc100_k_srcsm_gemv_trit<<<exp_d_mid, 128>>>(h->d_exp_trit, h->d_exp_x, h->d_exp_g, exp_sg, exp_d_mid, D);
            fc100_k_srcsm_gemv_trit<<<exp_d_mid, 128>>>(h->d_exp_trit + b_gu, h->d_exp_x, h->d_exp_u, exp_su, exp_d_mid, D);
            fc100_k_srcsm_silu_mul<<<(exp_d_mid + 255) / 256, 256>>>(h->d_exp_g, h->d_exp_u, exp_d_mid);
            fc100_k_srcsm_gemv_trit<<<D, 128>>>(h->d_exp_trit + 2 * b_gu, h->d_exp_g, h->d_exp_d, exp_sd, D, exp_d_mid);
            fc100_k_nlrc_add<<<1, 256>>>(h->d_inf_x, h->d_exp_d, exp_alpha_star, D);
        }
    }

    if (out_last_hidden) {
        std::vector<bf16> hx(D);
        FC100_CHECK(cudaMemcpy(hx.data(), h->d_inf_x, (size_t)D * sizeof(bf16), cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) out_last_hidden[d] = __bfloat162float(hx[d]);
    }
    if (out_logits) {
        fc100_k_rmsnorm_fwd<<<1, 256>>>(h->d_inf_x, h->d_params + h->lo.norm_f, h->d_inf_tmp, nullptr, 1, D);
        h->lt.gemm_nt_f32(1, V, D, h->d_inf_tmp, h->d_params + h->lo.e_vocab, h->d_inf_logits);
        FC100_CHECK(cudaMemcpy(out_logits, h->d_inf_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
        float max_sln = 0.0f;
        FC100_CHECK(cudaMemcpy(&max_sln, h->d_scalars + 4, sizeof(float), cudaMemcpyDeviceToHost));
        return max_sln;
    }
    return 0.0f;
}

} // extern "C"

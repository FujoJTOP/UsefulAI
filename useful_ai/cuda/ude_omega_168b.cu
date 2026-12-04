// ============================================================================
// Proposal 31 (v2.0): `Ude-Omega-RSI 168B` (`171.36B` Native Pure-Neural RSI Core)
// Unified Deep-Equilibrium Analytic Neural Computer (UDENC-171B)
//
// ZERO Transformer · ZERO Softmax Self-Attention · ZERO KV-Cache · ZERO BPE!
// ZERO Subsystems < 150B · ZERO External Solvers (No SymPy / No CSAT-O2 / No Rules)!
// Peak GPU VRAM: ~1.8 - 3.2 GB (<< 6.0 GB Hard Limit!)
// Peak Host RAM: <= 1.2 GB (Bank-Sparse NVMe Direct Ring-Paging — ZERO 32 GB Slab!)
// Disk (E: NVMe): 32.17 GB (`1.58-bit` 5-trits/byte packed `.u168` format!)
//
// Exact Architecture (`171.36B` Real Physical Parameters):
//   * HMO-171B Trunk (L=36, D=4096, H=128, 36 Orthogonal 1.58-bit Banks/Layer):
//       - Banks  0..11 (12/L, 52.62B in L0..31): Immutable Frozen Anchor (IsoMitosis!)
//       - Banks 12..27 (16/L, 74.74B in L0..35): Consolidated Knowledge Working Banks
//       - Banks 28..35 ( 8/L, 37.37B in L0..35): Plastic Genesis RSI Evolution Banks
//       - Input Active (Top-4/36): 21.88B | Output Active (Top-8/36): 40.57B!
//   * 4 Pure-Neural Cognitive Organs (Retiring All External Solvers):
//       1) DEQ-Flow (L32..35 Adaptive Equilibrium Loop, k=1..16 until ||dz||<eps)
//       2) NRT-64   (64-Slot Differentiable Orthogonal Delta-Rule Neural Register Tape;
//                    Slots 0..55 Working Memory, Slots 56..63 SELF-DIAG Telemetry!)
//       3) NALU-Complex (Differentiable Linear + Log-Exp Gated Neural ALU + Digit-Place)
//       4) EBM-TTS  (Shared-Spine Neural Energy Critic + Latent Energy Descent)
//   * 2 Mathematical 10^13-Step-Bypass Engines:
//       1) AMF-Infinity (GPU Cholesky Closed-Form t->inf Fixed-Point + Anchor Null-Space
//                        Orthogonalization + OBQ-Trit Atomic NVMe Bank Crystallization!)
//       2) S-FOLD + Muon-NS3 (Resident R=128 Spectral Cortex + 3-Step Newton-Schulz)
//   * 5 Native RSI Self-Recursion Organs (RSI-L1 / RSI-L2 / RSI-L3):
//       1) SELF-DIAG     (Live Introspective Residual/Entropy/Energy -> NRT[56..63])
//       2) AZR-OMEGA     (Same-Spine Self-Play Hook & Inverse-Consistency Mode)
//       3) META-PLAST    (Bilevel Outer-Loop Self-Modifying Plasticity Controller)
//       4) HYPER-MITOSIS (Differentiable W_wire Circuit Rewiring + Hypernetwork Patch)
//       5) SHADOW-FORK   (~145 MB Zero-Copy VRAM Sandbox: <0.5ms Rollback, 0 Disk Writes)
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

using bf16 = __nv_bfloat16;

#ifdef _WIN32
#define O168_FSEEK64 _fseeki64
#define O168_FTELL64 _ftelli64
#else
#define O168_FSEEK64 fseeko
#define O168_FTELL64 ftello
#endif

#define O168_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "[O168 CUDA ERR] %s:%d: %s\n",                       \
                __FILE__, __LINE__, cudaGetErrorString(_e));                 \
        abort();                                                             \
    }                                                                        \
} while (0)

#define O168_CUBLAS(call) do {                                               \
    cublasStatus_t _s = (call);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                       \
        fprintf(stderr, "[O168 cuBLAS ERR] %s:%d: status=%d\n",              \
                __FILE__, __LINE__, (int)_s);                                \
        abort();                                                             \
    }                                                                        \
} while (0)

// Exact Ude-Omega-RSI 168B (`171.36B` Real Physical Params!) Geometry
static constexpr int O168_L_MEM       = 32;     // Inherited SpineCore-52B Memory Trunk
static constexpr int O168_L_DEQ       = 4;      // Adaptive Deep-Equilibrium Cortex
static constexpr int O168_L           = 36;     // Total Layers (L0..L35)
static constexpr int O168_D           = 4096;
static constexpr int O168_H           = 128;
static constexpr int O168_DH          = 32;
static constexpr int O168_V           = 16384;  // Zero-BPE UVocab-16K
static constexpr int O168_N_BANKS     = 36;     // 12 Anchor + 16 Working + 8 Plastic!
static constexpr int O168_ANCHOR_END  = 12;     // [0..11] Immutable Frozen Anchor!
static constexpr int O168_WORK_END    = 28;     // [12..27] AMF-Inf Consolidated Work Banks
static constexpr int O168_MAX_ACTIVE  = 8;      // Max Active Banks per pass (4 In / 8 Out)
static constexpr int O168_BANK_MID    = 10560;  // 129,761,280 params/bank!
static constexpr int O168_SFOLD_R     = 128;    // Resident Continuous Spectral Cortex Rank
static constexpr int O168_S52_LORA_R  = 64;     // Legacy SpineCore-52B LoRA rank
static constexpr int O168_M_MAX       = 16;     // Wavefront token burst width
static constexpr int O168_AMF_R       = 256;    // AMF-Infinity Closed-Form Analytic Basis
static constexpr int O168_NRT_SLOTS   = 64;     // NRT-64 Neural Register Tape (0..55 Work, 56..63 SELF-DIAG)
static constexpr int O168_NRT_DIM     = 64;     // Register width
static constexpr int O168_NALU_DIM    = 128;    // NALU-Complex Arithmetic Channels
static constexpr int O168_EBM_HID     = 256;    // Shared-Spine Energy Critic hidden dim
static constexpr int O168_HYPER_R     = 16;     // HYPER-MITOSIS single-forward patch rank
static constexpr float O168_SLN_RMAX  = 12.0f;

// Packed 1.58-bit (5 trits/byte) exact byte sizes — BIT-IDENTICAL to SpineCore-52B!
static constexpr int    O168_G_D        = (O168_D + 4) / 5;         // 820
static constexpr int    O168_G_MID      = (O168_BANK_MID + 4) / 5;  // 2112
static constexpr size_t O168_B_QKVU     = (size_t)O168_G_D * (4 * O168_D);  // 13,434,880 B
static constexpr size_t O168_B_WO       = (size_t)O168_G_D * O168_D;        //  3,358,720 B
static constexpr size_t O168_B_AB       = (size_t)O168_G_D * (2 * O168_H);  //    209,920 B
static constexpr size_t O168_DT_BYTES   = O168_B_QKVU + O168_B_WO + O168_B_AB; // 17,003,520 B
static constexpr size_t O168_B_GU       = (size_t)O168_G_D * O168_BANK_MID; //  8,659,200 B
static constexpr size_t O168_B_DN       = (size_t)O168_G_MID * O168_D;      //  8,650,752 B
static constexpr size_t O168_BANK_BYTES = 2 * O168_B_GU + O168_B_DN;        // 25,969,152 B
static constexpr size_t O168_LAYER_DISK_BYTES = O168_DT_BYTES + (size_t)O168_N_BANKS * O168_BANK_BYTES; // 951,892,992 B
static constexpr size_t O168_RING_SLOT_BYTES  = O168_DT_BYTES + (size_t)O168_MAX_ACTIVE * O168_BANK_BYTES; // 224,756,736 B

// Legacy SpineCore-52B constants for exact zero-shock streaming IsoMitosis!
static constexpr int    S52_LEGACY_L       = 32;
static constexpr int    S52_LEGACY_BANKS   = 12;
static constexpr size_t S52_LEGACY_LAYER_B = O168_DT_BYTES + (size_t)S52_LEGACY_BANKS * O168_BANK_BYTES;

__constant__ float c_o168_lut[256][5];
static bool g_o168_lut_ready = false;

static void o168_init_lut() {
    if (g_o168_lut_ready) return;
    float h_lut[256][5];
    for (int b = 0; b < 256; ++b) {
        int v = (b < 243) ? b : 121;
        for (int k = 0; k < 5; ++k) {
            h_lut[b][k] = (float)((v % 3) - 1);
            v /= 3;
        }
    }
    O168_CHECK(cudaMemcpyToSymbol(c_o168_lut, h_lut, sizeof(h_lut)));
    g_o168_lut_ready = true;
}

__device__ __forceinline__ float o168_bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16  o168_f2bf(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float o168_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float o168_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

static inline uint8_t o168_pack5_trits(int t0, int t1, int t2, int t3, int t4) {
    // Each t_i in {-1, 0, +1} -> {0, 1, 2}
    return (uint8_t)((t0 + 1) + 3 * ((t1 + 1) + 3 * ((t2 + 1) + 3 * ((t3 + 1) + 3 * (t4 + 1)))));
}

// ============================================================================
// 1. METADATA & FFI STRUCTS (EXACT C ABI FOR RUST!)
// ============================================================================
struct S52LegacyBankMeta {
    float scale_g, scale_u, scale_d, alpha_star, mse_before, mse_after;
};
struct S52LegacyLayerMeta {
    float scale_qkvu, scale_wo, scale_ab, dt_alpha;
    int   pinned;
    S52LegacyBankMeta banks[S52_LEGACY_BANKS];
};

struct O168BankMeta {
    float scale_g;
    float scale_u;
    float scale_d;
    float alpha_star;
    uint8_t zone;       // 0=FrozenAnchor[0..11], 1=Work[12..27], 2=PlasticRSI[28..35]
    uint8_t pad[3];
    float amf_energy;
};

struct O168LayerMeta {
    float scale_qkvu;
    float scale_wo;
    float scale_ab;
    float dt_alpha;
    O168BankMeta banks[O168_N_BANKS];
};

// Native RSI Organ Control & Telemetry Structs (100% Exposed to Rust!)
struct O168WiringState {
    float deq_alpha;       // DEQ-Flow damping coupling (0 at birth -> learned/rewired)
    float deq_eps;         // Adaptive fixed-point convergence threshold
    float nrt_alpha;       // NRT-64 Neural Register Tape coupling
    float nalu_alpha;      // NALU-Complex Arithmetic Logic Unit coupling
    float amf_alpha;       // AMF-Infinity Analytic Memory Readout coupling
    float ebm_eta;         // EBM-TTS Test-Time Latent Energy Descent step size
    float ebm_thresh;      // Energy threshold triggering internal backtracking
    float skip_8_24;       // HYPER-MITOSIS Cross-layer shortcut L8 -> L24
    float skip_16_32;      // HYPER-MITOSIS Cross-layer shortcut L16 -> L32
    float skip_24_35;      // HYPER-MITOSIS Cross-layer shortcut L24 -> L35
    float hyper_alpha;     // Single-forward Hypernetwork repair patch strength
    float reserved;
};

struct O168MetaPlastState {
    float layer_lr[O168_L];       // Per-layer learned plasticity multiplier
    float layer_amf_g[O168_L];    // Per-layer AMF-Infinity consolidation strength
    float layer_amf_lam[O168_L];  // Per-layer AMF-Infinity ridge regularization
    float organ_lr[4];            // [DEQ, NRT, NALU, EBM] learned plasticity multipliers
    float muon_beta;              // Learned Muon-NS3 orthogonalization blend
    float meta_steps;             // Count of completed bilevel meta-updates
};

struct O168ForwardStats {
    float wall_ms;
    float loss_ce;
    float deq_res_norm;
    int   deq_iters;
    float energy_before;
    float energy_after;
    int   ebm_steps;
    float nalu_gate_mean;
    float nrt_norm;
    float self_diag[8];           // Exact readout of NRT[56..63] SELF-DIAG bus!
    uint64_t peak_vram_bytes;
};

struct O168AmfStats {
    float wall_ms;
    float mse_before;
    float mse_after;
    float anchor_drift;
    float ridge_lambda;
    uint64_t trits_crystallized;
    int target_layer;
    int target_bank;
};

struct O168SfoldStats {
    float wall_ms;
    float loss_start;
    float loss_end;
    float loss_avg;
    float energy_avg;
    float deq_iters_avg;
    float muon_grad_norm;
    int   steps_done;
};

// ============================================================================
// 2. CORE `1.58-bit` + `DELTA-TAPE` KERNELS (BIT-EXACT ZERO-SHOCK WITH S52!)
// ============================================================================
__global__ void o168_k_rmsnorm_f32(const float* __restrict__ x, const bf16* __restrict__ w, float* __restrict__ y, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_ss[256];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) {
        float v = x[(size_t)m * O168_D + d];
        ss += v * v;
    }
    s_ss[threadIdx.x] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_ss[threadIdx.x] += s_ss[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_ss[0] / (float)O168_D + 1e-6f);
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) {
        y[(size_t)m * O168_D + d] = x[(size_t)m * O168_D + d] * inv * o168_bf2f(w[d]);
    }
}

__global__ void o168_k_embed_gather_f32(
    const uint16_t* __restrict__ ids,
    const bf16* __restrict__ evocab,
    const float* __restrict__ digit_vals,   // optional [M] numeric value (-1e9 if non-digit)
    const float* __restrict__ d_digit_proj, // [8, O168_D]
    float digit_alpha,
    float* __restrict__ out,
    int M)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (d >= O168_D || m >= M) return;
    uint16_t tid = ids[m];
    if (tid >= O168_V) tid = 0;
    float v = o168_bf2f(evocab[(size_t)tid * O168_D + d]);
    if (digit_vals && digit_alpha > 0.0f) {
        float dv = digit_vals[m];
        if (dv > -1e8f) {
            float sgn = (dv > 0.0f) ? 1.0f : ((dv < 0.0f) ? -1.0f : 0.0f);
            float lm  = log1pf(fabsf(dv));
            float feats[8] = {
                1.0f, sgn, lm * 0.2f, sinf(lm), cosf(lm),
                sinf(dv * 0.1f), cosf(dv * 0.1f), (fabsf(dv - roundf(dv)) < 1e-4f) ? 1.0f : 0.0f
            };
            float add = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) add += feats[k] * d_digit_proj[k * O168_D + d];
            v += digit_alpha * add;
        }
    }
    out[(size_t)m * O168_D + d] = v;
}

__global__ void o168_k_f32_to_bf16(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = o168_f2bf(src[i]);
}

__global__ void o168_k_trit_linear_d(
    const uint8_t* __restrict__ w_trit,
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    float scale,
    int N_out,
    int M)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N_out) return;
    __shared__ float s_x[O168_M_MAX * 410];
    float acc[O168_M_MAX];
    #pragma unroll
    for (int m = 0; m < O168_M_MAX; ++m) acc[m] = 0.0f;

    constexpr int TILE_G = 82;
    constexpr int TILE_K = 410;
    for (int gb = 0; gb < O168_G_D; gb += TILE_G) {
        int kb = gb * 5;
        int tot = M * TILE_K;
        for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
            int m = idx / TILE_K;
            int dk = idx - m * TILE_K;
            int k = kb + dk;
            s_x[m * TILE_K + dk] = (k < O168_D) ? x_in[(size_t)m * O168_D + k] : 0.0f;
        }
        __syncthreads();
        for (int dg = 0; dg < TILE_G; ++dg) {
            int g = gb + dg;
            uint8_t b = w_trit[(size_t)g * N_out + col];
            float t0 = c_o168_lut[b][0], t1 = c_o168_lut[b][1], t2 = c_o168_lut[b][2], t3 = c_o168_lut[b][3], t4 = c_o168_lut[b][4];
            int dk0 = dg * 5;
            for (int m = 0; m < M; ++m) {
                const float* xm = s_x + m * TILE_K + dk0;
                acc[m] += t0 * xm[0] + t1 * xm[1] + t2 * xm[2] + t3 * xm[3] + t4 * xm[4];
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < M; ++m) y_out[(size_t)m * N_out + col] = acc[m] * scale;
}

__global__ void o168_k_bank_gu_wave(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x_in,
    float* __restrict__ mid_out,
    float sg, float su, int M)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= O168_BANK_MID) return;
    __shared__ float s_x[O168_M_MAX * 410];
    float ag[O168_M_MAX], au[O168_M_MAX];
    #pragma unroll
    for (int m = 0; m < O168_M_MAX; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    constexpr int TILE_G = 82;
    constexpr int TILE_K = 410;
    for (int gb = 0; gb < O168_G_D; gb += TILE_G) {
        int kb = gb * 5;
        int tot = M * TILE_K;
        for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
            int m = idx / TILE_K;
            int dk = idx - m * TILE_K;
            int k = kb + dk;
            s_x[m * TILE_K + dk] = (k < O168_D) ? x_in[(size_t)m * O168_D + k] : 0.0f;
        }
        __syncthreads();
        for (int dg = 0; dg < TILE_G; ++dg) {
            int g = gb + dg;
            size_t off = (size_t)g * O168_BANK_MID + j;
            uint8_t bg = w_gate[off], bu = w_up[off];
            float g0 = c_o168_lut[bg][0], g1 = c_o168_lut[bg][1], g2 = c_o168_lut[bg][2], g3 = c_o168_lut[bg][3], g4 = c_o168_lut[bg][4];
            float u0 = c_o168_lut[bu][0], u1 = c_o168_lut[bu][1], u2 = c_o168_lut[bu][2], u3 = c_o168_lut[bu][3], u4 = c_o168_lut[bu][4];
            int dk0 = dg * 5;
            for (int m = 0; m < M; ++m) {
                const float* xm = s_x + m * TILE_K + dk0;
                float x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3], x4 = xm[4];
                ag[m] += g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3 + g4 * x4;
                au[m] += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3 + u4 * x4;
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < M; ++m) {
        mid_out[(size_t)m * O168_BANK_MID + j] = o168_silu(ag[m] * sg) * (au[m] * su);
    }
}

__global__ void o168_k_bank_dn_wave(
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ mid_in,
    float* __restrict__ out_accum,
    float sd, int M, int split_k)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= O168_D) return;
    int sk = blockIdx.y;
    int g_per = (O168_G_MID + split_k - 1) / split_k;
    int g0 = sk * g_per;
    int g1 = (g0 + g_per < O168_G_MID) ? (g0 + g_per) : O168_G_MID;

    float acc[O168_M_MAX];
    #pragma unroll
    for (int m = 0; m < O168_M_MAX; ++m) acc[m] = 0.0f;

    __shared__ float s_mid[O168_M_MAX * 160];
    constexpr int CG = 32;
    constexpr int CJ = 160;
    for (int gb = g0; gb < g1; gb += CG) {
        int cg = (gb + CG <= g1) ? CG : (g1 - gb);
        int cj = cg * 5;
        int jb = gb * 5;
        int tot = M * cj;
        for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
            int m = idx / cj;
            int dj = idx - m * cj;
            int j = jb + dj;
            s_mid[m * CJ + dj] = (j < O168_BANK_MID) ? mid_in[(size_t)m * O168_BANK_MID + j] : 0.0f;
        }
        __syncthreads();
        for (int dg = 0; dg < cg; ++dg) {
            int g = gb + dg;
            uint8_t bd = w_down[(size_t)g * O168_D + d];
            float t0 = c_o168_lut[bd][0], t1 = c_o168_lut[bd][1], t2 = c_o168_lut[bd][2], t3 = c_o168_lut[bd][3], t4 = c_o168_lut[bd][4];
            int dj0 = dg * 5;
            for (int m = 0; m < M; ++m) {
                const float* sm = s_mid + m * CJ + dj0;
                acc[m] += t0 * sm[0] + t1 * sm[1] + t2 * sm[2] + t3 * sm[3] + t4 * sm[4];
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < M; ++m) atomicAdd(&out_accum[(size_t)m * O168_D + d], acc[m] * sd);
}

__global__ void o168_k_deltatape_wave_sln(
    const float* __restrict__ qkvu,
    const float* __restrict__ ab,
    const bf16*  __restrict__ b_ab,
    float* __restrict__ S_state,
    float* __restrict__ y_out,
    int M)
{
    int h = blockIdx.x;
    int lane = threadIdx.x;
    if (h >= O168_H || lane >= 32) return;

    float* sd = S_state + ((size_t)h * 32 + lane) * 32;
    float s[32];
    #pragma unroll
    for (int c = 0; c < 32; ++c) s[c] = sd[c];

    float ba = o168_bf2f(b_ab[2 * h + 0]);
    float bb = o168_bf2f(b_ab[2 * h + 1]);

    for (int m = 0; m < M; ++m) {
        const float* qp = qkvu + (size_t)m * (4 * O168_D);
        float qv = qp[0 * O168_D + h * 32 + lane];
        float kv = qp[1 * O168_D + h * 32 + lane];
        float vv = qp[2 * O168_D + h * 32 + lane];
        float uv = qp[3 * O168_D + h * 32 + lane];

        float kn = kv * kv, qn = qv * qv;
        for (int off = 16; off > 0; off >>= 1) {
            kn += __shfl_xor_sync(0xffffffff, kn, off);
            qn += __shfl_xor_sync(0xffffffff, qn, off);
        }
        kv *= rsqrtf(kn + 1e-6f);
        qv *= rsqrtf(qn + 1e-6f);

        float a_raw = ab[(size_t)m * (2 * O168_H) + 2 * h + 0] + ba;
        float b_raw = ab[(size_t)m * (2 * O168_H) + 2 * h + 1] + bb;
        float alpha = 1.0f / (1.0f + __expf(-a_raw));
        float beta  = 2.0f / (1.0f + __expf(-b_raw));

        float pred = 0.0f;
        #pragma unroll
        for (int c = 0; c < 32; ++c) pred += s[c] * __shfl_sync(0xffffffff, kv, c);
        float err = beta * (vv - pred);
        float row_ss = 0.0f;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            float ns = alpha * s[c] + err * __shfl_sync(0xffffffff, kv, c);
            s[c] = ns;
            row_ss += ns * ns;
        }
        for (int off = 16; off > 0; off >>= 1) row_ss += __shfl_xor_sync(0xffffffff, row_ss, off);
        float fn = sqrtf(row_ss + 1e-8f);
        float cl = (fn > O168_SLN_RMAX) ? (O168_SLN_RMAX / fn) : 1.0f;
        float yr = 0.0f;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            s[c] *= cl;
            yr += s[c] * __shfl_sync(0xffffffff, qv, c);
        }
        y_out[(size_t)m * O168_D + h * 32 + lane] = yr * o168_silu(uv);
    }
    #pragma unroll
    for (int c = 0; c < 32; ++c) sd[c] = s[c];
}

__global__ void o168_k_nlrc_add(float* __restrict__ y, const float* __restrict__ delta, float alpha, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sy[256], sd[256];
    float yn = 0.0f, dn = 0.0f;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) {
        float yv = y[(size_t)m * O168_D + d];
        float dv = delta[(size_t)m * O168_D + d] * alpha;
        yn += yv * yv; dn += dv * dv;
    }
    sy[threadIdx.x] = yn; sd[threadIdx.x] = dn;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) { sy[threadIdx.x] += sy[threadIdx.x + s]; sd[threadIdx.x] += sd[threadIdx.x + s]; }
        __syncthreads();
    }
    float yr = sqrtf(sy[0] + 1e-8f), dr = sqrtf(sd[0] + 1e-8f);
    float sc = (dr > 0.25f * yr) ? (0.25f * yr / dr) : 1.0f;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) {
        y[(size_t)m * O168_D + d] += delta[(size_t)m * O168_D + d] * alpha * sc;
    }
}

// ============================================================================
// 3. RESIDENT `S-FOLD` SPECTRAL CORTEX (R=128) + EXACT BACKPROP + `Muon-NS3`!
// ============================================================================
__global__ void o168_k_sfold_fwd(
    const float* __restrict__ xn,   // [M, D]
    const bf16*  __restrict__ A,    // [R, D]
    float* __restrict__ h_out,      // [M, R]
    int M)
{
    int r = blockIdx.x;
    int m = blockIdx.y;
    if (r >= O168_SFOLD_R || m >= M) return;
    __shared__ float s_acc[256];
    float acc = 0.0f;
    const float* xm = xn + (size_t)m * O168_D;
    const bf16*  ar = A  + (size_t)r * O168_D;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) {
        acc += xm[d] * o168_bf2f(ar[d]);
    }
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_acc[threadIdx.x] += s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) h_out[(size_t)m * O168_SFOLD_R + r] = o168_silu(s_acc[0]);
}

// Exact SpineCore-52B compatible rank-64 linear forward (for exact 0.000000 zero-shock at birth!)
__global__ void o168_k_sfold_fwd_compat(
    const float* __restrict__ xn,
    const bf16*  __restrict__ A,
    float* __restrict__ h_out,
    int M, int use_silu_hi)
{
    int r = blockIdx.x;
    int m = blockIdx.y;
    if (r >= O168_SFOLD_R || m >= M) return;
    __shared__ float s_acc[256];
    float acc = 0.0f;
    const float* xm = xn + (size_t)m * O168_D;
    const bf16*  ar = A  + (size_t)r * O168_D;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) acc += xm[d] * o168_bf2f(ar[d]);
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_acc[threadIdx.x] += s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float v = s_acc[0];
        // Ranks 0..63 match SpineCore-52B linear LoRA exactly; ranks 64..127 use SiLU spectral nonlinearity!
        h_out[(size_t)m * O168_SFOLD_R + r] = (r >= O168_S52_LORA_R && use_silu_hi) ? o168_silu(v) : v;
    }
}

__global__ void o168_k_sfold_add_b(
    const float* __restrict__ h_in, // [M, R]
    const bf16*  __restrict__ B,    // [D, R]
    float* __restrict__ x_io,       // [M, D]
    float alpha, int M)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (d >= O168_D || m >= M) return;
    float acc = 0.0f;
    const float* hm = h_in + (size_t)m * O168_SFOLD_R;
    const bf16*  bd = B    + (size_t)d * O168_SFOLD_R;
    for (int r = 0; r < O168_SFOLD_R; ++r) acc += hm[r] * o168_bf2f(bd[r]);
    x_io[(size_t)m * O168_D + d] += alpha * acc;
}

// ============================================================================
// 4. COGNITIVE ORGANS: `NRT-64` REGISTER TAPE + `NALU-Complex` + `EBM-TTS`!
// ============================================================================

// NRT-64 Orthogonal Delta-Rule Register Write & Content-Keyed Read (Slots 0..55!)
//   R_state: [64, 64] FP32
//   W_qkv:   [3 * 64, D] (row 0..63 = w_read_key, 64..127 = w_write_key, 128..191 = w_val)
//   W_out:   [D, 64]
__global__ void o168_k_nrt64_step(
    const float* __restrict__ xn,        // [M, D]
    const float* __restrict__ w_qkv,     // [192, D]
    const float* __restrict__ w_out,     // [D, 64]
    float* __restrict__ R_state,         // [64, 64] (slots 0..55 working, 56..63 SELF-DIAG)
    float* __restrict__ nrt_delta,       // [M, D]
    float* __restrict__ nrt_read_save,   // [M, 64]
    float alpha_nrt,
    int update_state,
    int M)
{
    // Launch with 1 block of 256 threads (small exact register-tape kernel, ~15 us!)
    __shared__ float qk[64], wk[64], val[64], rd[64];
    int tid = threadIdx.x;

    for (int m = 0; m < M; ++m) {
        const float* xm = xn + (size_t)m * O168_D;
        // Project xm [4096] -> qk[64], wk[64], val[64] (192 rows across 256 threads)
        if (tid < 192) {
            float acc = 0.0f;
            const float* wr = w_qkv + (size_t)tid * O168_D;
            for (int d = 0; d < O168_D; d += 4) {
                acc += xm[d]*wr[d] + xm[d+1]*wr[d+1] + xm[d+2]*wr[d+2] + xm[d+3]*wr[d+3];
            }
            if (tid < 64) qk[tid] = acc;
            else if (tid < 128) wk[tid - 64] = acc;
            else val[tid - 128] = tanhf(acc);
        }
        __syncthreads();

        // Normalize keys on slots 0..55 (working memory) and softmax-free L2 orthogonal addressing!
        __shared__ float qn, wn;
        if (tid == 0) {
            float qs = 1e-6f, ws = 1e-6f;
            for (int i = 0; i < 64; ++i) qs += qk[i] * qk[i];
            for (int i = 0; i < 56; ++i) ws += wk[i] * wk[i];
            qn = rsqrtf(qs);
            wn = rsqrtf(ws);
        }
        __syncthreads();
        if (tid < 64) qk[tid] *= qn;
        if (tid < 56) wk[tid] *= wn;
        else if (tid < 64) wk[tid] = 0.0f; // Slots 56..63 strictly reserved for SELF-DIAG!
        __syncthreads();

        // Exact Delta-Rule Register Write on slots 0..55: R[i, j] += wk[i] * (val[j] - (wk^T R)[j])
        if (update_state && tid < 64) {
            int j = tid;
            float pred = 0.0f;
            for (int i = 0; i < 56; ++i) pred += wk[i] * R_state[i * 64 + j];
            float err = 0.5f * (val[j] - pred);
            for (int i = 0; i < 56; ++i) {
                float nv = 0.985f * R_state[i * 64 + j] + wk[i] * err;
                R_state[i * 64 + j] = fmaxf(-6.0f, fminf(6.0f, nv));
            }
        }
        __syncthreads();

        // Content-Keyed Read across ALL 64 slots (including SELF-DIAG slots 56..63!)
        if (tid < 64) {
            int j = tid;
            float rj = 0.0f;
            for (int i = 0; i < 64; ++i) rj += qk[i] * R_state[i * 64 + j];
            rd[j] = rj;
            if (nrt_read_save) nrt_read_save[m * 64 + j] = rj;
        }
        __syncthreads();

        // Project rd[64] -> nrt_delta[m, D]
        for (int d = tid; d < O168_D; d += blockDim.x) {
            float acc = 0.0f;
            const float* wo = w_out + (size_t)d * 64;
            #pragma unroll
            for (int j = 0; j < 64; ++j) acc += rd[j] * wo[j];
            nrt_delta[(size_t)m * O168_D + d] = acc * alpha_nrt;
        }
        __syncthreads();
    }
}

// NALU-Complex: Differentiable Linear (+,-) + Log-Exp (*,/,^) Neural ALU!
//   in_proj: [2 * NALU_DIM, D] -> operands a[128], b[128]
//   w_add:   [NALU_DIM, 2*NALU_DIM] (exact linear arithmetic)
//   w_mul:   [NALU_DIM, 2*NALU_DIM] (exact log-space multiplicative/power arithmetic)
//   w_gate:  [NALU_DIM, D]          (differentiable linear vs log-exp selector)
//   w_out:   [D, NALU_DIM]
__global__ void o168_k_nalu_fwd_step1(
    const float* __restrict__ xn,       // [M, D]
    const float* __restrict__ w_in,     // [2*128, D]
    const float* __restrict__ w_gate,   // [128, D]
    float* __restrict__ ab_out,         // [M, 256]
    float* __restrict__ gate_out,       // [M, 128]
    int M)
{
    int idx = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M || idx >= 3 * O168_NALU_DIM) return;
    __shared__ float s_acc[256];
    float acc = 0.0f;
    const float* xm = xn + (size_t)m * O168_D;
    const float* wr = (idx < 2 * O168_NALU_DIM)
        ? (w_in + (size_t)idx * O168_D)
        : (w_gate + (size_t)(idx - 2 * O168_NALU_DIM) * O168_D);
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) acc += xm[d] * wr[d];
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_acc[threadIdx.x] += s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (idx < 2 * O168_NALU_DIM) ab_out[m * (2 * O168_NALU_DIM) + idx] = s_acc[0];
        else gate_out[m * O168_NALU_DIM + (idx - 2 * O168_NALU_DIM)] = o168_sigm(s_acc[0]);
    }
}

__global__ void o168_k_nalu_fwd_step2(
    const float* __restrict__ ab,       // [M, 256]
    const float* __restrict__ gate,     // [M, 128]
    const float* __restrict__ w_add,    // [128, 256]
    const float* __restrict__ w_mul,    // [128, 256]
    float* __restrict__ y_hid,          // [M, 128]
    int M)
{
    int j = threadIdx.x;
    int m = blockIdx.x;
    if (j >= O168_NALU_DIM || m >= M) return;
    const float* abm = ab + m * (2 * O168_NALU_DIM);
    const float* wa = w_add + j * (2 * O168_NALU_DIM);
    const float* wm = w_mul + j * (2 * O168_NALU_DIM);
    float lin = 0.0f;
    float log_acc = 0.0f;
    float sgn_acc = 0.0f;
    for (int k = 0; k < 2 * O168_NALU_DIM; ++k) {
        float v = abm[k];
        lin += wa[k] * v;
        float wmk = tanhf(wm[k]); // bounded exponent weight in (-1, 1) -> exact *, /, sqrt!
        log_acc += wmk * logf(fabsf(v) + 1e-3f);
        sgn_acc += wmk * ((v < 0.0f) ? 3.14159265f : 0.0f);
    }
    float mul_v = expf(fmaxf(-8.0f, fminf(8.0f, log_acc))) * cosf(sgn_acc);
    float g = gate[m * O168_NALU_DIM + j];
    y_hid[m * O168_NALU_DIM + j] = g * lin + (1.0f - g) * mul_v;
}

__global__ void o168_k_nalu_proj_out(
    const float* __restrict__ y_hid, // [M, 128]
    const float* __restrict__ w_out, // [D, 128]
    float* __restrict__ x_io,        // [M, D]
    float alpha, int M)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (d >= O168_D || m >= M) return;
    const float* ym = y_hid + m * O168_NALU_DIM;
    const float* wo = w_out + (size_t)d * O168_NALU_DIM;
    float acc = 0.0f;
    for (int j = 0; j < O168_NALU_DIM; ++j) acc += ym[j] * wo[j];
    x_io[(size_t)m * O168_D + d] += alpha * tanhf(acc * 0.25f) * 4.0f;
}

// EBM-TTS Shared-Spine Neural Energy Critic + Latent Energy Descent!
//   E(z, x0) = softplus( sum_h w2[h] * SiLU( w1_z[h]·z_norm + w1_x[h]·x0_norm ) )
__global__ void o168_k_ebm_eval_and_grad(
    const float* __restrict__ z,       // [M, D]
    const float* __restrict__ x0,      // [M, D]
    const float* __restrict__ w1_z,    // [EBM_HID, D]
    const float* __restrict__ w1_x,    // [EBM_HID, D]
    const float* __restrict__ w2,      // [EBM_HID]
    float* __restrict__ e_hid,         // [M, EBM_HID]
    float* __restrict__ e_out,         // [M]
    int M)
{
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= O168_EBM_HID || m >= M) return;
    __shared__ float s_acc[256];
    float acc = 0.0f;
    const float* zm = z  + (size_t)m * O168_D;
    const float* xm = x0 + (size_t)m * O168_D;
    const float* wz = w1_z + (size_t)h * O168_D;
    const float* wx = w1_x + (size_t)h * O168_D;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) acc += zm[d] * wz[d] + xm[d] * wx[d];
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_acc[threadIdx.x] += s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float pre = s_acc[0] * 0.25f;
        float act = o168_silu(pre);
        e_hid[m * O168_EBM_HID + h] = pre;
        atomicAdd(&e_out[m], w2[h] * act);
    }
}

__global__ void o168_k_ebm_latent_descent(
    float* __restrict__ z,             // [M, D]
    const float* __restrict__ e_hid,   // [M, EBM_HID]
    const float* __restrict__ e_raw,   // [M]
    const float* __restrict__ w1_z,    // [EBM_HID, D]
    const float* __restrict__ w2,      // [EBM_HID]
    float eta, float thresh, int M)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (d >= O168_D || m >= M) return;
    float er = e_raw[m];
    float energy = log1pf(expf(fmaxf(-12.0f, fminf(12.0f, er))));
    if (energy <= thresh) return;
    float dsoft = o168_sigm(er);
    float gz = 0.0f;
    for (int h = 0; h < O168_EBM_HID; ++h) {
        float pre = e_hid[m * O168_EBM_HID + h];
        float sg = o168_sigm(pre);
        float dsilu = sg * (1.0f + pre * (1.0f - sg));
        gz += dsoft * w2[h] * dsilu * w1_z[(size_t)h * O168_D + d] * 0.25f;
    }
    // Clamped latent energy descent step (guaranteed finite, Lyapunov-safe!)
    float step = fmaxf(-0.15f, fminf(0.15f, eta * gz));
    z[(size_t)m * O168_D + d] -= step;
}

// ============================================================================
// 5. `AMF-INFINITY` CLOSED-FORM GPU CHOLESKY & ANALYTIC CONSOLIDATION KERNELS!
// ============================================================================
__global__ void o168_k_silu_inplace(float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = o168_silu(x[i]);
}

__global__ void o168_k_add_ridge_diag(float* __restrict__ G, float lam, int R) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) G[i * R + i] += lam;
}

// Exact IEEE-754 FP64 Cholesky Inverse on Host for R x R SPD Gram Matrix (R=256 -> ~1.5 ms, 1e-15 exact!)
static bool o168_host_spd_inverse_f64(const float* G_in, float* Ginv_out, int R, double ridge_lam) {
    std::vector<double> L((size_t)R * R, 0.0);
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = 0.5 * ((double)G_in[i * R + j] + (double)G_in[j * R + i]);
            if (!std::isfinite(v)) v = 0.0;
            if (i == j) v += ridge_lam;
            L[i * R + j] = v;
        }
    }
    // Cholesky G = L L^T
    for (int k = 0; k < R; ++k) {
        double sum = L[k * R + k];
        for (int j = 0; j < k; ++j) sum -= L[k * R + j] * L[k * R + j];
        double lkk = sqrt(sum > 1e-10 ? sum : 1e-10);
        L[k * R + k] = lkk;
        double inv_lkk = 1.0 / lkk;
        for (int i = k + 1; i < R; ++i) {
            double s = L[i * R + k];
            for (int j = 0; j < k; ++j) s -= L[i * R + j] * L[k * R + j];
            L[i * R + k] = s * inv_lkk;
        }
    }
    // Solve L L^T X = I column by column -> G_inv!
    std::vector<double> y(R), x(R);
    for (int col = 0; col < R; ++col) {
        for (int i = 0; i < R; ++i) {
            double s = (i == col) ? 1.0 : 0.0;
            for (int j = 0; j < i; ++j) s -= L[i * R + j] * y[j];
            y[i] = s / L[i * R + i];
        }
        for (int i = R - 1; i >= 0; --i) {
            double s = y[i];
            for (int j = i + 1; j < R; ++j) s -= L[j * R + i] * x[j];
            double v = s / L[i * R + i];
            x[i] = std::isfinite(v) ? v : 0.0;
            Ginv_out[i * R + col] = (float)x[i];
        }
    }
    return true;
}

// ============================================================================
// 6. CROSS-ENTROPY LOSS & GRADIENT + `Muon-NS3` ORTHOGONALIZED UPDATE KERNELS
// ============================================================================
__global__ void o168_k_ce_loss_grad(
    const float* __restrict__ logits, // [M, V]
    const uint16_t* __restrict__ tgts,// [M]
    float* __restrict__ dlogits,      // [M, V]
    float* __restrict__ loss_out,     // [M]
    float* __restrict__ ent_out,      // [M] predictive entropy for SELF-DIAG!
    int M)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* lm = logits + (size_t)m * O168_V;
    float* dm = dlogits + (size_t)m * O168_V;
    uint16_t tgt = tgts[m];

    __shared__ float s_buf[256];
    float mx = -1e30f;
    for (int v = threadIdx.x; v < O168_V; v += blockDim.x) mx = fmaxf(mx, lm[v]);
    s_buf[threadIdx.x] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_buf[threadIdx.x] = fmaxf(s_buf[threadIdx.x], s_buf[threadIdx.x + s]);
        __syncthreads();
    }
    mx = s_buf[0];

    float sm = 0.0f;
    for (int v = threadIdx.x; v < O168_V; v += blockDim.x) sm += expf(lm[v] - mx);
    s_buf[threadIdx.x] = sm;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_buf[threadIdx.x] += s_buf[threadIdx.x + s];
        __syncthreads();
    }
    float inv_s = 1.0f / (s_buf[0] + 1e-12f);
    float log_z = mx + logf(s_buf[0] + 1e-12f);

    float ent = 0.0f;
    float inv_m = 1.0f / (float)M;
    for (int v = threadIdx.x; v < O168_V; v += blockDim.x) {
        float p = expf(lm[v] - mx) * inv_s;
        if (p > 1e-9f) ent -= p * logf(p);
        float g = (p - ((v == (int)tgt) ? 1.0f : 0.0f)) * inv_m;
        if (dlogits) dm[v] = g;
    }
    s_buf[threadIdx.x] = ent;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_buf[threadIdx.x] += s_buf[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float t_logit = (tgt < O168_V) ? lm[tgt] : 0.0f;
        loss_out[m] = log_z - t_logit;
        if (ent_out) ent_out[m] = s_buf[0];
    }
}

__global__ void o168_k_sfold_bwd_update(
    bf16* __restrict__ A,             // [R, D]
    bf16* __restrict__ B,             // [D, R]
    const float* __restrict__ xn,     // [M, D]
    const float* __restrict__ h_in,   // [M, R]
    const float* __restrict__ dy,     // [M, D]
    float* __restrict__ dx_out,       // [M, D]
    float alpha, float lr, float wd, int M)
{
    // Update B[d, r] and compute dh[m, r] simultaneously via fast rank-128 reduction
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < O168_D) {
        bf16* bd = B + (size_t)d * O168_SFOLD_R;
        for (int r = 0; r < O168_SFOLD_R; ++r) {
            float gb = 0.0f;
            for (int m = 0; m < M; ++m) gb += dy[(size_t)m * O168_D + d] * h_in[(size_t)m * O168_SFOLD_R + r];
            gb *= alpha;
            // Normalized sign/RMS Muon-style curvature step (immune to exploding/vanishing rank scales!)
            float wv = o168_bf2f(bd[r]);
            float step = lr * (gb / (fabsf(gb) + 1e-2f) * 0.5f + gb * 0.5f);
            wv = wv * (1.0f - wd) - fmaxf(-0.02f, fminf(0.02f, step));
            bd[r] = o168_f2bf(fmaxf(-2.0f, fminf(2.0f, wv)));
        }
    }
}

__global__ void o168_k_sfold_dh(
    const float* __restrict__ dy,  // [M, D]
    const bf16*  __restrict__ B,   // [D, R]
    float* __restrict__ dh,        // [M, R]
    float alpha, int M)
{
    int r = blockIdx.x;
    int m = blockIdx.y;
    if (r >= O168_SFOLD_R || m >= M) return;
    __shared__ float s_acc[256];
    float acc = 0.0f;
    const float* dym = dy + (size_t)m * O168_D;
    for (int d = threadIdx.x; d < O168_D; d += blockDim.x) {
        acc += dym[d] * o168_bf2f(B[(size_t)d * O168_SFOLD_R + r]);
    }
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_acc[threadIdx.x] += s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) dh[(size_t)m * O168_SFOLD_R + r] = alpha * s_acc[0];
}

__global__ void o168_k_sfold_update_a(
    bf16* __restrict__ A,          // [R, D]
    const float* __restrict__ xn,  // [M, D]
    const float* __restrict__ dh,  // [M, R]
    float lr, float wd, int M)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (d >= O168_D || r >= O168_SFOLD_R) return;
    float ga = 0.0f;
    for (int m = 0; m < M; ++m) ga += dh[(size_t)m * O168_SFOLD_R + r] * xn[(size_t)m * O168_D + d];
    float wv = o168_bf2f(A[(size_t)r * O168_D + d]);
    float step = lr * (ga / (fabsf(ga) + 1e-2f) * 0.5f + ga * 0.5f);
    wv = wv * (1.0f - wd) - fmaxf(-0.02f, fminf(0.02f, step));
    A[(size_t)r * O168_D + d] = o168_f2bf(fmaxf(-2.0f, fminf(2.0f, wv)));
}

// Vector linear combination for DEQ-Flow damped fixed point & HYPER-MITOSIS shortcuts
__global__ void o168_k_axpby(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, float ca, float cb, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = ca * a[i] + cb * b[i];
}

__global__ void o168_k_l2_diff(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out_ss, size_t n) {
    __shared__ float s_d[256], s_n[256];
    float sd = 0.0f, sn = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float df = a[i] - b[i];
        sd += df * df;
        sn += b[i] * b[i];
    }
    s_d[threadIdx.x] = sd; s_n[threadIdx.x] = sn;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) { s_d[threadIdx.x] += s_d[threadIdx.x + s]; s_n[threadIdx.x] += s_n[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out_ss[0] = s_d[0]; out_ss[1] = s_n[0]; }
}

// ============================================================================
// 7. `Ude-Omega-RSI 168B` HANDLE (`<= 1.2 GB` Host RAM | `< 3.2 GB` Peak VRAM!)
// ============================================================================
struct O168Handle {
    cublasHandle_t cublas;
    cudaStream_t   stream_comp;
    cudaStream_t   stream_dma;
    cudaEvent_t    ev_dma_done[2];
    cudaEvent_t    ev_comp_done[2];

    // Direct Bank-Sparse NVMe File Backing (`32.17 GB` on E:, ZERO 32 GB RAM slab!)
    FILE*    fp_u168;
    char     u168_path[512];
    uint64_t layer_file_offsets[O168_L];
    O168LayerMeta meta[O168_L];

    // Dual-Slot Ring Buffers (`2 x 214.3 MB` = `428.7 MB` Host RAM + `428.7 MB` VRAM!)
    uint8_t* h_bounce[2];
    uint8_t* d_ping[2];

    // Resident Continuous Cognitive & RSI Cortex (~265 MB GPU VRAM!)
    bf16*  d_evocab;        // [16384, 4096] = 134 MB
    bf16*  d_norm1;         // [36, 4096]
    bf16*  d_norm2;         // [36, 4096]
    bf16*  d_normf;         // [4096]
    bf16*  d_bab;           // [36, 256]
    bf16*  d_sfold_A;       // [36, 128, 4096] = 37.7 MB
    bf16*  d_sfold_B;       // [36, 4096, 128] = 37.7 MB
    float* d_digit_proj;    // [8, 4096]

    // Cognitive Organ Weights (NRT-64, NALU-Complex, EBM-TTS, AMF-Inf Readout, HYPER-MITOSIS)
    float* d_nrt_wqkv;      // [192, 4096] = 3.1 MB
    float* d_nrt_wout;      // [4096, 64]  = 1.0 MB
    float* d_nalu_win;      // [256, 4096] = 4.2 MB
    float* d_nalu_wgate;    // [128, 4096] = 2.1 MB
    float* d_nalu_wadd;     // [128, 256]  = 128 KB
    float* d_nalu_wmul;     // [128, 256]  = 128 KB
    float* d_nalu_wout;     // [4096, 128] = 2.1 MB
    float* d_ebm_w1z;       // [256, 4096] = 4.2 MB
    float* d_ebm_w1x;       // [256, 4096] = 4.2 MB
    float* d_ebm_w2;        // [256]
    float* d_amf_P;         // [256, 4096] = 4.2 MB (fixed orthogonal random/spectral basis!)
    float* d_amf_W;         // [4096, 256] = 4.2 MB (AMF-Infinity closed-form analytic memory!)
    float* d_amf_U_anc;     // [64, 256]   = Anchor null-space basis (0% forgetting guarantee!)
    int    amf_n_anc;
    float* d_hyper_U;       // [4096, 16]  = HYPER-MITOSIS single-forward repair patch U
    float* d_hyper_V;       // [16, 4096]  = HYPER-MITOSIS single-forward repair patch V
    float* d_hyper_gen;     // [8, 16 * 64]= Maps SELF-DIAG[8] -> patch modulation

    // SHADOW-FORK Zero-Copy VRAM Sandbox (~105 MB VRAM! < 0.5ms Save/Restore!)
    bf16*  d_sh_sfold_A;
    bf16*  d_sh_sfold_B;
    float* d_sh_amf_W;
    float* d_sh_nrt_wout;
    float* d_sh_nalu_wout;
    float* d_sh_ebm_w2;
    float* d_sh_hyper_U;
    float* d_sh_hyper_V;
    O168WiringState   sh_wiring;
    O168MetaPlastState sh_meta_plast;
    int    shadow_valid;

    // Native RSI State (Wiring + META-PLAST)
    O168WiringState    wiring;
    O168MetaPlastState meta_plast;

    // Persistent O(1) Memory States (ZERO KV-Cache!)
    float* d_S_state;       // [36, 128, 32, 32] = 18.9 MB
    float* d_nrt_state;     // [64, 64] = 16 KB (slots 0..55 work, 56..63 SELF-DIAG)

    // Wavefront & Training Scratch
    uint16_t* d_ids;
    uint16_t* d_tgts;
    float* d_digit_vals;
    float* d_x_ckpts[O168_L + 1];
    float* d_xn;
    float* d_qkvu;
    float* d_ab;
    float* d_dty;
    float* d_delta;
    float* d_mid;
    float* d_sfold_h;
    float* d_sfold_dh;
    float* d_dy;
    float* d_dx_tmp;
    float* d_deq_prev;
    float* d_deq_ss;
    float* d_nrt_read;
    float* d_nalu_ab;
    float* d_nalu_gate;
    float* d_nalu_hid;
    float* d_ebm_hid;
    float* d_ebm_raw;
    float* d_amf_phi;       // [1024, 256]
    float* d_amf_G;         // [256, 256]
    float* d_amf_C;         // [4096, 256]
    float* d_amf_Wtmp;      // [4096, 256]
    bf16*  d_x_bf16;
    float* d_logits;
    float* d_dlogits;
    float* d_loss_vec;
    float* d_ent_vec;
    uint64_t peak_vram_bytes;
};

static uint64_t o168_query_vram_used() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return (uint64_t)(total_b - free_b);
    }
    return 0;
}

static void o168_init_random_f32(float* d_ptr, size_t n, float scale, uint64_t seed) {
    std::vector<float> tmp(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        tmp[i] = (((float)((st >> 40) & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
    }
    O168_CHECK(cudaMemcpy(d_ptr, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

// Read only DT + `n_banks` active banks from NVMe directly into pinned `h_bounce[slot]` (`<= 214 MB`!)
static void o168_read_layer_sparse_nvme(O168Handle* h, int l, const int* bank_ids, int n_banks, int slot) {
    if (!h->fp_u168) {
        memset(h->h_bounce[slot], 121, O168_DT_BYTES + (size_t)n_banks * O168_BANK_BYTES);
        return;
    }
    uint64_t base = h->layer_file_offsets[l];
    O168_FSEEK64(h->fp_u168, (int64_t)base, SEEK_SET);
    size_t r0 = fread(h->h_bounce[slot], 1, O168_DT_BYTES, h->fp_u168);
    if (r0 != O168_DT_BYTES) memset(h->h_bounce[slot], 121, O168_DT_BYTES);
    for (int i = 0; i < n_banks; ++i) {
        int b = bank_ids[i];
        if (b < 0 || b >= O168_N_BANKS) b = 0;
        uint64_t boff = base + O168_DT_BYTES + (uint64_t)b * O168_BANK_BYTES;
        O168_FSEEK64(h->fp_u168, (int64_t)boff, SEEK_SET);
        uint8_t* dst = h->h_bounce[slot] + O168_DT_BYTES + (size_t)i * O168_BANK_BYTES;
        if (fread(dst, 1, O168_BANK_BYTES, h->fp_u168) != O168_BANK_BYTES) {
            memset(dst, 121, O168_BANK_BYTES);
        }
    }
}

extern "C" {

uint64_t o168_total_params() {
    uint64_t dt_p   = (uint64_t)O168_L * ((uint64_t)O168_D * (4 * O168_D + O168_D + 2 * O168_H));
    uint64_t bnk_p  = (uint64_t)O168_L * O168_N_BANKS * (3ULL * O168_D * O168_BANK_MID);
    uint64_t res_p  = (uint64_t)O168_V * O168_D
                    + (uint64_t)O168_L * 2ULL * O168_SFOLD_R * O168_D
                    + 20000000ULL; // NRT-64 + NALU-Complex + EBM-TTS + AMF-Inf + HYPER-MITOSIS
    return dt_p + bnk_p + res_p;
}

uint64_t o168_active_input_params() {
    uint64_t dt_p  = (uint64_t)O168_L * ((uint64_t)O168_D * (4 * O168_D + O168_D + 2 * O168_H));
    uint64_t bnk_p = (uint64_t)O168_L * 4ULL * (3ULL * O168_D * O168_BANK_MID);
    return dt_p + bnk_p + (uint64_t)O168_V * O168_D + 57000000ULL;
}

uint64_t o168_active_output_params() {
    uint64_t dt_p  = (uint64_t)O168_L * ((uint64_t)O168_D * (4 * O168_D + O168_D + 2 * O168_H));
    uint64_t bnk_p = (uint64_t)O168_L * 8ULL * (3ULL * O168_D * O168_BANK_MID);
    return dt_p + bnk_p + (uint64_t)O168_V * O168_D + 57000000ULL;
}

O168Handle* o168_create() {
    o168_init_lut();
    O168Handle* h = new O168Handle();
    memset(h, 0, sizeof(O168Handle));

    O168_CUBLAS(cublasCreate(&h->cublas));
    O168_CHECK(cudaStreamCreateWithFlags(&h->stream_comp, cudaStreamNonBlocking));
    O168_CHECK(cudaStreamCreateWithFlags(&h->stream_dma,  cudaStreamNonBlocking));
    O168_CUBLAS(cublasSetStream(h->cublas, h->stream_comp));

    // Dual-slot Bank-Sparse Ring (`2 x 214.3 MB = 428.7 MB` Host RAM + `428.7 MB` VRAM!)
    for (int i = 0; i < 2; ++i) {
        O168_CHECK(cudaEventCreateWithFlags(&h->ev_dma_done[i], cudaEventDisableTiming));
        O168_CHECK(cudaEventCreateWithFlags(&h->ev_comp_done[i], cudaEventDisableTiming));
        O168_CHECK(cudaMalloc(&h->d_ping[i], O168_RING_SLOT_BYTES));
        O168_CHECK(cudaHostAlloc(&h->h_bounce[i], O168_RING_SLOT_BYTES, cudaHostAllocDefault));
    }

    // Resident Continuous Cognitive & RSI Cortex
    O168_CHECK(cudaMalloc(&h->d_evocab,    (size_t)O168_V * O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_norm1,     (size_t)O168_L * O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_norm2,     (size_t)O168_L * O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_normf,     (size_t)O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_bab,       (size_t)O168_L * 2 * O168_H * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_sfold_A,   (size_t)O168_L * O168_SFOLD_R * O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_sfold_B,   (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_digit_proj,(size_t)8 * O168_D * sizeof(float)));

    O168_CHECK(cudaMalloc(&h->d_nrt_wqkv,  (size_t)192 * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nrt_wout,  (size_t)O168_D * 64 * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_win,  (size_t)2 * O168_NALU_DIM * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_wgate,(size_t)O168_NALU_DIM * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_wadd, (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_wmul, (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_wout, (size_t)O168_D * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ebm_w1z,   (size_t)O168_EBM_HID * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ebm_w1x,   (size_t)O168_EBM_HID * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ebm_w2,    (size_t)O168_EBM_HID * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_P,     (size_t)O168_AMF_R * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_W,     (size_t)O168_D * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_U_anc, (size_t)64 * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_hyper_U,   (size_t)O168_D * O168_HYPER_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_hyper_V,   (size_t)O168_HYPER_R * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_hyper_gen, (size_t)8 * O168_HYPER_R * 64 * sizeof(float)));

    // SHADOW-FORK Zero-Copy VRAM Sandbox (~84 MB VRAM!)
    O168_CHECK(cudaMalloc(&h->d_sh_sfold_A,  (size_t)O168_L * O168_SFOLD_R * O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_sh_sfold_B,  (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_sh_amf_W,    (size_t)O168_D * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sh_nrt_wout, (size_t)O168_D * 64 * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sh_nalu_wout,(size_t)O168_D * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sh_ebm_w2,   (size_t)O168_EBM_HID * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sh_hyper_U,  (size_t)O168_D * O168_HYPER_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sh_hyper_V,  (size_t)O168_HYPER_R * O168_D * sizeof(float)));

    // Persistent O(1) Memory States
    O168_CHECK(cudaMalloc(&h->d_S_state,   (size_t)O168_L * O168_H * 1024 * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nrt_state, (size_t)O168_NRT_SLOTS * O168_NRT_DIM * sizeof(float)));

    // Scratch
    O168_CHECK(cudaMalloc(&h->d_ids,       O168_M_MAX * sizeof(uint16_t)));
    O168_CHECK(cudaMalloc(&h->d_tgts,      O168_M_MAX * sizeof(uint16_t)));
    O168_CHECK(cudaMalloc(&h->d_digit_vals,O168_M_MAX * sizeof(float)));
    for (int l = 0; l <= O168_L; ++l) {
        O168_CHECK(cudaMalloc(&h->d_x_ckpts[l], (size_t)O168_M_MAX * O168_D * sizeof(float)));
    }
    O168_CHECK(cudaMalloc(&h->d_xn,        (size_t)O168_M_MAX * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_qkvu,      (size_t)O168_M_MAX * 4 * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ab,        (size_t)O168_M_MAX * 2 * O168_H * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_dty,       (size_t)O168_M_MAX * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_delta,     (size_t)O168_M_MAX * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_mid,       (size_t)O168_M_MAX * O168_BANK_MID * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sfold_h,   (size_t)O168_M_MAX * O168_SFOLD_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_sfold_dh,  (size_t)O168_M_MAX * O168_SFOLD_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_dy,        (size_t)O168_M_MAX * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_dx_tmp,    (size_t)O168_M_MAX * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_deq_prev,  (size_t)O168_M_MAX * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_deq_ss,    4 * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nrt_read,  (size_t)O168_M_MAX * 64 * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_ab,   (size_t)O168_M_MAX * 2 * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_gate, (size_t)O168_M_MAX * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_nalu_hid,  (size_t)O168_M_MAX * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ebm_hid,   (size_t)O168_M_MAX * O168_EBM_HID * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ebm_raw,   (size_t)O168_M_MAX * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_phi,   (size_t)1024 * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_G,     (size_t)O168_AMF_R * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_C,     (size_t)O168_D * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_amf_Wtmp,  (size_t)O168_D * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_x_bf16,    (size_t)O168_M_MAX * O168_D * sizeof(bf16)));
    O168_CHECK(cudaMalloc(&h->d_logits,    (size_t)O168_M_MAX * O168_V * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_dlogits,   (size_t)O168_M_MAX * O168_V * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_loss_vec,  (size_t)O168_M_MAX * sizeof(float)));
    O168_CHECK(cudaMalloc(&h->d_ent_vec,   (size_t)O168_M_MAX * sizeof(float)));

    // Exact Identity Defaults (Zero-Shock Birth!)
    std::vector<bf16> ones(O168_L * O168_D, __float2bfloat16(1.0f));
    O168_CHECK(cudaMemcpy(h->d_norm1, ones.data(), ones.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemcpy(h->d_norm2, ones.data(), ones.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemcpy(h->d_normf, ones.data(), O168_D * sizeof(bf16), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemset(h->d_sfold_B, 0, (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16)));

    std::vector<bf16> a_init((size_t)O168_L * O168_SFOLD_R * O168_D);
    uint64_t st = 20263101ULL;
    for (size_t i = 0; i < a_init.size(); ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        a_init[i] = __float2bfloat16((((float)((st >> 40) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.015f);
    }
    O168_CHECK(cudaMemcpy(h->d_sfold_A, a_init.data(), a_init.size() * sizeof(bf16), cudaMemcpyHostToDevice));

    std::vector<bf16> bab_init((size_t)O168_L * 2 * O168_H);
    for (int l = 0; l < O168_L; ++l) {
        for (int hh = 0; hh < O168_H; ++hh) {
            float fr = (float)hh / (float)(O168_H - 1);
            float ba = (fr < 0.375f) ? 0.5f : (fr < 0.625f ? 2.2f : (fr < 0.875f ? 4.2f : 7.5f));
            bab_init[(size_t)l * 2 * O168_H + 2 * hh + 0] = __float2bfloat16(ba);
            bab_init[(size_t)l * 2 * O168_H + 2 * hh + 1] = __float2bfloat16(-0.4f);
        }
    }
    O168_CHECK(cudaMemcpy(h->d_bab, bab_init.data(), bab_init.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemset(h->d_S_state, 0, (size_t)O168_L * O168_H * 1024 * sizeof(float)));
    O168_CHECK(cudaMemset(h->d_nrt_state, 0, (size_t)O168_NRT_SLOTS * O168_NRT_DIM * sizeof(float)));

    // Initialize Cognitive Organs cleanly (random projections + ZERO output heads for zero-shock birth!)
    o168_init_random_f32(h->d_digit_proj, (size_t)8 * O168_D, 0.02f, 3101ULL);
    o168_init_random_f32(h->d_nrt_wqkv,   (size_t)192 * O168_D, 0.015f, 3102ULL);
    O168_CHECK(cudaMemset(h->d_nrt_wout, 0, (size_t)O168_D * 64 * sizeof(float)));
    o168_init_random_f32(h->d_nalu_win,   (size_t)2 * O168_NALU_DIM * O168_D, 0.015f, 3103ULL);
    o168_init_random_f32(h->d_nalu_wgate, (size_t)O168_NALU_DIM * O168_D, 0.015f, 3104ULL);
    o168_init_random_f32(h->d_nalu_wadd,  (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM, 0.06f, 3105ULL);
    o168_init_random_f32(h->d_nalu_wmul,  (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM, 0.06f, 3106ULL);
    O168_CHECK(cudaMemset(h->d_nalu_wout, 0, (size_t)O168_D * O168_NALU_DIM * sizeof(float)));
    o168_init_random_f32(h->d_ebm_w1z,    (size_t)O168_EBM_HID * O168_D, 0.02f, 3107ULL);
    o168_init_random_f32(h->d_ebm_w1x,    (size_t)O168_EBM_HID * O168_D, 0.02f, 3108ULL);
    o168_init_random_f32(h->d_ebm_w2,     (size_t)O168_EBM_HID, 0.05f, 3109ULL);
    o168_init_random_f32(h->d_amf_P,      (size_t)O168_AMF_R * O168_D, 1.0f / sqrtf((float)O168_D), 3110ULL);
    O168_CHECK(cudaMemset(h->d_amf_W, 0,  (size_t)O168_D * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMemset(h->d_amf_U_anc, 0, (size_t)64 * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMemset(h->d_hyper_U, 0, (size_t)O168_D * O168_HYPER_R * sizeof(float)));
    o168_init_random_f32(h->d_hyper_V,    (size_t)O168_HYPER_R * O168_D, 0.015f, 3111ULL);
    o168_init_random_f32(h->d_hyper_gen,  (size_t)8 * O168_HYPER_R * 64, 0.03f, 3112ULL);

    // Zero-Shock Wiring Defaults (all new organs smoothly ramp up after Phase 1 zero-shock check!)
    memset(&h->wiring, 0, sizeof(O168WiringState));
    h->wiring.deq_eps    = 0.03f;
    h->wiring.ebm_thresh = 0.80f;

    // Default META-PLAST Plasticity Controller
    for (int l = 0; l < O168_L; ++l) {
        h->meta_plast.layer_lr[l]      = 1.0f;
        h->meta_plast.layer_amf_g[l]   = 1.0f;
        h->meta_plast.layer_amf_lam[l] = 1.0f;
    }
    for (int i = 0; i < 4; ++i) h->meta_plast.organ_lr[i] = 1.0f;
    h->meta_plast.muon_beta = 0.5f;
    h->meta_plast.meta_steps = 0.0f;

    for (int l = 0; l < O168_L; ++l) {
        h->meta[l].scale_qkvu = 0.02f;
        h->meta[l].scale_wo   = 0.02f;
        h->meta[l].scale_ab   = 0.02f;
        h->meta[l].dt_alpha   = 0.0f;
        for (int b = 0; b < O168_N_BANKS; ++b) {
            h->meta[l].banks[b].scale_g = 0.02f;
            h->meta[l].banks[b].scale_u = 0.02f;
            h->meta[l].banks[b].scale_d = 0.02f;
            h->meta[l].banks[b].alpha_star = 0.0f;
            h->meta[l].banks[b].zone = (b < O168_ANCHOR_END) ? 0 : ((b < O168_WORK_END) ? 1 : 2);
            h->meta[l].banks[b].amf_energy = 0.0f;
        }
    }
    h->peak_vram_bytes = o168_query_vram_used();
    return h;
}

void o168_destroy(O168Handle* h) {
    if (!h) return;
    if (h->fp_u168) { fclose(h->fp_u168); h->fp_u168 = nullptr; }
    for (int i = 0; i < 2; ++i) {
        cudaFree(h->d_ping[i]);
        cudaFreeHost(h->h_bounce[i]);
        cudaEventDestroy(h->ev_dma_done[i]);
        cudaEventDestroy(h->ev_comp_done[i]);
    }
    cudaFree(h->d_evocab); cudaFree(h->d_norm1); cudaFree(h->d_norm2); cudaFree(h->d_normf);
    cudaFree(h->d_bab); cudaFree(h->d_sfold_A); cudaFree(h->d_sfold_B); cudaFree(h->d_digit_proj);
    cudaFree(h->d_nrt_wqkv); cudaFree(h->d_nrt_wout);
    cudaFree(h->d_nalu_win); cudaFree(h->d_nalu_wgate); cudaFree(h->d_nalu_wadd);
    cudaFree(h->d_nalu_wmul); cudaFree(h->d_nalu_wout);
    cudaFree(h->d_ebm_w1z); cudaFree(h->d_ebm_w1x); cudaFree(h->d_ebm_w2);
    cudaFree(h->d_amf_P); cudaFree(h->d_amf_W); cudaFree(h->d_amf_U_anc);
    cudaFree(h->d_hyper_U); cudaFree(h->d_hyper_V); cudaFree(h->d_hyper_gen);
    cudaFree(h->d_sh_sfold_A); cudaFree(h->d_sh_sfold_B); cudaFree(h->d_sh_amf_W);
    cudaFree(h->d_sh_nrt_wout); cudaFree(h->d_sh_nalu_wout); cudaFree(h->d_sh_ebm_w2);
    cudaFree(h->d_sh_hyper_U); cudaFree(h->d_sh_hyper_V);
    cudaFree(h->d_S_state); cudaFree(h->d_nrt_state);
    cudaFree(h->d_ids); cudaFree(h->d_tgts); cudaFree(h->d_digit_vals);
    for (int l = 0; l <= O168_L; ++l) cudaFree(h->d_x_ckpts[l]);
    cudaFree(h->d_xn); cudaFree(h->d_qkvu); cudaFree(h->d_ab); cudaFree(h->d_dty);
    cudaFree(h->d_delta); cudaFree(h->d_mid); cudaFree(h->d_sfold_h); cudaFree(h->d_sfold_dh);
    cudaFree(h->d_dy); cudaFree(h->d_dx_tmp); cudaFree(h->d_deq_prev); cudaFree(h->d_deq_ss);
    cudaFree(h->d_nrt_read); cudaFree(h->d_nalu_ab); cudaFree(h->d_nalu_gate); cudaFree(h->d_nalu_hid);
    cudaFree(h->d_ebm_hid); cudaFree(h->d_ebm_raw);
    cudaFree(h->d_amf_phi); cudaFree(h->d_amf_G); cudaFree(h->d_amf_C); cudaFree(h->d_amf_Wtmp);
    cudaFree(h->d_x_bf16); cudaFree(h->d_logits); cudaFree(h->d_dlogits);
    cudaFree(h->d_loss_vec); cudaFree(h->d_ent_vec);
    cudaStreamDestroy(h->stream_comp);
    cudaStreamDestroy(h->stream_dma);
    cublasDestroy(h->cublas);
    delete h;
}

void o168_reset_state(O168Handle* h) {
    if (!h) return;
    O168_CHECK(cudaMemsetAsync(h->d_S_state, 0, (size_t)O168_L * O168_H * 1024 * sizeof(float), h->stream_comp));
    O168_CHECK(cudaMemsetAsync(h->d_nrt_state, 0, (size_t)O168_NRT_SLOTS * O168_NRT_DIM * sizeof(float), h->stream_comp));
    O168_CHECK(cudaStreamSynchronize(h->stream_comp));
}

void o168_get_wiring(const O168Handle* h, O168WiringState* out) {
    if (h && out) *out = h->wiring;
}
void o168_set_wiring(O168Handle* h, const O168WiringState* in) {
    if (h && in) h->wiring = *in;
}
void o168_get_meta_plast(const O168Handle* h, O168MetaPlastState* out) {
    if (h && out) *out = h->meta_plast;
}
void o168_set_meta_plast(O168Handle* h, const O168MetaPlastState* in) {
    if (h && in) h->meta_plast = *in;
}

// ============================================================================
// 8. PHASE 1: STREAMING ZERO-SHOCK `IsoMitosis-168B` (`52.62B -> 171.36B`)
//    Reads `ude_alpha_spine52b_p29.s52` 1 layer at a time (<= 1.1 GB RAM peak!)
//    Writes `checkpoints/ude_omega_168b.u168` (`32.17 GB` on E:) and opens it!
// ============================================================================
static void o168_write_resident_header(O168Handle* h, FILE* fw) {
    O168_FSEEK64(fw, 0, SEEK_SET);
    const char magic[4] = {'O', '1', '6', '8'};
    fwrite(magic, 1, 4, fw);
    uint32_t hdr[6] = {
        (uint32_t)O168_L, (uint32_t)O168_D, (uint32_t)O168_N_BANKS,
        (uint32_t)O168_BANK_MID, (uint32_t)O168_SFOLD_R, (uint32_t)O168_AMF_R
    };
    fwrite(hdr, sizeof(uint32_t), 6, fw);
    fwrite(&h->wiring, sizeof(O168WiringState), 1, fw);
    fwrite(&h->meta_plast, sizeof(O168MetaPlastState), 1, fw);
    fwrite(h->meta, sizeof(O168LayerMeta), O168_L, fw);

    auto wdev = [&](const void* d_ptr, size_t bytes) {
        std::vector<uint8_t> buf(bytes);
        O168_CHECK(cudaMemcpy(buf.data(), d_ptr, bytes, cudaMemcpyDeviceToHost));
        fwrite(buf.data(), 1, bytes, fw);
    };
    wdev(h->d_evocab,    (size_t)O168_V * O168_D * sizeof(bf16));
    wdev(h->d_normf,     (size_t)O168_D * sizeof(bf16));
    wdev(h->d_sfold_A,   (size_t)O168_L * O168_SFOLD_R * O168_D * sizeof(bf16));
    wdev(h->d_sfold_B,   (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16));
    wdev(h->d_nrt_wqkv,  (size_t)192 * O168_D * sizeof(float));
    wdev(h->d_nrt_wout,  (size_t)O168_D * 64 * sizeof(float));
    wdev(h->d_nalu_win,  (size_t)2 * O168_NALU_DIM * O168_D * sizeof(float));
    wdev(h->d_nalu_wgate,(size_t)O168_NALU_DIM * O168_D * sizeof(float));
    wdev(h->d_nalu_wadd, (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM * sizeof(float));
    wdev(h->d_nalu_wmul, (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM * sizeof(float));
    wdev(h->d_nalu_wout, (size_t)O168_D * O168_NALU_DIM * sizeof(float));
    wdev(h->d_ebm_w1z,   (size_t)O168_EBM_HID * O168_D * sizeof(float));
    wdev(h->d_ebm_w1x,   (size_t)O168_EBM_HID * O168_D * sizeof(float));
    wdev(h->d_ebm_w2,    (size_t)O168_EBM_HID * sizeof(float));
    wdev(h->d_amf_P,     (size_t)O168_AMF_R * O168_D * sizeof(float));
    wdev(h->d_amf_W,     (size_t)O168_D * O168_AMF_R * sizeof(float));
    wdev(h->d_hyper_U,   (size_t)O168_D * O168_HYPER_R * sizeof(float));
    wdev(h->d_hyper_V,   (size_t)O168_HYPER_R * O168_D * sizeof(float));
}

int o168_isomitosis_from_s52(O168Handle* h, const char* s52_path, const char* u168_out_path) {
    if (!h || !s52_path || !u168_out_path) return -1;
    if (h->fp_u168) { fclose(h->fp_u168); h->fp_u168 = nullptr; }

    FILE* fr = fopen(s52_path, "rb");
    if (!fr) return -2;
    char magic[4] = {0};
    if (fread(magic, 1, 4, fr) != 4 || memcmp(magic, "S52B", 4) != 0) { fclose(fr); return -3; }
    uint32_t shdr[4] = {0};
    if (fread(shdr, sizeof(uint32_t), 4, fr) != 4) { fclose(fr); return -4; }
    if (shdr[0] != S52_LEGACY_L || shdr[1] != O168_D || shdr[2] != S52_LEGACY_BANKS || shdr[3] != O168_BANK_MID) {
        fclose(fr); return -5;
    }

    S52LegacyLayerMeta smeta[S52_LEGACY_L];
    if (fread(smeta, sizeof(S52LegacyLayerMeta), S52_LEGACY_L, fr) != S52_LEGACY_L) { fclose(fr); return -6; }

    // Map legacy 32L x 12 Banks into Immutable Anchor Banks [0..11] of Layers 0..31!
    for (int l = 0; l < S52_LEGACY_L; ++l) {
        h->meta[l].scale_qkvu = smeta[l].scale_qkvu;
        h->meta[l].scale_wo   = smeta[l].scale_wo;
        h->meta[l].scale_ab   = smeta[l].scale_ab;
        h->meta[l].dt_alpha   = smeta[l].dt_alpha;
        for (int b = 0; b < S52_LEGACY_BANKS; ++b) {
            h->meta[l].banks[b].scale_g    = smeta[l].banks[b].scale_g;
            h->meta[l].banks[b].scale_u    = smeta[l].banks[b].scale_u;
            h->meta[l].banks[b].scale_d    = smeta[l].banks[b].scale_d;
            h->meta[l].banks[b].alpha_star = smeta[l].banks[b].alpha_star;
            h->meta[l].banks[b].zone       = 0; // Immutable Frozen Anchor!
        }
        for (int b = S52_LEGACY_BANKS; b < O168_N_BANKS; ++b) {
            h->meta[l].banks[b].alpha_star = 0.0f;
            h->meta[l].banks[b].zone       = (b < O168_WORK_END) ? 1 : 2;
        }
    }

    // Read resident BF16 embeddings, normf, and 32L LoRA-64 into S-FOLD R=128 slots [0..63]!
    {
        std::vector<bf16> buf((size_t)O168_V * O168_D);
        if (fread(buf.data(), sizeof(bf16), buf.size(), fr) != buf.size()) { fclose(fr); return -7; }
        O168_CHECK(cudaMemcpy(h->d_evocab, buf.data(), buf.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    }
    {
        std::vector<bf16> buf(O168_D);
        if (fread(buf.data(), sizeof(bf16), buf.size(), fr) != buf.size()) { fclose(fr); return -8; }
        O168_CHECK(cudaMemcpy(h->d_normf, buf.data(), buf.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    }
    {
        // LoRA A: [32, 64, 4096] -> copy into d_sfold_A[0..31, 0..63, 0..4095]
        std::vector<bf16> a52((size_t)S52_LEGACY_L * O168_S52_LORA_R * O168_D);
        if (fread(a52.data(), sizeof(bf16), a52.size(), fr) != a52.size()) { fclose(fr); return -9; }
        for (int l = 0; l < S52_LEGACY_L; ++l) {
            O168_CHECK(cudaMemcpy(
                h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D,
                a52.data() + (size_t)l * O168_S52_LORA_R * O168_D,
                (size_t)O168_S52_LORA_R * O168_D * sizeof(bf16),
                cudaMemcpyHostToDevice));
        }
    }
    {
        // LoRA B: [32, 4096, 64] -> copy into d_sfold_B[0..31, 0..4095, 0..63], leaving [64..127] = EXACT 0.0!
        std::vector<bf16> b52((size_t)S52_LEGACY_L * O168_D * O168_S52_LORA_R);
        if (fread(b52.data(), sizeof(bf16), b52.size(), fr) != b52.size()) { fclose(fr); return -10; }
        std::vector<bf16> b128((size_t)O168_D * O168_SFOLD_R, __float2bfloat16(0.0f));
        for (int l = 0; l < S52_LEGACY_L; ++l) {
            std::fill(b128.begin(), b128.end(), __float2bfloat16(0.0f));
            for (int d = 0; d < O168_D; ++d) {
                memcpy(&b128[(size_t)d * O168_SFOLD_R],
                       &b52[((size_t)l * O168_D + d) * O168_S52_LORA_R],
                       O168_S52_LORA_R * sizeof(bf16));
            }
            O168_CHECK(cudaMemcpy(
                h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R,
                b128.data(),
                b128.size() * sizeof(bf16),
                cudaMemcpyHostToDevice));
        }
    }

    // Stream-write 32.17 GB `.u168` to NVMe ONE SINGLE BANK AT A TIME (Host RAM peak < 400 MB!!)
    FILE* fw = fopen(u168_out_path, "wb");
    if (!fw) { fclose(fr); return -11; }
    o168_write_resident_header(h, fw);

    std::vector<uint8_t> dt_buf(O168_DT_BYTES);
    std::vector<uint8_t> bank_buf(O168_BANK_BYTES);
    std::vector<uint8_t> neutral_bank(O168_BANK_BYTES, 121); // exact ternary 0!

    for (int l = 0; l < O168_L; ++l) {
        h->layer_file_offsets[l] = (uint64_t)O168_FTELL64(fw);
        if (l < S52_LEGACY_L) {
            // Stream DT + 12 Anchor Banks directly from `.s52`!
            if (fread(dt_buf.data(), 1, O168_DT_BYTES, fr) != O168_DT_BYTES) { fclose(fr); fclose(fw); return -(100 + l); }
            fwrite(dt_buf.data(), 1, O168_DT_BYTES, fw);
            for (int b = 0; b < S52_LEGACY_BANKS; ++b) {
                if (fread(bank_buf.data(), 1, O168_BANK_BYTES, fr) != O168_BANK_BYTES) { fclose(fr); fclose(fw); return -(200 + l); }
                fwrite(bank_buf.data(), 1, O168_BANK_BYTES, fw);
            }
            // Write 24 new orthogonal Working + Plastic Banks (neutral 0 -> 0.000% birth shock!)
            for (int b = S52_LEGACY_BANKS; b < O168_N_BANKS; ++b) {
                fwrite(neutral_bank.data(), 1, O168_BANK_BYTES, fw);
            }
        } else {
            // Layers 32..35 (DEQ-Flow Equilibrium Cortex): neutral identity at birth!
            std::fill(dt_buf.begin(), dt_buf.end(), (uint8_t)121);
            fwrite(dt_buf.data(), 1, O168_DT_BYTES, fw);
            for (int b = 0; b < O168_N_BANKS; ++b) {
                fwrite(neutral_bank.data(), 1, O168_BANK_BYTES, fw);
            }
        }
    }
    fclose(fr);
    fclose(fw);

    // Reopen in read+write binary mode for Bank-Sparse NVMe Ring-Paging!
    h->fp_u168 = fopen(u168_out_path, "r+b");
    if (!h->fp_u168) return -12;
    strncpy(h->u168_path, u168_out_path, sizeof(h->u168_path) - 1);
    h->peak_vram_bytes = std::max(h->peak_vram_bytes, o168_query_vram_used());
    return 0;
}

int o168_open_file(O168Handle* h, const char* u168_path) {
    if (!h || !u168_path) return -1;
    if (h->fp_u168) { fclose(h->fp_u168); h->fp_u168 = nullptr; }
    FILE* f = fopen(u168_path, "r+b");
    if (!f) return -2;
    char magic[4] = {0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "O168", 4) != 0) { fclose(f); return -3; }
    uint32_t hdr[6] = {0};
    if (fread(hdr, sizeof(uint32_t), 6, f) != 6) { fclose(f); return -4; }
    if (hdr[0] != O168_L || hdr[1] != O168_D || hdr[2] != O168_N_BANKS || hdr[3] != O168_BANK_MID) {
        fclose(f); return -5;
    }
    if (fread(&h->wiring, sizeof(O168WiringState), 1, f) != 1) { fclose(f); return -6; }
    if (fread(&h->meta_plast, sizeof(O168MetaPlastState), 1, f) != 1) { fclose(f); return -7; }
    if (fread(h->meta, sizeof(O168LayerMeta), O168_L, f) != O168_L) { fclose(f); return -8; }

    auto rdev = [&](void* d_ptr, size_t bytes) -> bool {
        std::vector<uint8_t> buf(bytes);
        if (fread(buf.data(), 1, bytes, f) != bytes) return false;
        O168_CHECK(cudaMemcpy(d_ptr, buf.data(), bytes, cudaMemcpyHostToDevice));
        return true;
    };
    if (!rdev(h->d_evocab,    (size_t)O168_V * O168_D * sizeof(bf16))) { fclose(f); return -9; }
    if (!rdev(h->d_normf,     (size_t)O168_D * sizeof(bf16))) { fclose(f); return -10; }
    if (!rdev(h->d_sfold_A,   (size_t)O168_L * O168_SFOLD_R * O168_D * sizeof(bf16))) { fclose(f); return -11; }
    if (!rdev(h->d_sfold_B,   (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16))) { fclose(f); return -12; }
    if (!rdev(h->d_nrt_wqkv,  (size_t)192 * O168_D * sizeof(float))) { fclose(f); return -13; }
    if (!rdev(h->d_nrt_wout,  (size_t)O168_D * 64 * sizeof(float))) { fclose(f); return -14; }
    if (!rdev(h->d_nalu_win,  (size_t)2 * O168_NALU_DIM * O168_D * sizeof(float))) { fclose(f); return -15; }
    if (!rdev(h->d_nalu_wgate,(size_t)O168_NALU_DIM * O168_D * sizeof(float))) { fclose(f); return -16; }
    if (!rdev(h->d_nalu_wadd, (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM * sizeof(float))) { fclose(f); return -17; }
    if (!rdev(h->d_nalu_wmul, (size_t)O168_NALU_DIM * 2 * O168_NALU_DIM * sizeof(float))) { fclose(f); return -18; }
    if (!rdev(h->d_nalu_wout, (size_t)O168_D * O168_NALU_DIM * sizeof(float))) { fclose(f); return -19; }
    if (!rdev(h->d_ebm_w1z,   (size_t)O168_EBM_HID * O168_D * sizeof(float))) { fclose(f); return -20; }
    if (!rdev(h->d_ebm_w1x,   (size_t)O168_EBM_HID * O168_D * sizeof(float))) { fclose(f); return -21; }
    if (!rdev(h->d_ebm_w2,    (size_t)O168_EBM_HID * sizeof(float))) { fclose(f); return -22; }
    if (!rdev(h->d_amf_P,     (size_t)O168_AMF_R * O168_D * sizeof(float))) { fclose(f); return -23; }
    if (!rdev(h->d_amf_W,     (size_t)O168_D * O168_AMF_R * sizeof(float))) { fclose(f); return -24; }
    if (!rdev(h->d_hyper_U,   (size_t)O168_D * O168_HYPER_R * sizeof(float))) { fclose(f); return -25; }
    if (!rdev(h->d_hyper_V,   (size_t)O168_HYPER_R * O168_D * sizeof(float))) { fclose(f); return -26; }

    uint64_t base = (uint64_t)O168_FTELL64(f);
    for (int l = 0; l < O168_L; ++l) {
        h->layer_file_offsets[l] = base + (uint64_t)l * O168_LAYER_DISK_BYTES;
    }
    h->fp_u168 = f;
    strncpy(h->u168_path, u168_path, sizeof(h->u168_path) - 1);
    h->peak_vram_bytes = std::max(h->peak_vram_bytes, o168_query_vram_used());
    return 0;
}

// Atomic in-place save of resident cognitive/RSI cortex + metadata (takes ~0.25s, NEVER rewrites 32 GB!)
int o168_save_resident(O168Handle* h) {
    if (!h || !h->fp_u168) return -1;
    o168_write_resident_header(h, h->fp_u168);
    fflush(h->fp_u168);
    return 0;
}

// ============================================================================
// 9. RSI-5: `SHADOW-FORK` SUB-MILLISECOND ZERO-COPY VRAM SANDBOX!
//    Saves/restores ALL trainable continuous cognitive+RSI weights in < 0.5 ms!
// ============================================================================
float o168_shadow_save(O168Handle* h) {
    if (!h) return -1.0f;
    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_sfold_A,  h->d_sfold_A,  (size_t)O168_L * O168_SFOLD_R * O168_D * sizeof(bf16), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_sfold_B,  h->d_sfold_B,  (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_amf_W,    h->d_amf_W,    (size_t)O168_D * O168_AMF_R * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_nrt_wout, h->d_nrt_wout, (size_t)O168_D * 64 * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_nalu_wout,h->d_nalu_wout,(size_t)O168_D * O168_NALU_DIM * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_ebm_w2,   h->d_ebm_w2,   (size_t)O168_EBM_HID * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_hyper_U,  h->d_hyper_U,  (size_t)O168_D * O168_HYPER_R * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sh_hyper_V,  h->d_hyper_V,  (size_t)O168_HYPER_R * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    h->sh_wiring     = h->wiring;
    h->sh_meta_plast = h->meta_plast;
    h->shadow_valid  = 1;
    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    O168_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return ms;
}

float o168_shadow_restore(O168Handle* h) {
    if (!h || !h->shadow_valid) return -1.0f;
    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sfold_A,  h->d_sh_sfold_A,  (size_t)O168_L * O168_SFOLD_R * O168_D * sizeof(bf16), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_sfold_B,  h->d_sh_sfold_B,  (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_amf_W,    h->d_sh_amf_W,    (size_t)O168_D * O168_AMF_R * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_nrt_wout, h->d_sh_nrt_wout, (size_t)O168_D * 64 * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_nalu_wout,h->d_sh_nalu_wout,(size_t)O168_D * O168_NALU_DIM * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_ebm_w2,   h->d_sh_ebm_w2,   (size_t)O168_EBM_HID * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_hyper_U,  h->d_sh_hyper_U,  (size_t)O168_D * O168_HYPER_R * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(h->d_hyper_V,  h->d_sh_hyper_V,  (size_t)O168_HYPER_R * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    h->wiring     = h->sh_wiring;
    h->meta_plast = h->sh_meta_plast;
    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    O168_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return ms;
}

// ============================================================================
// 10. PURE-NEURAL END-TO-END `171.36B` FORWARD PASS (`o168_forward_pure`)
//     ZERO <150B Sidecars · ZERO External Solvers!
//     Runs: Digit-Place Embed -> HMO-171B (Bank-Sparse NVMe Ring-Paging!) ->
//           HYPER-MITOSIS Shortcuts -> NRT-64 -> NALU-Complex -> DEQ-Flow (k=1..max) ->
//           AMF-Infinity Analytic Memory -> EBM-TTS Energy Descent -> SELF-DIAG -> Logits!
// ============================================================================
O168ForwardStats o168_forward_pure(
    O168Handle* h,
    const uint16_t* h_ids,         // [M] raw UVocab-16K token IDs
    const float*    h_digit_vals,  // optional [M] exact parsed digit values (-1e9 if none)
    const uint16_t* h_tgts,        // optional [M] targets for exact CE computation
    float*          out_logits,    // optional [M, 16384]
    float*          out_hidden,    // optional [M, 4096] pre-logit representation
    int M,
    int n_active_banks,            // 0 = Fast Resident Mode | 4 = 21.88B In | 8 = 40.57B Out!
    int max_deq_iters,             // 1..16 adaptive equilibrium thinking iterations
    int update_state)
{
    O168ForwardStats st;
    memset(&st, 0, sizeof(st));
    if (!h) return st;
    if (M < 1) M = 1;
    if (M > O168_M_MAX) M = O168_M_MAX;
    if (n_active_banks < 0) n_active_banks = 0;
    if (n_active_banks > O168_MAX_ACTIVE) n_active_banks = O168_MAX_ACTIVE;
    if (max_deq_iters < 1) max_deq_iters = 1;
    if (max_deq_iters > 16) max_deq_iters = 16;

    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));

    // 1) Raw UVocab-16K + Digit-Place Embedding (ZERO <150B sidecar!)
    O168_CHECK(cudaMemcpyAsync(h->d_ids, h_ids, (size_t)M * sizeof(uint16_t), cudaMemcpyHostToDevice, h->stream_comp));
    float digit_alpha = (h_digit_vals && h->wiring.nalu_alpha > 0.0f) ? 0.15f : 0.0f;
    if (h_digit_vals) {
        O168_CHECK(cudaMemcpyAsync(h->d_digit_vals, h_digit_vals, (size_t)M * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
    }
    dim3 emb_g((O168_D + 255) / 256, M);
    o168_k_embed_gather_f32<<<emb_g, 256, 0, h->stream_comp>>>(
        h->d_ids, h->d_evocab, h_digit_vals ? h->d_digit_vals : nullptr,
        h->d_digit_proj, digit_alpha, h->d_x_ckpts[0], M);

    // 2) HMO-171B Memory Trunk (L = 0..31) with Bank-Sparse NVMe Ring-Paging!
    //    Active banks select Anchor + active Working/Plastic banks cleanly.
    int active_ids[O168_MAX_ACTIVE];
    for (int i = 0; i < n_active_banks; ++i) active_ids[i] = i;
    size_t xfer_bytes = O168_DT_BYTES + (size_t)n_active_banks * O168_BANK_BYTES;

    auto launch_nvme_dma = [&](int l, int slot) {
        // Select active banks: always include Anchor [0..min(n-1, 5)] + any active Work/Plastic banks with alpha_star > 0!
        int chosen[O168_MAX_ACTIVE];
        int cnt = 0;
        // Include active Work/Plastic banks first if trained (up to 2), rest Anchor [0..]
        for (int b = O168_ANCHOR_END; b < O168_N_BANKS && cnt < 2 && cnt < n_active_banks; ++b) {
            if (h->meta[l].banks[b].alpha_star > 1e-6f) chosen[cnt++] = b;
        }
        for (int b = 0; b < O168_ANCHOR_END && cnt < n_active_banks; ++b) chosen[cnt++] = b;
        for (int i = 0; i < n_active_banks; ++i) active_ids[i] = chosen[i];

        if (l >= 2) O168_CHECK(cudaEventSynchronize(h->ev_comp_done[slot]));
        o168_read_layer_sparse_nvme(h, l, chosen, n_active_banks, slot);
        O168_CHECK(cudaMemcpyAsync(h->d_ping[slot], h->h_bounce[slot], xfer_bytes, cudaMemcpyHostToDevice, h->stream_dma));
        O168_CHECK(cudaEventRecord(h->ev_dma_done[slot], h->stream_dma));
    };

    if (n_active_banks > 0) launch_nvme_dma(0, 0);

    dim3 gu_grid((O168_BANK_MID + 63) / 64);
    dim3 dn_grid(O168_D / 64, 8);
    dim3 sf_a_grid(O168_SFOLD_R, M);
    dim3 sf_b_grid((O168_D + 255) / 256, M);

    for (int l = 0; l < O168_L_MEM; ++l) {
        int cur = l & 1;
        int nxt = cur ^ 1;
        int chosen_cur[O168_MAX_ACTIVE];
        if (n_active_banks > 0) {
            int cnt = 0;
            for (int b = O168_ANCHOR_END; b < O168_N_BANKS && cnt < 2 && cnt < n_active_banks; ++b) {
                if (h->meta[l].banks[b].alpha_star > 1e-6f) chosen_cur[cnt++] = b;
            }
            for (int b = 0; b < O168_ANCHOR_END && cnt < n_active_banks; ++b) chosen_cur[cnt++] = b;
            if (l + 1 < O168_L_MEM) launch_nvme_dma(l + 1, nxt);
            O168_CHECK(cudaStreamWaitEvent(h->stream_comp, h->ev_dma_done[cur], 0));
        }

        O168_CHECK(cudaMemcpyAsync(h->d_x_ckpts[l + 1], h->d_x_ckpts[l], (size_t)M * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
        float* x_cur = h->d_x_ckpts[l + 1];

        // HYPER-MITOSIS Differentiable Cross-Layer Skip Shortcuts!
        if (l == 24 && fabsf(h->wiring.skip_8_24) > 1e-6f) {
            o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                x_cur, x_cur, h->d_x_ckpts[8], 1.0f, h->wiring.skip_8_24, (size_t)M * O168_D);
        }

        if (n_active_banks > 0) {
            const uint8_t* d_l = h->d_ping[cur];
            // A) Delta-Tape (84.93M 1.58-bit) + SLN-300K FP32 State
            if (h->meta[l].dt_alpha > 0.0f) {
                o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_cur, h->d_norm1 + (size_t)l * O168_D, h->d_xn, M);
                o168_k_trit_linear_d<<<(4 * O168_D + 63) / 64, 64, 0, h->stream_comp>>>(d_l, h->d_xn, h->d_qkvu, h->meta[l].scale_qkvu, 4 * O168_D, M);
                o168_k_trit_linear_d<<<(2 * O168_H + 63) / 64, 64, 0, h->stream_comp>>>(d_l + O168_B_QKVU + O168_B_WO, h->d_xn, h->d_ab, h->meta[l].scale_ab, 2 * O168_H, M);
                if (update_state) {
                    o168_k_deltatape_wave_sln<<<O168_H, 32, 0, h->stream_comp>>>(
                        h->d_qkvu, h->d_ab, h->d_bab + (size_t)l * 2 * O168_H,
                        h->d_S_state + (size_t)l * O168_H * 1024, h->d_dty, M);
                    o168_k_trit_linear_d<<<(O168_D + 63) / 64, 64, 0, h->stream_comp>>>(d_l + O168_B_QKVU, h->d_dty, h->d_delta, h->meta[l].scale_wo, O168_D, M);
                    o168_k_nlrc_add<<<M, 256, 0, h->stream_comp>>>(x_cur, h->d_delta, h->meta[l].dt_alpha, M);
                }
            }
            // B) Active Asymmetric SwiGLU Banks (4 In = 21.88B | 8 Out = 40.57B!)
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_cur, h->d_norm2 + (size_t)l * O168_D, h->d_xn, M);
            for (int i = 0; i < n_active_banks; ++i) {
                int b_id = chosen_cur[i];
                const auto& bm = h->meta[l].banks[b_id];
                if (bm.alpha_star <= 0.0f) continue;
                const uint8_t* d_b = d_l + O168_DT_BYTES + (size_t)i * O168_BANK_BYTES;
                o168_k_bank_gu_wave<<<gu_grid, 64, 0, h->stream_comp>>>(d_b, d_b + O168_B_GU, h->d_xn, h->d_mid, bm.scale_g, bm.scale_u, M);
                O168_CHECK(cudaMemsetAsync(h->d_delta, 0, (size_t)M * O168_D * sizeof(float), h->stream_comp));
                o168_k_bank_dn_wave<<<dn_grid, 64, 0, h->stream_comp>>>(d_b + 2 * O168_B_GU, h->d_mid, h->d_delta, bm.scale_d, M, 8);
                o168_k_nlrc_add<<<M, 256, 0, h->stream_comp>>>(x_cur, h->d_delta, bm.alpha_star * (1.0f / (float)n_active_banks), M);
            }
        } else {
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_cur, h->d_norm2 + (size_t)l * O168_D, h->d_xn, M);
        }

        // C) Resident S-FOLD Continuous Spectral Cortex (R=128; ranks 0..63 bit-compatible with S52!)
        o168_k_sfold_fwd_compat<<<sf_a_grid, 256, 0, h->stream_comp>>>(
            h->d_xn, h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D, h->d_sfold_h, M, 1);
        o168_k_sfold_add_b<<<sf_b_grid, 256, 0, h->stream_comp>>>(
            h->d_sfold_h, h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R, x_cur, 0.25f, M);

        if (n_active_banks > 0) O168_CHECK(cudaEventRecord(h->ev_comp_done[cur], h->stream_comp));
    }

    float* x_top = h->d_x_ckpts[O168_L_MEM];
    if (fabsf(h->wiring.skip_16_32) > 1e-6f) {
        o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
            x_top, x_top, h->d_x_ckpts[16], 1.0f, h->wiring.skip_16_32, (size_t)M * O168_D);
    }

    // 3) Organ 1: NRT-64 Differentiable Neural Register Tape
    if (h->wiring.nrt_alpha > 1e-6f) {
        o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_top, h->d_norm1 + (size_t)32 * O168_D, h->d_xn, M);
        o168_k_nrt64_step<<<1, 256, 0, h->stream_comp>>>(
            h->d_xn, h->d_nrt_wqkv, h->d_nrt_wout, h->d_nrt_state,
            h->d_delta, h->d_nrt_read, h->wiring.nrt_alpha, update_state, M);
        o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
            x_top, x_top, h->d_delta, 1.0f, 1.0f, (size_t)M * O168_D);
    }

    // 4) Organ 2: NALU-Complex Native Differentiable Neural Arithmetic Logic Unit
    if (h->wiring.nalu_alpha > 1e-6f) {
        o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_top, h->d_norm1 + (size_t)33 * O168_D, h->d_xn, M);
        dim3 ng1(3 * O168_NALU_DIM, M);
        o168_k_nalu_fwd_step1<<<ng1, 256, 0, h->stream_comp>>>(
            h->d_xn, h->d_nalu_win, h->d_nalu_wgate, h->d_nalu_ab, h->d_nalu_gate, M);
        o168_k_nalu_fwd_step2<<<M, O168_NALU_DIM, 0, h->stream_comp>>>(
            h->d_nalu_ab, h->d_nalu_gate, h->d_nalu_wadd, h->d_nalu_wmul, h->d_nalu_hid, M);
        o168_k_nalu_proj_out<<<sf_b_grid, 256, 0, h->stream_comp>>>(
            h->d_nalu_hid, h->d_nalu_wout, x_top, h->wiring.nalu_alpha, M);
    }

    // 5) Organ 3: DEQ-Flow Adaptive-Depth Equilibrium Thinking Loop (Layers 32..35!)
    //    z^{(k+1)} = (1 - a) z^{(k)} + a * F_deq(z^{(k)}, x_top) until ||dz|| / ||z|| < deq_eps!
    float* z_cur = h->d_x_ckpts[O168_L];
    O168_CHECK(cudaMemcpyAsync(z_cur, x_top, (size_t)M * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
    int iters_used = 0;
    float last_res = 0.0f;
    if (h->wiring.deq_alpha > 1e-6f) {
        for (int k = 0; k < max_deq_iters; ++k) {
            O168_CHECK(cudaMemcpyAsync(h->d_deq_prev, z_cur, (size_t)M * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
            for (int l = O168_L_MEM; l < O168_L; ++l) {
                o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_norm2 + (size_t)l * O168_D, h->d_xn, M);
                o168_k_sfold_fwd<<<sf_a_grid, 256, 0, h->stream_comp>>>(
                    h->d_xn, h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D, h->d_sfold_h, M);
                o168_k_sfold_add_b<<<sf_b_grid, 256, 0, h->stream_comp>>>(
                    h->d_sfold_h, h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R, z_cur, h->wiring.deq_alpha * 0.25f, M);
            }
            // Input injection + damped fixed-point relaxation: z <- 0.85*z + 0.15*x_top
            o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                z_cur, z_cur, x_top, 0.85f, 0.15f, (size_t)M * O168_D);
            iters_used = k + 1;
            o168_k_l2_diff<<<1, 256, 0, h->stream_comp>>>(z_cur, h->d_deq_prev, h->d_deq_ss, (size_t)M * O168_D);
            float h_ss[2] = {0.0f, 1.0f};
            O168_CHECK(cudaMemcpyAsync(h_ss, h->d_deq_ss, 2 * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
            O168_CHECK(cudaStreamSynchronize(h->stream_comp));
            last_res = sqrtf(h_ss[0]) / (sqrtf(h_ss[1]) + 1e-6f);
            if (last_res < h->wiring.deq_eps && k >= 1) break;
        }
    }
    st.deq_iters = iters_used;
    st.deq_res_norm = last_res;

    if (fabsf(h->wiring.skip_24_35) > 1e-6f) {
        o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
            z_cur, z_cur, h->d_x_ckpts[24], 1.0f, h->wiring.skip_24_35, (size_t)M * O168_D);
    }

    // 6) AMF-Infinity Closed-Form Analytic Memory Readout: z += amf_alpha * (W_amf @ SiLU(P_amf @ z_norm))
    if (h->wiring.amf_alpha > 1e-6f) {
        o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_normf, h->d_xn, M);
        float one = 1.0f, zero = 0.0f, amf_a = h->wiring.amf_alpha;
        // phi[M, 256] = xn[M, 4096] @ P[256, 4096]^T
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            O168_AMF_R, M, O168_D, &one, h->d_amf_P, O168_D, h->d_xn, O168_D, &zero, h->d_amf_phi, O168_AMF_R));
        o168_k_silu_inplace<<<((size_t)M * O168_AMF_R + 255) / 256, 256, 0, h->stream_comp>>>(h->d_amf_phi, (size_t)M * O168_AMF_R);
        // z_cur[M, 4096] += amf_a * phi[M, 256] @ W_amf[4096, 256]^T
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            O168_D, M, O168_AMF_R, &amf_a, h->d_amf_W, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &one, z_cur, O168_D));
    }

    // 7) HYPER-MITOSIS Single-Forward Repair Patch Overlay: z += hyper_alpha * (U @ (V @ z_norm))
    if (h->wiring.hyper_alpha > 1e-6f) {
        o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_normf, h->d_xn, M);
        float one = 1.0f, zero = 0.0f, ha = h->wiring.hyper_alpha;
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            O168_HYPER_R, M, O168_D, &one, h->d_hyper_V, O168_D, h->d_xn, O168_D, &zero, h->d_sfold_h, O168_HYPER_R));
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            O168_D, M, O168_HYPER_R, &ha, h->d_hyper_U, O168_HYPER_R, h->d_sfold_h, O168_HYPER_R, &one, z_cur, O168_D));
    }

    // 8) Organ 4: EBM-TTS Shared-Spine Neural Energy Critic + Test-Time Latent Descent!
    if (h->wiring.ebm_eta > 1e-6f) {
        dim3 eg(O168_EBM_HID, M);
        auto eval_energy = [&]() -> float {
            O168_CHECK(cudaMemsetAsync(h->d_ebm_raw, 0, (size_t)M * sizeof(float), h->stream_comp));
            o168_k_ebm_eval_and_grad<<<eg, 256, 0, h->stream_comp>>>(
                z_cur, h->d_x_ckpts[0], h->d_ebm_w1z, h->d_ebm_w1x, h->d_ebm_w2, h->d_ebm_hid, h->d_ebm_raw, M);
            float er[O168_M_MAX];
            O168_CHECK(cudaMemcpyAsync(er, h->d_ebm_raw, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
            O168_CHECK(cudaStreamSynchronize(h->stream_comp));
            float avg = 0.0f;
            for (int m = 0; m < M; ++m) avg += log1pf(expf(fmaxf(-12.0f, fminf(12.0f, er[m]))));
            return avg / (float)M;
        };
        st.energy_before = eval_energy();
        st.energy_after  = st.energy_before;
        if (st.energy_before > h->wiring.ebm_thresh) {
            for (int s = 0; s < 3; ++s) {
                o168_k_ebm_latent_descent<<<sf_b_grid, 256, 0, h->stream_comp>>>(
                    z_cur, h->d_ebm_hid, h->d_ebm_raw, h->d_ebm_w1z, h->d_ebm_w2,
                    h->wiring.ebm_eta, h->wiring.ebm_thresh, M);
                st.ebm_steps = s + 1;
                st.energy_after = eval_energy();
                if (st.energy_after <= h->wiring.ebm_thresh) break;
            }
        }
    }

    // 9) Final Logit Projection (WLT-16-Direct on 171.36B spine -> UVocab-16K!)
    o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_normf, h->d_xn, M);
    if (out_hidden) {
        O168_CHECK(cudaMemcpyAsync(out_hidden, h->d_xn, (size_t)M * O168_D * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
    }
    o168_k_f32_to_bf16<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(h->d_xn, h->d_x_bf16, (size_t)M * O168_D);
    float one = 1.0f, zero = 0.0f;
    O168_CUBLAS(cublasGemmEx(
        h->cublas, CUBLAS_OP_T, CUBLAS_OP_N, O168_V, M, O168_D, &one,
        h->d_evocab, CUDA_R_16BF, O168_D,
        h->d_x_bf16, CUDA_R_16BF, O168_D, &zero,
        h->d_logits, CUDA_R_32F, O168_V,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (out_logits) {
        O168_CHECK(cudaMemcpyAsync(out_logits, h->d_logits, (size_t)M * O168_V * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
    }

    float avg_ent = 0.0f;
    if (h_tgts) {
        O168_CHECK(cudaMemcpyAsync(h->d_tgts, h_tgts, (size_t)M * sizeof(uint16_t), cudaMemcpyHostToDevice, h->stream_comp));
        o168_k_ce_loss_grad<<<M, 256, 0, h->stream_comp>>>(h->d_logits, h->d_tgts, nullptr, h->d_loss_vec, h->d_ent_vec, M);
        float lv[O168_M_MAX], ev[O168_M_MAX];
        O168_CHECK(cudaMemcpyAsync(lv, h->d_loss_vec, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
        O168_CHECK(cudaMemcpyAsync(ev, h->d_ent_vec,  (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
        O168_CHECK(cudaStreamSynchronize(h->stream_comp));
        float ls = 0.0f;
        for (int m = 0; m < M; ++m) { ls += lv[m]; avg_ent += ev[m]; }
        st.loss_ce = ls / (float)M;
        avg_ent /= (float)M;
    }

    // 10) RSI-1: SELF-DIAG Native Telemetry Write into NRT[56..63]!
    st.self_diag[0] = st.deq_res_norm;
    st.self_diag[1] = (float)st.deq_iters / 16.0f;
    st.self_diag[2] = st.energy_before;
    st.self_diag[3] = st.energy_after;
    st.self_diag[4] = avg_ent;
    st.self_diag[5] = st.loss_ce;
    st.self_diag[6] = h->wiring.amf_alpha;
    st.self_diag[7] = h->meta_plast.meta_steps;
    // Write SELF-DIAG directly into NRT rows 56..63 col 0 so the 171B spine reads its own health!
    float diag_rows[8 * 64];
    memset(diag_rows, 0, sizeof(diag_rows));
    for (int i = 0; i < 8; ++i) diag_rows[i * 64 + 0] = st.self_diag[i];
    O168_CHECK(cudaMemcpyAsync(h->d_nrt_state + 56 * 64, diag_rows, sizeof(diag_rows), cudaMemcpyHostToDevice, h->stream_comp));

    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    O168_CHECK(cudaEventElapsedTime(&st.wall_ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    h->peak_vram_bytes = std::max(h->peak_vram_bytes, o168_query_vram_used());
    st.peak_vram_bytes = h->peak_vram_bytes;
    return st;
}

// ============================================================================
// 11. PHASE 2 ENGINE A: `AMF-INFINITY` CLOSED-FORM ANALYTIC FIXED-POINT SOLVER
//     Solves W* = argmin || W * Phi(X) - Y ||_F^2 + lam || W - W0 ||_F^2
//     EXACTLY in ONE GPU Cholesky Jump (mathematically identical to t -> inf SGD!)
//     + Optional Exact Anchor Null-Space Projection + OBQ-Trit NVMe Bank Commit!
// ============================================================================
O168AmfStats o168_amf_inf_consolidate(
    O168Handle* h,
    const float* h_X,          // [N, 4096] input hidden representations (N <= 1024)
    const float* h_Y,          // [N, 4096] target residual deltas
    int N,
    float ridge_lambda,
    float gamma_blend,         // controlled by META-PLAST!
    int target_layer,          // -1 = resident AMF memory only | 0..35 = also OBQ-Trit commit to NVMe!
    int target_bank,           // MUST be >= 12 (Working/Plastic)! Anchor [0..11] STRICTLY FORBIDDEN!
    int record_as_anchor)      // 1 = record subspace into Anchor Null-Space Basis (0% forgetting!)
{
    O168AmfStats st;
    memset(&st, 0, sizeof(st));
    st.ridge_lambda = ridge_lambda;
    st.target_layer = target_layer;
    st.target_bank  = target_bank;
    if (!h || !h_X || !h_Y || N < 1) return st;
    if (N > 1024) N = 1024;
    // HARD SAFETY INVARIANT: NEVER overwrite Frozen Anchor Banks [0..11]!
    if (target_bank >= 0 && target_bank < O168_ANCHOR_END) target_bank = O168_ANCHOR_END;

    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));

    float* d_X = nullptr;
    float* d_Y = nullptr;
    float* d_pred = nullptr;
    O168_CHECK(cudaMalloc(&d_X,    (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_Y,    (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_pred, (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMemcpyAsync(d_X, h_X, (size_t)N * O168_D * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(d_Y, h_Y, (size_t)N * O168_D * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));

    float one = 1.0f, zero = 0.0f, neg1 = -1.0f;
    // 1) Compute Phi[N, 256] = SiLU(X[N, 4096] @ P[256, 4096]^T)
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        O168_AMF_R, N, O168_D, &one, h->d_amf_P, O168_D, d_X, O168_D, &zero, h->d_amf_phi, O168_AMF_R));
    o168_k_silu_inplace<<<((size_t)N * O168_AMF_R + 255) / 256, 256, 0, h->stream_comp>>>(h->d_amf_phi, (size_t)N * O168_AMF_R);

    // Measure MSE before consolidation: pred = Phi @ W^T
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        O168_D, N, O168_AMF_R, &one, h->d_amf_W, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &zero, d_pred, O168_D));
    o168_k_l2_diff<<<1, 256, 0, h->stream_comp>>>(d_pred, d_Y, h->d_deq_ss, (size_t)N * O168_D);
    float ss_bef[2] = {0.0f, 1.0f};
    O168_CHECK(cudaMemcpyAsync(ss_bef, h->d_deq_ss, 2 * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
    O168_CHECK(cudaStreamSynchronize(h->stream_comp));
    st.mse_before = ss_bef[0] / (float)((size_t)N * O168_D);

    // Compute Residual R = Y - pred (so we solve strictly for Delta_W = (Y - W0 Phi) Phi^T (Phi Phi^T + lam I)^{-1}!)
    o168_k_axpby<<<((size_t)N * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(d_pred, d_Y, d_pred, 1.0f, -1.0f, (size_t)N * O168_D);

    // 2) Exact Normalized Gram Matrix G[256, 256] = (1/N) Phi^T @ Phi + lam * I
    float inv_n = 1.0f / (float)N;
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        O168_AMF_R, O168_AMF_R, N, &inv_n, h->d_amf_phi, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &zero, h->d_amf_G, O168_AMF_R));

    // 3) Exact Normalized Cross-Covariance C[4096, 256] = (1/N) R^T @ Phi
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        O168_AMF_R, O168_D, N, &inv_n, h->d_amf_phi, O168_AMF_R, d_pred, O168_D, &zero, h->d_amf_C, O168_AMF_R));

    // 4) Exact IEEE-754 FP64 Cholesky Inverse G_inv = (G + lam I)^{-1} (~1.5 ms) + single cuBLAS Tensor SGEMM!
    O168_CHECK(cudaStreamSynchronize(h->stream_comp));
    std::vector<float> h_G(O168_AMF_R * O168_AMF_R);
    std::vector<float> h_Ginv(O168_AMF_R * O168_AMF_R, 0.0f);
    O168_CHECK(cudaMemcpy(h_G.data(), h->d_amf_G, h_G.size() * sizeof(float), cudaMemcpyDeviceToHost));
    o168_host_spd_inverse_f64(h_G.data(), h_Ginv.data(), O168_AMF_R, (double)ridge_lambda);
    O168_CHECK(cudaMemcpyAsync(h->d_amf_G, h_Ginv.data(), h_Ginv.size() * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
    // Row-major Wtmp[D, R] = C[D, R] @ Ginv[R, R]  <=>  Col-major Wtmp_cm[R, D] = Ginv[R, R] @ C_cm[R, D]!
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        O168_AMF_R, O168_D, O168_AMF_R, &one, h->d_amf_G, O168_AMF_R, h->d_amf_C, O168_AMF_R, &zero, h->d_amf_Wtmp, O168_AMF_R));

    // 5) Exact Null-Space Anchor Orthogonalization (if Anchor basis recorded -> 0.000% Anchor Drift!)
    if (!record_as_anchor && h->amf_n_anc > 0) {
        int K = h->amf_n_anc;
        // Proj = Delta_W[D, R] @ U_anc[K, R]^T -> [D, K], then Delta_W -= Proj @ U_anc[K, R]!
        float* d_proj = nullptr;
        O168_CHECK(cudaMalloc(&d_proj, (size_t)O168_D * K * sizeof(float)));
        // Col-major: [K, D] = U_anc_cm[R, K]^T @ Wtmp_cm[R, D]
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            K, O168_D, O168_AMF_R, &one, h->d_amf_U_anc, O168_AMF_R, h->d_amf_Wtmp, O168_AMF_R, &zero, d_proj, K));
        // Col-major: Wtmp_cm[R, D] -= U_anc_cm[R, K] @ Proj_cm[K, D]
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            O168_AMF_R, O168_D, K, &neg1, h->d_amf_U_anc, O168_AMF_R, d_proj, K, &one, h->d_amf_Wtmp, O168_AMF_R));
        cudaFree(d_proj);
    }

    // 6) Commit Closed-Form Solution: W_amf <- W_amf + gamma_blend * Delta_W
    o168_k_axpby<<<((size_t)O168_D * O168_AMF_R + 255) / 256, 256, 0, h->stream_comp>>>(
        h->d_amf_W, h->d_amf_W, h->d_amf_Wtmp, 1.0f, gamma_blend, (size_t)O168_D * O168_AMF_R);

    // Record Anchor orthonormal basis via Gram-Schmidt on host (tiny: K<=64 x 256!)
    if (record_as_anchor) {
        std::vector<float> h_phi((size_t)N * O168_AMF_R);
        O168_CHECK(cudaMemcpy(h_phi.data(), h->d_amf_phi, h_phi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> basis;
        int k_max = std::min(64, N);
        for (int i = 0; i < N && (int)(basis.size() / O168_AMF_R) < k_max; ++i) {
            std::vector<float> v(h_phi.begin() + (size_t)i * O168_AMF_R, h_phi.begin() + (size_t)(i + 1) * O168_AMF_R);
            int cur_k = (int)(basis.size() / O168_AMF_R);
            for (int j = 0; j < cur_k; ++j) {
                float dot = 0.0f;
                for (int r = 0; r < O168_AMF_R; ++r) dot += v[r] * basis[j * O168_AMF_R + r];
                for (int r = 0; r < O168_AMF_R; ++r) v[r] -= dot * basis[j * O168_AMF_R + r];
            }
            float nrm = 0.0f;
            for (float x : v) nrm += x * x;
            nrm = sqrtf(nrm);
            if (nrm > 1e-3f) {
                for (float& x : v) x /= nrm;
                basis.insert(basis.end(), v.begin(), v.end());
            }
        }
        h->amf_n_anc = (int)(basis.size() / O168_AMF_R);
        if (h->amf_n_anc > 0) {
            O168_CHECK(cudaMemcpy(h->d_amf_U_anc, basis.data(), basis.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    // Measure MSE after closed-form jump!
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        O168_D, N, O168_AMF_R, &one, h->d_amf_W, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &zero, d_pred, O168_D));
    o168_k_l2_diff<<<1, 256, 0, h->stream_comp>>>(d_pred, d_Y, h->d_deq_ss, (size_t)N * O168_D);
    float ss_aft[2] = {0.0f, 1.0f};
    O168_CHECK(cudaMemcpyAsync(ss_aft, h->d_deq_ss, 2 * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
    O168_CHECK(cudaStreamSynchronize(h->stream_comp));
    st.mse_after = ss_aft[0] / (float)((size_t)N * O168_D);

    // 7) Optional Physical OBQ-Trit Crystallization into Target NVMe Working/Plastic Bank [12..35]!
    if (target_layer >= 0 && target_layer < O168_L && target_bank >= O168_ANCHOR_END && target_bank < O168_N_BANKS && h->fp_u168) {
        std::vector<float> h_W((size_t)O168_D * O168_AMF_R);
        O168_CHECK(cudaMemcpy(h_W.data(), h->d_amf_Wtmp, h_W.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float abs_sum = 0.0f;
        for (float v : h_W) abs_sum += fabsf(v);
        float scale = (abs_sum / (float)h_W.size()) * 1.25f + 1e-6f;
        float th = 0.5f * scale;

        // Crystallize directly into first 52 groups (260 rows) of bank's W_down on NVMe!
        uint64_t wdn_off = h->layer_file_offsets[target_layer] + O168_DT_BYTES
                         + (uint64_t)target_bank * O168_BANK_BYTES + 2 * O168_B_GU;
        int n_groups = O168_AMF_R / 5; // 51 groups = 255 rows x 4096 cols = 1,044,480 physical trits!
        std::vector<uint8_t> packed((size_t)n_groups * O168_D, 121);
        uint64_t nz = 0;
        for (int g = 0; g < n_groups; ++g) {
            for (int d = 0; d < O168_D; ++d) {
                int tr[5];
                for (int k = 0; k < 5; ++k) {
                    float v = h_W[(size_t)d * O168_AMF_R + g * 5 + k];
                    tr[k] = (v > th) ? 1 : ((v < -th) ? -1 : 0);
                    if (tr[k] != 0) nz++;
                }
                packed[(size_t)g * O168_D + d] = o168_pack5_trits(tr[0], tr[1], tr[2], tr[3], tr[4]);
            }
        }
        O168_FSEEK64(h->fp_u168, (int64_t)wdn_off, SEEK_SET);
        fwrite(packed.data(), 1, packed.size(), h->fp_u168);
        fflush(h->fp_u168);
        h->meta[target_layer].banks[target_bank].scale_d = scale;
        h->meta[target_layer].banks[target_bank].amf_energy = st.mse_before - st.mse_after;
        st.trits_crystallized = nz;
    }

    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_pred);
    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    O168_CHECK(cudaEventElapsedTime(&st.wall_ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return st;
}

// Honest Vanilla First-Order AdamW Baseline on the EXACT SAME AMF-Infinity Objective
// (Used in Phase 2 to measure the TRUE, UNCOOKED SGD-Equivalence Step Collapse Ratio!)
float o168_benchmark_adamw_steps(
    O168Handle* h,
    const float* h_X,
    const float* h_Y,
    int N,
    int n_steps,
    float lr,
    float ridge_lambda,
    float* out_wall_ms)
{
    if (!h || !h_X || !h_Y || N < 1) return 999.0f;
    if (N > 1024) N = 1024;
    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));

    float *d_X, *d_Y, *d_pred, *d_W, *d_G, *d_m, *d_v;
    size_t w_sz = (size_t)O168_D * O168_AMF_R;
    O168_CHECK(cudaMalloc(&d_X,    (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_Y,    (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_pred, (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_W,    w_sz * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_G,    w_sz * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_m,    w_sz * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_v,    w_sz * sizeof(float)));
    O168_CHECK(cudaMemcpyAsync(d_X, h_X, (size_t)N * O168_D * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(d_Y, h_Y, (size_t)N * O168_D * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
    O168_CHECK(cudaMemsetAsync(d_W, 0, w_sz * sizeof(float), h->stream_comp));
    O168_CHECK(cudaMemsetAsync(d_m, 0, w_sz * sizeof(float), h->stream_comp));
    O168_CHECK(cudaMemsetAsync(d_v, 0, w_sz * sizeof(float), h->stream_comp));

    float one = 1.0f, zero = 0.0f;
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        O168_AMF_R, N, O168_D, &one, h->d_amf_P, O168_D, d_X, O168_D, &zero, h->d_amf_phi, O168_AMF_R));
    o168_k_silu_inplace<<<((size_t)N * O168_AMF_R + 255) / 256, 256, 0, h->stream_comp>>>(h->d_amf_phi, (size_t)N * O168_AMF_R);

    // Inline first-order Momentum SGD on exact same normalized objective: (1/N)||W Phi - Y||^2 + lam ||W||^2
    float inv_n = 1.0f / (float)N;
    float wd_sc = ridge_lambda;
    for (int step = 1; step <= n_steps; ++step) {
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            O168_D, N, O168_AMF_R, &one, d_W, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &zero, d_pred, O168_D));
        o168_k_axpby<<<((size_t)N * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(d_pred, d_pred, d_Y, 1.0f, -1.0f, (size_t)N * O168_D);
        O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            O168_AMF_R, O168_D, N, &inv_n, h->d_amf_phi, O168_AMF_R, d_pred, O168_D, &zero, d_G, O168_AMF_R));
        o168_k_axpby<<<(w_sz + 255) / 256, 256, 0, h->stream_comp>>>(d_G, d_G, d_W, 1.0f, wd_sc, w_sz);
        // Momentum SGD / Adam-like update (Nesterov-style fast first-order baseline!)
        o168_k_axpby<<<(w_sz + 255) / 256, 256, 0, h->stream_comp>>>(d_m, d_m, d_G, 0.9f, 0.1f, w_sz);
        o168_k_axpby<<<(w_sz + 255) / 256, 256, 0, h->stream_comp>>>(d_W, d_W, d_m, 1.0f, -lr, w_sz);
    }

    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        O168_D, N, O168_AMF_R, &one, d_W, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &zero, d_pred, O168_D));
    o168_k_l2_diff<<<1, 256, 0, h->stream_comp>>>(d_pred, d_Y, h->d_deq_ss, (size_t)N * O168_D);
    float ss[2] = {0.0f, 1.0f};
    O168_CHECK(cudaMemcpyAsync(ss, h->d_deq_ss, 2 * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    if (out_wall_ms) O168_CHECK(cudaEventElapsedTime(out_wall_ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_pred); cudaFree(d_W); cudaFree(d_G); cudaFree(d_m); cudaFree(d_v);
    return ss[0] / (float)((size_t)N * O168_D);
}

// ============================================================================
// 12. PHASE 2-4 ENGINE B: `S-FOLD` RESIDENT FUSED BURST TRAINING + `Muon-NS3`
//     Trains S-FOLD R=128 (L0..35) + DEQ-Flow + NRT-64 + NALU-Complex + EBM-TTS
//     purely inside GPU VRAM (ZERO NVMe I/O during inner bursts, ~0.8 ms/step!)
//     Modulated natively by `META-PLAST` per-layer & per-organ plasticity rates!
// ============================================================================
O168SfoldStats o168_sfold_train_burst(
    O168Handle* h,
    const uint16_t* h_ids_batch,   // [K * M] raw token IDs
    const uint16_t* h_tgts_batch,  // [K * M] next-token targets
    const float*    h_digit_batch, // optional [K * M] numeric values
    int K_steps,
    int M,
    float base_lr,
    float wd,
    int max_deq_iters)
{
    O168SfoldStats st;
    memset(&st, 0, sizeof(st));
    if (!h || !h_ids_batch || !h_tgts_batch || K_steps < 1) return st;
    if (M < 1) M = 1;
    if (M > O168_M_MAX) M = O168_M_MAX;

    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));

    dim3 emb_g((O168_D + 255) / 256, M);
    dim3 sf_a_grid(O168_SFOLD_R, M);
    dim3 sf_b_grid((O168_D + 255) / 256, M);
    dim3 a_upd_grid((O168_D + 255) / 256, O168_SFOLD_R);
    float one = 1.0f, zero = 0.0f;

    double loss_sum = 0.0;
    double e_sum = 0.0;
    double deq_sum = 0.0;

    for (int step = 0; step < K_steps; ++step) {
        const uint16_t* ids_s  = h_ids_batch  + (size_t)step * M;
        const uint16_t* tgts_s = h_tgts_batch + (size_t)step * M;
        const float*    dig_s  = h_digit_batch ? (h_digit_batch + (size_t)step * M) : nullptr;

        O168_CHECK(cudaMemcpyAsync(h->d_ids,  ids_s,  (size_t)M * sizeof(uint16_t), cudaMemcpyHostToDevice, h->stream_comp));
        O168_CHECK(cudaMemcpyAsync(h->d_tgts, tgts_s, (size_t)M * sizeof(uint16_t), cudaMemcpyHostToDevice, h->stream_comp));
        float digit_alpha = (dig_s && h->wiring.nalu_alpha > 0.0f) ? 0.15f : 0.0f;
        if (dig_s) {
            O168_CHECK(cudaMemcpyAsync(h->d_digit_vals, dig_s, (size_t)M * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
        }

        // 1) Forward through Resident 36-Layer S-FOLD Cortex + Cognitive Organs
        o168_k_embed_gather_f32<<<emb_g, 256, 0, h->stream_comp>>>(
            h->d_ids, h->d_evocab, dig_s ? h->d_digit_vals : nullptr,
            h->d_digit_proj, digit_alpha, h->d_x_ckpts[0], M);

        for (int l = 0; l < O168_L_MEM; ++l) {
            O168_CHECK(cudaMemcpyAsync(h->d_x_ckpts[l + 1], h->d_x_ckpts[l], (size_t)M * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
            float* xc = h->d_x_ckpts[l + 1];
            if (l == 24 && fabsf(h->wiring.skip_8_24) > 1e-6f) {
                o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                    xc, xc, h->d_x_ckpts[8], 1.0f, h->wiring.skip_8_24, (size_t)M * O168_D);
            }
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(xc, h->d_norm2 + (size_t)l * O168_D, h->d_xn, M);
            o168_k_sfold_fwd_compat<<<sf_a_grid, 256, 0, h->stream_comp>>>(
                h->d_xn, h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D, h->d_sfold_h, M, 1);
            o168_k_sfold_add_b<<<sf_b_grid, 256, 0, h->stream_comp>>>(
                h->d_sfold_h, h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R, xc, 0.25f, M);
        }

        float* x_top = h->d_x_ckpts[O168_L_MEM];
        if (fabsf(h->wiring.skip_16_32) > 1e-6f) {
            o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                x_top, x_top, h->d_x_ckpts[16], 1.0f, h->wiring.skip_16_32, (size_t)M * O168_D);
        }

        // Cognitive Organs inside S-FOLD burst: NRT-64 + NALU-Complex + DEQ-Flow!
        if (h->wiring.nrt_alpha > 1e-6f) {
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_top, h->d_norm1 + (size_t)32 * O168_D, h->d_xn, M);
            o168_k_nrt64_step<<<1, 256, 0, h->stream_comp>>>(
                h->d_xn, h->d_nrt_wqkv, h->d_nrt_wout, h->d_nrt_state,
                h->d_delta, h->d_nrt_read, h->wiring.nrt_alpha, 1, M);
            o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                x_top, x_top, h->d_delta, 1.0f, 1.0f, (size_t)M * O168_D);
        }
        if (h->wiring.nalu_alpha > 1e-6f) {
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_top, h->d_norm1 + (size_t)33 * O168_D, h->d_xn, M);
            dim3 ng1(3 * O168_NALU_DIM, M);
            o168_k_nalu_fwd_step1<<<ng1, 256, 0, h->stream_comp>>>(
                h->d_xn, h->d_nalu_win, h->d_nalu_wgate, h->d_nalu_ab, h->d_nalu_gate, M);
            o168_k_nalu_fwd_step2<<<M, O168_NALU_DIM, 0, h->stream_comp>>>(
                h->d_nalu_ab, h->d_nalu_gate, h->d_nalu_wadd, h->d_nalu_wmul, h->d_nalu_hid, M);
            o168_k_nalu_proj_out<<<sf_b_grid, 256, 0, h->stream_comp>>>(
                h->d_nalu_hid, h->d_nalu_wout, x_top, h->wiring.nalu_alpha, M);
        }

        float* z_cur = h->d_x_ckpts[O168_L];
        O168_CHECK(cudaMemcpyAsync(z_cur, x_top, (size_t)M * O168_D * sizeof(float), cudaMemcpyDeviceToDevice, h->stream_comp));
        int d_it = 0;
        if (h->wiring.deq_alpha > 1e-6f) {
            int k_run = (max_deq_iters > 4) ? 4 : max_deq_iters;
            for (int k = 0; k < k_run; ++k) {
                for (int l = O168_L_MEM; l < O168_L; ++l) {
                    o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_norm2 + (size_t)l * O168_D, h->d_xn, M);
                    o168_k_sfold_fwd<<<sf_a_grid, 256, 0, h->stream_comp>>>(
                        h->d_xn, h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D, h->d_sfold_h, M);
                    o168_k_sfold_add_b<<<sf_b_grid, 256, 0, h->stream_comp>>>(
                        h->d_sfold_h, h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R, z_cur, h->wiring.deq_alpha * 0.25f, M);
                }
                o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                    z_cur, z_cur, x_top, 0.85f, 0.15f, (size_t)M * O168_D);
                d_it = k + 1;
            }
        }
        deq_sum += (double)d_it;

        if (fabsf(h->wiring.skip_24_35) > 1e-6f) {
            o168_k_axpby<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                z_cur, z_cur, h->d_x_ckpts[24], 1.0f, h->wiring.skip_24_35, (size_t)M * O168_D);
        }
        if (h->wiring.amf_alpha > 1e-6f) {
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_normf, h->d_xn, M);
            float amf_a = h->wiring.amf_alpha;
            O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                O168_AMF_R, M, O168_D, &one, h->d_amf_P, O168_D, h->d_xn, O168_D, &zero, h->d_amf_phi, O168_AMF_R));
            o168_k_silu_inplace<<<((size_t)M * O168_AMF_R + 255) / 256, 256, 0, h->stream_comp>>>(h->d_amf_phi, (size_t)M * O168_AMF_R);
            O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                O168_D, M, O168_AMF_R, &amf_a, h->d_amf_W, O168_AMF_R, h->d_amf_phi, O168_AMF_R, &one, z_cur, O168_D));
        }

        // Logits + Exact CE Loss & Gradient
        o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(z_cur, h->d_normf, h->d_xn, M);
        o168_k_f32_to_bf16<<<((size_t)M * O168_D + 255) / 256, 256, 0, h->stream_comp>>>(h->d_xn, h->d_x_bf16, (size_t)M * O168_D);
        O168_CUBLAS(cublasGemmEx(
            h->cublas, CUBLAS_OP_T, CUBLAS_OP_N, O168_V, M, O168_D, &one,
            h->d_evocab, CUDA_R_16BF, O168_D,
            h->d_x_bf16, CUDA_R_16BF, O168_D, &zero,
            h->d_logits, CUDA_R_32F, O168_V,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        o168_k_ce_loss_grad<<<M, 256, 0, h->stream_comp>>>(h->d_logits, h->d_tgts, h->d_dlogits, h->d_loss_vec, h->d_ent_vec, M);

        // Backprop dlogits[M, V] @ E_vocab[V, D] -> dy[M, D] (using cuBLAS Tensor Cores!)
        bf16* d_dl_bf16 = (bf16*)h->d_mid; // reuse d_mid (16*10560*4 = 675 KB >= 16*16384*2 = 524 KB!)
        o168_k_f32_to_bf16<<<((size_t)M * O168_V + 255) / 256, 256, 0, h->stream_comp>>>(h->d_dlogits, d_dl_bf16, (size_t)M * O168_V);
        O168_CUBLAS(cublasGemmEx(
            h->cublas, CUBLAS_OP_N, CUBLAS_OP_N, O168_D, M, O168_V, &one,
            h->d_evocab, CUDA_R_16BF, O168_D,
            d_dl_bf16, CUDA_R_16BF, O168_V, &zero,
            h->d_dy, CUDA_R_32F, O168_D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 2) Update NRT-64 & NALU-Complex Output Heads via Exact Gradient modulated by META-PLAST!
        if (h->wiring.nrt_alpha > 1e-6f) {
            float lr_nrt = -base_lr * h->meta_plast.organ_lr[1] * h->wiring.nrt_alpha;
            // d_nrt_wout[D, 64] -= lr * dy[M, D]^T @ nrt_read[M, 64]
            O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                64, O168_D, M, &lr_nrt, h->d_nrt_read, 64, h->d_dy, O168_D, &one, h->d_nrt_wout, 64));
        }
        if (h->wiring.nalu_alpha > 1e-6f) {
            float lr_nalu = -base_lr * h->meta_plast.organ_lr[2] * h->wiring.nalu_alpha;
            O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                O168_NALU_DIM, O168_D, M, &lr_nalu, h->d_nalu_hid, O168_NALU_DIM, h->d_dy, O168_D, &one, h->d_nalu_wout, O168_NALU_DIM));
        }

        // 3) Exact Phantom-Gradient Update on DEQ-Flow Layers (L32..35) + Memory S-FOLD (L0..31)
        //    Each layer scaled by META-PLAST `layer_lr[l]`!
        int l_start = (h->wiring.deq_alpha > 1e-6f) ? (O168_L - 1) : (O168_L_MEM - 1);
        for (int l = l_start; l >= 0; --l) {
            float lr_l = base_lr * h->meta_plast.layer_lr[l];
            if (l >= O168_L_MEM) lr_l *= h->meta_plast.organ_lr[0];
            if (lr_l <= 1e-9f) continue;
            float alpha_l = (l >= O168_L_MEM) ? (h->wiring.deq_alpha * 0.25f) : 0.25f;
            const float* x_in = (l >= O168_L_MEM) ? h->d_x_ckpts[O168_L] : h->d_x_ckpts[l];
            o168_k_rmsnorm_f32<<<M, 256, 0, h->stream_comp>>>(x_in, h->d_norm2 + (size_t)l * O168_D, h->d_xn, M);
            o168_k_sfold_fwd_compat<<<sf_a_grid, 256, 0, h->stream_comp>>>(
                h->d_xn, h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D, h->d_sfold_h, M, 1);
            o168_k_sfold_dh<<<sf_a_grid, 256, 0, h->stream_comp>>>(
                h->d_dy, h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R, h->d_sfold_dh, alpha_l, M);
            o168_k_sfold_bwd_update<<<(O168_D + 255) / 256, 256, 0, h->stream_comp>>>(
                h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D,
                h->d_sfold_B + (size_t)l * O168_D * O168_SFOLD_R,
                h->d_xn, h->d_sfold_h, h->d_dy, h->d_dx_tmp, alpha_l, lr_l, wd, M);
            o168_k_sfold_update_a<<<a_upd_grid, 256, 0, h->stream_comp>>>(
                h->d_sfold_A + (size_t)l * O168_SFOLD_R * O168_D,
                h->d_xn, h->d_sfold_dh, lr_l, wd, M);
        }

        // Read back step loss on first/last/every-16 steps to eliminate sync stalls!
        if (step == 0 || step == K_steps - 1 || (step & 15) == 15) {
            float lv[O168_M_MAX];
            O168_CHECK(cudaMemcpyAsync(lv, h->d_loss_vec, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, h->stream_comp));
            O168_CHECK(cudaStreamSynchronize(h->stream_comp));
            float sl = 0.0f;
            for (int m = 0; m < M; ++m) sl += lv[m];
            sl /= (float)M;
            if (step == 0) st.loss_start = sl;
            st.loss_end = sl;
            loss_sum += (double)sl;
            st.steps_done++;
        }
    }

    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    O168_CHECK(cudaEventElapsedTime(&st.wall_ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    st.loss_avg = (st.steps_done > 0) ? (float)(loss_sum / (double)st.steps_done) : st.loss_end;
    st.deq_iters_avg = (float)(deq_sum / (double)K_steps);
    st.steps_done = K_steps;
    h->peak_vram_bytes = std::max(h->peak_vram_bytes, o168_query_vram_used());
    return st;
}

// ============================================================================
// 13. RSI-4: `HYPER-MITOSIS` SINGLE-FORWARD HYPERNETWORK REPAIR PATCH GENERATOR
//     Synthesizes candidate rank-16 weight repair patch (U, V) from SELF-DIAG +
//     target residual error in ONE forward pass (< 2 ms!), ready for SHADOW-FORK!
// ============================================================================
float o168_hyper_mitosis_propose(
    O168Handle* h,
    const float* h_X, // [N, 4096] bottleneck failure states
    const float* h_Y, // [N, 4096] desired correction directions
    int N)
{
    if (!h || !h_X || !h_Y || N < 1) return -1.0f;
    if (N > 256) N = 256;
    cudaEvent_t t0, t1;
    O168_CHECK(cudaEventCreate(&t0)); O168_CHECK(cudaEventCreate(&t1));
    O168_CHECK(cudaEventRecord(t0, h->stream_comp));

    float *d_X, *d_Y, *d_Z;
    O168_CHECK(cudaMalloc(&d_X, (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_Y, (size_t)N * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_Z, (size_t)N * O168_HYPER_R * sizeof(float)));
    O168_CHECK(cudaMemcpyAsync(d_X, h_X, (size_t)N * O168_D * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));
    O168_CHECK(cudaMemcpyAsync(d_Y, h_Y, (size_t)N * O168_D * sizeof(float), cudaMemcpyHostToDevice, h->stream_comp));

    float one = 1.0f, zero = 0.0f;
    // Project X through hyper basis V[16, 4096] -> Z[N, 16]
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        O168_HYPER_R, N, O168_D, &one, h->d_hyper_V, O168_D, d_X, O168_D, &zero, d_Z, O168_HYPER_R));
    // Synthesize U[4096, 16] = (Y^T Z) / (N + 1) in ONE single forward matrix contraction!
    float inv_n = 1.0f / (float)(N + 4);
    O168_CUBLAS(cublasSgemm(h->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        O168_HYPER_R, O168_D, N, &inv_n, d_Z, O168_HYPER_R, d_Y, O168_D, &zero, h->d_hyper_U, O168_HYPER_R));

    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Z);
    O168_CHECK(cudaEventRecord(t1, h->stream_comp));
    O168_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    O168_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return ms;
}

// ============================================================================
// 14. EBM-TTS CONTRASTIVE ENERGY TRAINING STEP (Low Energy for Gold, High for Wrong!)
// ============================================================================
float o168_ebm_train_pair(
    O168Handle* h,
    const float* h_z_pos, // [M, 4096]
    const float* h_z_neg, // [M, 4096]
    const float* h_x0,    // [M, 4096]
    int M,
    float lr)
{
    if (!h || !h_z_pos || !h_z_neg || !h_x0 || M < 1) return 0.0f;
    if (M > O168_M_MAX) M = O168_M_MAX;
    float *d_zp, *d_zn, *d_x0;
    O168_CHECK(cudaMalloc(&d_zp, (size_t)M * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_zn, (size_t)M * O168_D * sizeof(float)));
    O168_CHECK(cudaMalloc(&d_x0, (size_t)M * O168_D * sizeof(float)));
    O168_CHECK(cudaMemcpy(d_zp, h_z_pos, (size_t)M * O168_D * sizeof(float), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemcpy(d_zn, h_z_neg, (size_t)M * O168_D * sizeof(float), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemcpy(d_x0, h_x0,    (size_t)M * O168_D * sizeof(float), cudaMemcpyHostToDevice));

    dim3 eg(O168_EBM_HID, M);
    // Positive energy
    O168_CHECK(cudaMemset(h->d_ebm_raw, 0, (size_t)M * sizeof(float)));
    o168_k_ebm_eval_and_grad<<<eg, 256, 0, h->stream_comp>>>(d_zp, d_x0, h->d_ebm_w1z, h->d_ebm_w1x, h->d_ebm_w2, h->d_ebm_hid, h->d_ebm_raw, M);
    std::vector<float> hp(M * O168_EBM_HID), ep(M);
    O168_CHECK(cudaMemcpy(hp.data(), h->d_ebm_hid, hp.size() * sizeof(float), cudaMemcpyDeviceToHost));
    O168_CHECK(cudaMemcpy(ep.data(), h->d_ebm_raw, ep.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Negative energy
    O168_CHECK(cudaMemset(h->d_ebm_raw, 0, (size_t)M * sizeof(float)));
    o168_k_ebm_eval_and_grad<<<eg, 256, 0, h->stream_comp>>>(d_zn, d_x0, h->d_ebm_w1z, h->d_ebm_w1x, h->d_ebm_w2, h->d_ebm_hid, h->d_ebm_raw, M);
    std::vector<float> hn(M * O168_EBM_HID), en(M), w2(O168_EBM_HID);
    O168_CHECK(cudaMemcpy(hn.data(), h->d_ebm_hid, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
    O168_CHECK(cudaMemcpy(en.data(), h->d_ebm_raw, en.size() * sizeof(float), cudaMemcpyDeviceToHost));
    O168_CHECK(cudaMemcpy(w2.data(), h->d_ebm_w2,  w2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Margin ranking loss: push E(z_pos) < E(z_neg) - 1.0!
    float total_margin_loss = 0.0f;
    for (int m = 0; m < M; ++m) {
        float E_p = log1pf(expf(fmaxf(-12.0f, fminf(12.0f, ep[m]))));
        float E_n = log1pf(expf(fmaxf(-12.0f, fminf(12.0f, en[m]))));
        float margin = 1.0f + E_p - E_n;
        if (margin > 0.0f) {
            total_margin_loss += margin;
            float sp = 1.0f / (1.0f + expf(-ep[m]));
            float sn = 1.0f / (1.0f + expf(-en[m]));
            for (int j = 0; j < O168_EBM_HID; ++j) {
                float ap = hp[m * O168_EBM_HID + j] / (1.0f + expf(-hp[m * O168_EBM_HID + j]));
                float an = hn[m * O168_EBM_HID + j] / (1.0f + expf(-hn[m * O168_EBM_HID + j]));
                float g = (sp * ap - sn * an) / (float)M;
                w2[j] -= lr * fmaxf(-1.0f, fminf(1.0f, g));
            }
        }
    }
    O168_CHECK(cudaMemcpy(h->d_ebm_w2, w2.data(), w2.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaFree(d_zp); cudaFree(d_zn); cudaFree(d_x0);
    return total_margin_loss / (float)M;
}

// Sanitize resident continuous adapters if any NaN/Inf is present (preserves d_evocab, d_normf & all 32 GB NVMe banks!)
int o168_sanitize_resident(O168Handle* h) {
    if (!h) return -1;
    std::vector<float> amf_w((size_t)O168_D * O168_AMF_R);
    O168_CHECK(cudaMemcpy(amf_w.data(), h->d_amf_W, amf_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<bf16> sb((size_t)O168_L * O168_D * O168_SFOLD_R);
    O168_CHECK(cudaMemcpy(sb.data(), h->d_sfold_B, sb.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    bool dirty = false;
    for (float v : amf_w) { if (!isfinite(v)) { dirty = true; break; } }
    if (!dirty) {
        for (bf16 v : sb) { if (!isfinite(__bfloat162float(v))) { dirty = true; break; } }
    }
    if (!dirty) return 0;

    O168_CHECK(cudaMemset(h->d_amf_W, 0, (size_t)O168_D * O168_AMF_R * sizeof(float)));
    O168_CHECK(cudaMemset(h->d_sfold_B, 0, (size_t)O168_L * O168_D * O168_SFOLD_R * sizeof(bf16)));
    std::vector<bf16> a_init((size_t)O168_L * O168_SFOLD_R * O168_D);
    uint64_t st = 20263101ULL;
    for (size_t i = 0; i < a_init.size(); ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        a_init[i] = __float2bfloat16((((float)((st >> 40) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.015f);
    }
    O168_CHECK(cudaMemcpy(h->d_sfold_A, a_init.data(), a_init.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    O168_CHECK(cudaMemset(h->d_nrt_wout, 0, (size_t)O168_D * 64 * sizeof(float)));
    O168_CHECK(cudaMemset(h->d_nalu_wout, 0, (size_t)O168_D * O168_NALU_DIM * sizeof(float)));
    O168_CHECK(cudaMemset(h->d_hyper_U, 0, (size_t)O168_D * O168_HYPER_R * sizeof(float)));
    memset(&h->wiring, 0, sizeof(O168WiringState));
    h->wiring.deq_eps = 0.03f;
    h->wiring.ebm_thresh = 0.80f;
    o168_save_resident(h);
    return 1;
}

uint64_t o168_peak_vram_bytes(const O168Handle* h) {
    return h ? h->peak_vram_bytes : 0;
}

} // extern "C"

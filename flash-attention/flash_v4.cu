    #include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#if __CUDACC_VER_MAJOR__ >= 11
#include <cuda_pipeline.h>
#endif

using namespace nvcuda;

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int B  = 1;
constexpr int H  = 8;
constexpr int D  = 64;
constexpr int BR = 64;
constexpr int BC = 32;
constexpr int WARPS   = 4;
constexpr int THREADS = WARPS * 32; // 128

constexpr int LDK = D + 8;
constexpr int LDS = BC + 4;
constexpr int LDP = BC + 8;

constexpr int KV_TILE_BYTES = BC * LDK * 2;           //  4608 bytes per buffer
constexpr int KS_OFF        = 0;                      //  Ks[2]: 9216 bytes
constexpr int VS_OFF        = KS_OFF + 2 * KV_TILE_BYTES; //  Vs[2]: 9216 bytes
constexpr int SS_OFF        = VS_OFF + 2 * KV_TILE_BYTES; //  Ss:    9216 bytes
constexpr int CORR_OFF      = SS_OFF + BR * LDS * 4;      //  offset 27648
constexpr int SMEM4         = CORR_OFF + WARPS * 16 * 4;  //  27904 bytes (~27.2 KB -> 3 blocks/SM on L4 & A100)

__global__ void __launch_bounds__(THREADS, 3)
flash_v4_cpasync(const half* __restrict__ Q, const half* __restrict__ K,
                 const half* __restrict__ V, half* __restrict__ O, int N, float scale) {
    __shared__ __align__(32) unsigned char smem[SMEM4];
    half*  Ks_base = reinterpret_cast<half*>(smem + KS_OFF);
    half*  Vs_base = reinterpret_cast<half*>(smem + VS_OFF);
    float* Ss      = reinterpret_cast<float*>(smem + SS_OFF);
    float* CorrS   = reinterpret_cast<float*>(smem + CORR_OFF);

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int bh = blockIdx.y, row0 = blockIdx.x * BR;
    const half* Kb = K + (size_t)bh * N * D;
    const half* Vb = V + (size_t)bh * N * D;

    float* Sw    = Ss + warp * 16 * LDS;
    half*  Pw    = reinterpret_cast<half*>(Sw);
    float* corrW = CorrS + warp * 16;

    // Discover WMMA accumulator row mapping dynamically
    for (int idx = lane; idx < 256; idx += 32) Sw[(idx / 16) * LDS + (idx % 16)] = (float)(idx / 16);
    __syncwarp();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rowFrag;
    wmma::load_matrix_sync(rowFrag, Sw, LDS, wmma::mem_row_major);
    int rowOf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) rowOf[i] = (int)rowFrag.x[i];
    __syncwarp();

    // Load Q into WMMA fragments (kept in registers for entire kernel)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qf[D / 16];
    const half* Qw = Q + ((size_t)bh * N + row0 + warp * 16) * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) wmma::load_matrix_sync(qf[kk], Qw + kk * 16, D);

    // Output accumulators in registers
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[D / 16];
#pragma unroll
    for (int c = 0; c < D / 16; c++) wmma::fill_fragment(oacc[c], 0.0f);

    const int r = lane >> 1, h = lane & 1;
    float m_r = -INFINITY, l_r = 0.0f;

    auto issueAsyncKV = [&](int buf, int t0) {
        half* Ks = Ks_base + buf * (BC * LDK);
        half* Vs = Vs_base + buf * (BC * LDK);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid + i * THREADS, rr = idx / (D / 8), cc = idx % (D / 8);
#if __CUDA_ARCH__ >= 800
            __pipeline_memcpy_async(&Ks[rr * LDK + cc * 8], &Kb[(size_t)(t0 + rr) * D + cc * 8], sizeof(uint4));
            __pipeline_memcpy_async(&Vs[rr * LDK + cc * 8], &Vb[(size_t)(t0 + rr) * D + cc * 8], sizeof(uint4));
#else
            *reinterpret_cast<uint4*>(&Ks[rr * LDK + cc * 8]) =
                *reinterpret_cast<const uint4*>(&Kb[(size_t)(t0 + rr) * D + cc * 8]);
            *reinterpret_cast<uint4*>(&Vs[rr * LDK + cc * 8]) =
                *reinterpret_cast<const uint4*>(&Vb[(size_t)(t0 + rr) * D + cc * 8]);
#endif
        }
#if __CUDA_ARCH__ >= 800
        __pipeline_commit();
#endif
    };

    // Prologue: async-load tile 0 into buffer 0
    issueAsyncKV(0, 0);
#if __CUDA_ARCH__ >= 800
    __pipeline_wait_prior(0);
#endif
    __syncthreads();

    int buf = 0;
    for (int t0 = 0; t0 < N; t0 += BC) {
        const bool hasNext = (t0 + BC < N);
        if (hasNext) issueAsyncKV(buf ^ 1, t0 + BC);

        half* Ks = Ks_base + buf * (BC * LDK);
        half* Vs = Vs_base + buf * (BC * LDK);

        // S = Q * K^T
#pragma unroll
        for (int j = 0; j < BC / 16; j++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < D / 16; kk++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kf;
                wmma::load_matrix_sync(kf, &Ks[(j * 16) * LDK + kk * 16], LDK);
                wmma::mma_sync(sacc, qf[kk], kf, sacc);
            }
            wmma::store_matrix_sync(&Sw[j * 16], sacc, LDS, wmma::mem_row_major);
        }
        __syncwarp();

        // Online softmax
        float sv[16], mx = -INFINITY;
#pragma unroll
        for (int g = 0; g < 4; g++) {
            float4 v4 = reinterpret_cast<const float4*>(&Sw[r * LDS + h * 16])[g];
            sv[g * 4 + 0] = v4.x * scale;
            sv[g * 4 + 1] = v4.y * scale;
            sv[g * 4 + 2] = v4.z * scale;
            sv[g * 4 + 3] = v4.w * scale;
            mx = fmaxf(mx, fmaxf(fmaxf(sv[g * 4 + 0], sv[g * 4 + 1]),
                                 fmaxf(sv[g * 4 + 2], sv[g * 4 + 3])));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        float m_new = fmaxf(m_r, mx), corr = __expf(m_r - m_new);
        __syncwarp();

        float sum = 0.0f;
        uint4 pvec[2];
        half2* ph2 = reinterpret_cast<half2*>(pvec);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            float p0 = __expf(sv[2 * c] - m_new);
            float p1 = __expf(sv[2 * c + 1] - m_new);
            sum += p0 + p1;
            ph2[c] = __floats2half2_rn(p0, p1);
        }
        uint4* p_dst = reinterpret_cast<uint4*>(&Pw[r * LDP + h * 16]);
        p_dst[0] = pvec[0];
        p_dst[1] = pvec[1];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        l_r = l_r * corr + sum;
        m_r = m_new;
        if (h == 0) corrW[r] = corr;
        __syncwarp();

        // Rescale O accumulator
#pragma unroll
        for (int c = 0; c < D / 16; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) oacc[c].x[i] *= corrW[rowOf[i]];

        // O += P * V
#pragma unroll
        for (int k = 0; k < BC / 16; k++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf;
            wmma::load_matrix_sync(pf, &Pw[k * 16], LDP);
#pragma unroll
            for (int c = 0; c < D / 16; c++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, &Vs[(k * 16) * LDK + c * 16], LDK);
                wmma::mma_sync(oacc[c], pf, vf, oacc[c]);
            }
        }

        if (hasNext) {
#if __CUDA_ARCH__ >= 800
            __pipeline_wait_prior(0);
#endif
            __syncthreads(); // Only ONE barrier per tile instead of two
        }
        buf ^= 1;
    }

    // Final normalization O / l
    __syncthreads();
    if (h == 0) corrW[r] = 1.0f / l_r;
    __syncwarp();
#pragma unroll
    for (int c = 0; c < D / 16; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) oacc[c].x[i] *= corrW[rowOf[i]];

    float* Ostage = reinterpret_cast<float*>(smem) + warp * 16 * D;
#pragma unroll
    for (int c = 0; c < D / 16; c++)
        wmma::store_matrix_sync(&Ostage[c * 16], oacc[c], D, wmma::mem_row_major);
    __syncwarp();

    half* Og = O + ((size_t)bh * N + row0 + warp * 16 + r) * D + h * 32;
#pragma unroll
    for (int c = 0; c < 32; c++) Og[c] = __float2half(Ostage[r * D + h * 32 + c]);
}

// ---------- Helpers ----------
template <typename F>
float timeIt(F launch, int iters = 20) {
    for (int i = 0; i < 5; i++) launch();
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; i++) launch();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    return ms / iters;
}

static void cpuRow(const std::vector<half>& Q, const std::vector<half>& K, const std::vector<half>& V,
                   int N, int bh, int row, float scale, double* out) {
    std::vector<double> s(N);
    double mx = -1e300;
    for (int j = 0; j < N; j++) {
        double acc = 0;
        for (int d = 0; d < D; d++)
            acc += (double)__half2float(Q[((size_t)bh * N + row) * D + d]) *
                   (double)__half2float(K[((size_t)bh * N + j) * D + d]);
        s[j] = acc * scale;
        mx = std::max(mx, s[j]);
    }
    double sum = 0;
    for (int j = 0; j < N; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
    for (int d = 0; d < D; d++) {
        double acc = 0;
        for (int j = 0; j < N; j++) acc += s[j] * (double)__half2float(V[((size_t)bh * N + j) * D + d]);
        out[d] = acc / sum;
    }
}

static double checkRows(const std::vector<half>& hQ, const std::vector<half>& hK, const std::vector<half>& hV,
                        const std::vector<half>& hO, int N, float scale) {
    int checks[10][2] = {{0, 0}, {0, 15}, {0, N / 2}, {0, N - 1}, {3, 7}, {5, N / 3},
                         {H - 1, 0}, {H - 1, 17}, {H - 1, N / 2}, {H - 1, N - 1}};
    double ref[D], maxErr = 0;
    for (auto& c : checks) {
        cpuRow(hQ, hK, hV, N, c[0], c[1], scale, ref);
        for (int d = 0; d < D; d++)
            maxErr = std::max(maxErr, std::fabs(
                (double)__half2float(hO[((size_t)c[0] * N + c[1]) * D + d]) - ref[d]));
    }
    return maxErr;
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int bps4 = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps4, flash_v4_cpasync, THREADS, 0));

    printf("FlashAttention Stage 4 (cp.async 2-stage) on %s (sm_%d%d) | B=%d H=%d D=%d\n",
           prop.name, prop.major, prop.minor, B, H, D);
    printf("Active blocks/SM: %d (%d warps) | SMEM/block: %d bytes\n\n", bps4, bps4 * WARPS, SMEM4);
    printf("%6s | %12s | %10s | %10s\n", "N", "Time (ms)", "TFLOP/s", "Max Error");
    printf("------------------------------------------------\n");

    const float scale = 1.0f / std::sqrt((float)D);
    int Ns[] = {512, 1024, 2048, 4096, 8192};

    for (int N : Ns) {
        size_t elems = (size_t)B * H * N * D;
        std::vector<half> hQ(elems), hK(elems), hV(elems), hO(elems);
        srand(N);
        for (size_t i = 0; i < elems; i++) {
            hQ[i] = __float2half(rand() / (float)RAND_MAX - 0.5f);
            hK[i] = __float2half(rand() / (float)RAND_MAX - 0.5f);
            hV[i] = __float2half(rand() / (float)RAND_MAX - 0.5f);
        }

        half *dQ, *dK, *dV, *dO;
        CHECK(cudaMalloc(&dQ, elems * sizeof(half)));
        CHECK(cudaMalloc(&dK, elems * sizeof(half)));
        CHECK(cudaMalloc(&dV, elems * sizeof(half)));
        CHECK(cudaMalloc(&dO, elems * sizeof(half)));
        CHECK(cudaMemcpy(dQ, hQ.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dK, hK.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dV, hV.data(), elems * sizeof(half), cudaMemcpyHostToDevice));

        dim3 grid(N / BR, B * H);
        double flops = 4.0 * B * H * (double)N * N * D;

        CHECK(cudaMemset(dO, 0, elems * sizeof(half)));
        float ms = timeIt([&] { flash_v4_cpasync<<<grid, THREADS>>>(dQ, dK, dV, dO, N, scale); });
        CHECK(cudaMemcpy(hO.data(), dO, elems * sizeof(half), cudaMemcpyDeviceToHost));
        double err = checkRows(hQ, hK, hV, hO, N, scale);

        printf("%6d | %12.3f | %10.2f | %10.1e\n", N, ms, flops / (ms * 1e-3) / 1e12, err);

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }
    return 0;
}

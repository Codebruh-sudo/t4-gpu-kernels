#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cute/tensor.hpp>

using namespace cute;

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int B  = 1;
constexpr int H  = 8;
constexpr int D  = 64;
constexpr int BR = 64;
constexpr int BC = 64;
constexpr int THREADS = 128; // 4 warps

using SmemLayoutAtom = decltype(
    composition(Swizzle<3, 3, 3>{},
                Layout<Shape<_8, _64>, Stride<_64, _1>>{}));

using SmemLayoutQ  = decltype(tile_to_shape(SmemLayoutAtom{}, Shape<Int<BR>, Int<D>>{}));
using SmemLayoutK  = decltype(tile_to_shape(SmemLayoutAtom{}, Shape<Int<BC>, Int<D>>{}));
using SmemLayoutV  = decltype(tile_to_shape(SmemLayoutAtom{}, Shape<Int<BC>, Int<D>>{}));
using SmemLayoutVt = decltype(
    composition(SmemLayoutV{}, Layout<Shape<Int<D>, Int<BC>>, Stride<Int<BC>, _1>>{}));

struct SharedStorageV5 {
    alignas(128) half q[cosize_v<SmemLayoutQ>];
    alignas(128) half k[cosize_v<SmemLayoutK>];
    alignas(128) half v[cosize_v<SmemLayoutV>];
};

using G2SCopyAtom = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, half>;
using G2STiledCopy = decltype(make_tiled_copy(
    G2SCopyAtom{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{},
    Layout<Shape<_1, _8>>{}));

using S2GCopyAtom = Copy_Atom<UniversalCopy<cute::uint128_t>, half>;
using S2GTiledCopy = decltype(make_tiled_copy(
    S2GCopyAtom{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{},
    Layout<Shape<_1, _8>>{}));

using TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>,
    Layout<Shape<_4, _1, _1>>,
    Tile<_64, _16, _16>>;

__global__ void __launch_bounds__(THREADS, 3)
flash_v5_cute(const half* __restrict__ Q, const half* __restrict__ K,
              const half* __restrict__ V, half* __restrict__ O, int N, float scale) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    SharedStorageV5& smem = *reinterpret_cast<SharedStorageV5*>(smem_raw);

    const int tid  = threadIdx.x;
    const int bh   = blockIdx.y;
    const int row0 = blockIdx.x * BR;
    const size_t bh_offset = (size_t)bh * N * D;

    Tensor gQ_all = make_tensor(make_gmem_ptr(Q + bh_offset), make_shape(N, Int<D>{}), make_stride(Int<D>{}, _1{}));
    Tensor gK_all = make_tensor(make_gmem_ptr(K + bh_offset), make_shape(N, Int<D>{}), make_stride(Int<D>{}, _1{}));
    Tensor gV_all = make_tensor(make_gmem_ptr(V + bh_offset), make_shape(N, Int<D>{}), make_stride(Int<D>{}, _1{}));
    Tensor gO_all = make_tensor(make_gmem_ptr(O + bh_offset), make_shape(N, Int<D>{}), make_stride(Int<D>{}, _1{}));

    Tensor gQ = local_tile(gQ_all, Shape<Int<BR>, Int<D>>{}, make_coord(blockIdx.x, _0{}));
    Tensor gO = local_tile(gO_all, Shape<Int<BR>, Int<D>>{}, make_coord(blockIdx.x, _0{}));

    Tensor sQ  = make_tensor(make_smem_ptr(smem.q), SmemLayoutQ{});
    Tensor sK  = make_tensor(make_smem_ptr(smem.k), SmemLayoutK{});
    Tensor sV  = make_tensor(make_smem_ptr(smem.v), SmemLayoutV{});
    Tensor sVt = make_tensor(make_smem_ptr(smem.v), SmemLayoutVt{});

    G2STiledCopy g2s_copy;
    auto thr_g2s = g2s_copy.get_thread_slice(tid);
    Tensor tQgQ = thr_g2s.partition_S(gQ);
    Tensor tQsQ = thr_g2s.partition_D(sQ);
    Tensor tKsK = thr_g2s.partition_D(sK);
    Tensor tVsV = thr_g2s.partition_D(sV);

    // Load Q into smem once
    copy(g2s_copy, tQgQ, tQsQ);
    cp_async_fence();

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tid);

    auto s2r_copy_Q = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, half>{}, tiled_mma);
    auto s2r_copy_K = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, half>{}, tiled_mma);
    auto s2r_copy_V = make_tiled_copy_B(Copy_Atom<SM75_U16x8_LDSM_T, half>{}, tiled_mma);

    auto thr_s2r_Q = s2r_copy_Q.get_thread_slice(tid);
    auto thr_s2r_K = s2r_copy_K.get_thread_slice(tid);
    auto thr_s2r_V = s2r_copy_V.get_thread_slice(tid);

    Tensor tSsQ = thr_s2r_Q.partition_S(sQ);
    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrQ_view = thr_s2r_Q.retile_D(tSrQ);

    Tensor tSsK = thr_s2r_K.partition_S(sK);
    Tensor tSrK = thr_mma.partition_fragment_B(sK);
    Tensor tSrK_view = thr_s2r_K.retile_D(tSrK);

    Tensor tOsVt = thr_s2r_V.partition_S(sVt);
    Tensor tOrVt = thr_mma.partition_fragment_B(sVt);
    Tensor tOrVt_view = thr_s2r_V.retile_D(tOrVt);

    Tensor tOrO = partition_fragment_C(tiled_mma, Shape<Int<BR>, Int<D>>{});
    clear(tOrO);

    // Each thread in SM80_16x8x16 owns 2 rows (c0,c1 in row0; c2,c3 in row0+8)
    float m_r[2] = {-INFINITY, -INFINITY};
    float l_r[2] = {0.0f, 0.0f};

    // Wait for Q and copy Q -> registers (stays in registers for the entire loop)
    cp_async_wait<0>();
    __syncthreads();
    copy(s2r_copy_Q, tSsQ, tSrQ_view);

    // Prologue: load tile 0 of K and V
    Tensor gK0 = local_tile(gK_all, Shape<Int<BC>, Int<D>>{}, make_coord(0, _0{}));
    Tensor gV0 = local_tile(gV_all, Shape<Int<BC>, Int<D>>{}, make_coord(0, _0{}));
    copy(g2s_copy, thr_g2s.partition_S(gK0), tKsK);
    copy(g2s_copy, thr_g2s.partition_S(gV0), tVsV);
    cp_async_fence();

    const int num_tiles = N / BC;
    for (int tile = 0; tile < num_tiles; ++tile) {
        cp_async_wait<0>();
        __syncthreads();

        // 1. S = Q * K^T (100% in registers!)
        Tensor tSrS = partition_fragment_C(tiled_mma, Shape<Int<BR>, Int<BC>>{});
        clear(tSrS);
        copy(s2r_copy_K, tSsK, tSrK_view);
        gemm(tiled_mma, tSrQ, tSrK, tSrS);

        // Prefetch next K tile into sK? Wait until P*V finishes with sV, or load K right after Q*K^T!
        // Since Q*K^T is done with sK, we can start loading next K immediately!
        __syncthreads();
        if (tile + 1 < num_tiles) {
            Tensor gK_next = local_tile(gK_all, Shape<Int<BC>, Int<D>>{}, make_coord(tile + 1, _0{}));
            copy(g2s_copy, thr_g2s.partition_S(gK_next), tKsK);
            cp_async_fence();
        }

        // 2. Online softmax in registers (tSrS shape: (4, 1, BC/8) = (4, 1, 8))
        //    In each (4)-element MMA_C: idx 0,1 = row_a, idx 2,3 = row_b.
        constexpr int N_M = size<1>(tSrS); // 1
        constexpr int N_N = size<2>(tSrS); // BC / 8 = 8
        float row_max[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int n = 0; n < N_N; ++n) {
            tSrS(0, 0, n) *= scale;
            tSrS(1, 0, n) *= scale;
            tSrS(2, 0, n) *= scale;
            tSrS(3, 0, n) *= scale;
            row_max[0] = fmaxf(row_max[0], fmaxf(tSrS(0, 0, n), tSrS(1, 0, n)));
            row_max[1] = fmaxf(row_max[1], fmaxf(tSrS(2, 0, n), tSrS(3, 0, n)));
        }
        // Reduce across the 4 threads sharing each row (lanes with same lane/4)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffff, row_max[r], 1));
            row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffff, row_max[r], 2));
        }

        float m_new[2], corr[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_new[r] = fmaxf(m_r[r], row_max[r]);
            corr[r]  = __expf(m_r[r] - m_new[r]);
            m_r[r]   = m_new[r];
        }

        float row_sum[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int n = 0; n < N_N; ++n) {
            tSrS(0, 0, n) = __expf(tSrS(0, 0, n) - m_new[0]);
            tSrS(1, 0, n) = __expf(tSrS(1, 0, n) - m_new[0]);
            tSrS(2, 0, n) = __expf(tSrS(2, 0, n) - m_new[1]);
            tSrS(3, 0, n) = __expf(tSrS(3, 0, n) - m_new[1]);
            row_sum[0] += tSrS(0, 0, n) + tSrS(1, 0, n);
            row_sum[1] += tSrS(2, 0, n) + tSrS(3, 0, n);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            row_sum[r] += __shfl_xor_sync(0xffffffff, row_sum[r], 1);
            row_sum[r] += __shfl_xor_sync(0xffffffff, row_sum[r], 2);
            l_r[r] = l_r[r] * corr[r] + row_sum[r];
        }

        // Rescale O in registers
        constexpr int O_N = size<2>(tOrO); // D / 8 = 8
        #pragma unroll
        for (int n = 0; n < O_N; ++n) {
            tOrO(0, 0, n) *= corr[0];
            tOrO(1, 0, n) *= corr[0];
            tOrO(2, 0, n) *= corr[1];
            tOrO(3, 0, n) *= corr[1];
        }

        // Convert tSrS (FP32 C-frag) -> tOrP (FP16 A-frag) in registers! (Zero smem!)
        Tensor tOrP = thr_mma.partition_fragment_A(sQ); // (MMA_A=8, 1, N_N/2)
        #pragma unroll
        for (int k = 0; k < N_N / 2; ++k) {
            half2 h01 = __floats2half2_rn(tSrS(0, 0, 2 * k),     tSrS(1, 0, 2 * k));
            half2 h23 = __floats2half2_rn(tSrS(2, 0, 2 * k),     tSrS(3, 0, 2 * k));
            half2 h45 = __floats2half2_rn(tSrS(0, 0, 2 * k + 1), tSrS(1, 0, 2 * k + 1));
            half2 h67 = __floats2half2_rn(tSrS(2, 0, 2 * k + 1), tSrS(3, 0, 2 * k + 1));
            half2* dst = reinterpret_cast<half2*>(&tOrP(0, 0, k));
            dst[0] = h01;
            dst[1] = h23;
            dst[2] = h45;
            dst[3] = h67;
        }

        // 3. O += P * V (with ldmatrix.trans on sVt)
        copy(s2r_copy_V, tOsVt, tOrVt_view);
        gemm(tiled_mma, tOrP, tOrVt, tOrO);

        __syncthreads();
        if (tile + 1 < num_tiles) {
            Tensor gV_next = local_tile(gV_all, Shape<Int<BC>, Int<D>>{}, make_coord(tile + 1, _0{}));
            copy(g2s_copy, thr_g2s.partition_S(gV_next), tVsV);
            cp_async_fence();
        }
    }

    // Final normalize & write O through sQ (reused as staging)
    float inv0 = 1.0f / l_r[0], inv1 = 1.0f / l_r[1];
    Tensor tOrO_f16 = make_tensor<half>(shape(tOrO));
    #pragma unroll
    for (int n = 0; n < size<2>(tOrO); ++n) {
        *reinterpret_cast<half2*>(&tOrO_f16(0, 0, n)) = __floats2half2_rn(tOrO(0, 0, n) * inv0, tOrO(1, 0, n) * inv0);
        *reinterpret_cast<half2*>(&tOrO_f16(2, 0, n)) = __floats2half2_rn(tOrO(2, 0, n) * inv1, tOrO(3, 0, n) * inv1);
    }

    auto r2s_copy_O = make_tiled_copy_C(Copy_Atom<UniversalCopy<uint32_t>, half>{}, tiled_mma);
    auto thr_r2s_O  = r2s_copy_O.get_thread_slice(tid);
    Tensor tOrO_f16_view = thr_r2s_O.retile_S(tOrO_f16);
    copy(r2s_copy_O, tOrO_f16_view, thr_r2s_O.partition_D(sQ));
    __syncthreads();
    S2GTiledCopy s2g_copy;
    auto thr_s2g = s2g_copy.get_thread_slice(tid);
    copy(s2g_copy, thr_s2g.partition_S(sQ), thr_s2g.partition_D(gO));
}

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

void cpuRow(const std::vector<half>& Q, const std::vector<half>& K, const std::vector<half>& V,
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

double checkRows(const std::vector<half>& hQ, const std::vector<half>& hK, const std::vector<half>& hV,
                 const std::vector<half>& hO, int N, float scale) {
    int checks[8][2] = {{0, 0}, {0, N / 2}, {0, N - 1}, {3, 7}, {5, N / 3},
                        {H - 1, 0}, {H - 1, N / 2}, {H - 1, N - 1}};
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
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s | sm_%d%d | SharedStorageV5 = %zu bytes\n\n",
           p.name, p.major, p.minor, sizeof(SharedStorageV5));

    const float scale = 1.0f / std::sqrt((float)D);
    int Ns[] = {512, 1024, 2048, 4096, 8192};
    printf("%6s | %10s | %9s | %s\n", "N", "time ms", "TFLOP/s", "max err");
    printf("-----------------------------------------------\n");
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
        CHECK(cudaMalloc(&dQ, elems * 2)); CHECK(cudaMalloc(&dK, elems * 2));
        CHECK(cudaMalloc(&dV, elems * 2)); CHECK(cudaMalloc(&dO, elems * 2));
        CHECK(cudaMemcpy(dQ, hQ.data(), elems * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dK, hK.data(), elems * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dV, hV.data(), elems * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(dO, 0, elems * 2));

        dim3 grid(N / BR, B * H);
        float ms = timeIt([&] {
            flash_v5_cute<<<grid, THREADS, sizeof(SharedStorageV5)>>>(dQ, dK, dV, dO, N, scale);
        });
        CHECK(cudaMemcpy(hO.data(), dO, elems * 2, cudaMemcpyDeviceToHost));
        double err = checkRows(hQ, hK, hV, hO, N, scale);
        double flops = 4.0 * B * H * (double)N * N * D;
        printf("%6d | %10.3f | %9.2f | %.1e\n", N, ms, flops / (ms * 1e-3) / 1e12, err);
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }
    return 0;
}

# T4 GPU Kernels

Hand-written CUDA kernels for AI workloads on the NVIDIA Tesla T4 (Turing, sm_75), a free and widely available GPU (Google Colab, Kaggle) that newer libraries often leave behind. I have benchmarked every kernel against the library it competes with (cuBLAS or PyTorch), checked it for correctness, and explained it step by step.

## Highlights

- **FlashAttention forward for Turing**, written in CUDA because FlashAttention-2 does not support sm_75. Built in three stages, from 2.2 to 15.4 TFLOP/s. In a same-run, alternating benchmark it is 5–12% faster than PyTorch's memory-efficient attention kernel for sequences of 1024 tokens and longer, with errors around 1e-5. - [`flash-attention/`](flash-attention/)
- **Batch-1 decode GEMV**, one warp per row: 265 GB/s (~83% of peak bandwidth), 1.07× faster than cuBLAS at batch 1, because cuBLAS uses split-K plus a separate reduction kernel there. A batch sweep shows where it stops winning. → [`gemv-decode/`](gemv-decode/)
- **GEMM from naive to tensor cores**: 0.44 to 17.9 TFLOP/s (about 40×) through shared-memory tiling, register tiling, WMMA tensor cores, larger warp tiles and double buffering. Output is bit-identical to cuBLAS. → [`gemm/`](gemm/)

## FlashAttention results

Forward pass (`B = 1, H = 8, D = 64, fp16`, non-causal), alternating rounds against PyTorch in the same run, median of 7.

### T4 (`sm_75`, stages 1–3 vs PyTorch memory-efficient SDPA)

| Sequence length | `v3` | PyTorch memory-efficient SDPA | Ratio (PyTorch / ours) | Max error vs fp32 |
|---|---|---|---|---|
| 512 | 0.057 ms (9.5 TFLOP/s) | 0.052 ms (10.3) | 0.92× | 4.2e-05 |
| 1024 | 0.192 ms (11.2) | 0.201 ms (10.7) | 1.05× | 3.4e-05 |
| 2048 | 0.651 ms (13.2) | 0.692 ms (12.4) | 1.06× | 2.2e-05 |
| 4096 | 2.361 ms (14.6) | 2.535 ms (13.6) | 1.07× | 1.4e-05 |
| 8192 | 8.927 ms (15.4) | 9.981 ms (13.8) | 1.12× | 1.5e-05 [^1] |

[^1]: At N = 8192 the error is measured against PyTorch, not against the double-precision CPU reference used for the other rows.

### A100 (`sm_80`) & L4 (`sm_89`): stages 4–5 (`cp.async` → CUTLASS CuTe)

Porting `v3` to A100 and adding 2-stage `cp.async` (`v4`) gave only ~3% speedup at `N = 4096` (`590.8 -> 571.5 us`): `ncu` showed `Long Scoreboard` stalls dropped (`0.88 -> 0.09`), but WMMA's opaque fragments forced an `S`/`P` shared-memory round-trip (`Short Scoreboard = 1.43`, `9.44M` store bank conflicts). Rewriting as **`v5`** in **CUTLASS CuTe C++** (`SM80_16x8x16` MMA, `ldmatrix`, `Swizzle<3,3,3>`, `cp.async`) kept `S` and `P` in registers, cutting store bank conflicts to `13.4K` and reducing A100 `N = 4096` `ncu` duration by **1.75×** (`571.5 -> 326.9 us`).

**A100-SXM4-40GB (`v5_cute` vs PyTorch `2.14.1+cu130` FlashAttention-2):**

| Sequence length | `v5_cute` | PyTorch FA-2 | Ratio (FA-2 / ours) | Max diff vs FA-2 |
|---|---|---|---|---|
| 512 | 0.018 ms (29.9 TFLOP/s) | 0.036 ms (14.9) | 2.01× | 6.1e-05 |
| 1024 | 0.041 ms (52.4) | 0.050 ms (42.5) | 1.23× | 6.1e-05 |
| 2048 | 0.101 ms (84.8) | 0.111 ms (77.4) | 1.10× | 3.1e-05 |
| 4096 | 0.316 ms (108.7) | 0.315 ms (108.9) | 1.00× | 1.5e-05 |
| 8192 | 0.916 ms (150.0) | 0.800 ms (171.7) | 0.87× | 1.5e-05 |

On **NVIDIA L4 (`sm_89`)**, `v5_cute` reaches **1.07–1.68×** vs PyTorch FA-2 across `N = 512..4096` (`0.98×` / `54.5 TFLOP/s` at `N = 8192`). Full stage breakdown and `ncu` metrics are in [`flash-attention/README.md`](flash-attention/README.md).

## Memory

Like all FlashAttention variants, it never builds the N×N score matrix. At N = 8192 (8 heads) naive PyTorch attention peaked at 5.4 GB, while the fused kernels need only Q, K, V and O (8.4 MB).

## All projects

| Folder | What it is | Key result |
|---|---|---|
| [`flash-attention/`](flash-attention/) | FlashAttention forward from scratch (stages 1–5: CUDA cores → WMMA → `cp.async` → CUTLASS CuTe) across T4, L4, and A100 | 1.05–1.12× vs PyTorch on T4; 150 TFLOP/s on A100 (1.00–2.01× vs FA-2 through N = 4096) |
| [`gemv-decode/`](gemv-decode/) | Batch-1 decode GEMV plus a batch-size sweep (M = 1–512) | 1.07× vs cuBLAS at batch 1 |
| [`gemm/`](gemm/) | GEMM optimization ladder, fp32 CUDA cores → fp16 tensor cores | 17.9 TFLOP/s, ~60% of cuBLAS |
| [`cublas-studies/`](cublas-studies/) | Profiling cuBLAS FFN GEMMs: decode vs prefill, fp16 vs int8 | memory- vs compute-bound with Nsight Compute |
| [`experiments/`](experiments/) | Softmax and fusion kernels | not yet benchmarked |

## Methodology

- **Timing:** CUDA events, after warm-up, averaged/median over many iterations.
- **Fair baselines:** the library is timed in the same run, before and after (or alternating with) the custom kernel. Early runs showed GPU clock ramp-up from idle skewing results, so the GPU is warmed up first.
- **Replication:** results are only reported if they repeat. One early result, a register-tiled SGEMM appearing faster than cuBLAS, was a clock-ramp artifact and was discarded.
- **Correctness:** every kernel is checked against cuBLAS, PyTorch or an exact double-precision CPU calculation. Output buffers are cleared before each run, so a kernel that writes nothing cannot pass.
- **Profiling:** Nsight Compute (DRAM throughput, tensor-pipe utilization, warp stalls, bank conflicts) to explain why a kernel is fast or slow.

## Hardware and software

- **NVIDIA Tesla T4** (`sm_75`, 40 SMs, 320 GB/s, 16 GB) — stages 1–3, GEMV, GEMM, cuBLAS studies
- **NVIDIA L4** (`sm_89`, 58 SMs, 300 GB/s, 24 GB) & **NVIDIA A100-SXM4-40GB** (`sm_80`, 108 SMs, 1555 GB/s, 40 GB) — FlashAttention stages 4–5
- CUDA (`nvcc -O3`), CUTLASS / CuTe, PyTorch `2.11.0+cu130` (T4) / `2.14.1+cu130` (L4 & A100), Triton 3.6.0

## How to run

Each CUDA file is a standalone benchmark:

```bash
# T4 (sm_75)
nvcc -O3 -arch=sm_75 flash-attention/flash_v3.cu -o flash3 && ./flash3
nvcc -O3 -arch=sm_75 gemv-decode/gemv_kernel1.cu -o gemv1 -lcublas && ./gemv1

# L4 / A100 (stages 4-5)
nvcc -O3 -arch=sm_89 -lineinfo flash-attention/flash_v4.cu -o flash4 && ./flash4
nvcc -O3 -arch=sm_80 -I/path/to/cutlass/include -lineinfo flash-attention/flash_v5_cute.cu -o flash5 && ./flash5
```

Python comparisons (compile the CUDA kernel inside PyTorch on first run):

```bash
python flash-attention/flash_compare.py            # T4 (v3 vs memory-efficient SDPA)
python flash-attention/flash_compare_multi_gpu.py  # L4 / A100 (v5_cute vs FlashAttention-2)
```

In Colab, save each file with `%%writefile` and prefix commands with `!`.

## Limitations

- FlashAttention: forward pass only, non-causal, head dimension 64, sequence length a multiple of 64. At `N = 8192` on A100, `v5_cute` (`BR = 64`) trails PyTorch FA-2 (`BR = 128`) by ~13%.
- GEMV, GEMM, and cuBLAS studies were benchmarked on the T4; the GEMV kernel only wins at batch 1.
- The standalone GEMM kernels reach about 60% of cuBLAS; the remaining gap (`ldmatrix`, swizzled shared memory, per-shape tuning) is closed in `flash_v5_cute.cu` rather than backported into `gemm/`.

## About

Built by Abhishek Kumar, working on CUDA kernel and GPU performance Developer.

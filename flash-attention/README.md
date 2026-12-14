# FlashAttention Forward for T4, L4 & A100 (`sm_75` / `sm_89` / `sm_80`)

FlashAttention-2 does not support Turing (`sm_75`). This folder starts with a 3-stage FlashAttention forward kernel built from scratch for the **Tesla T4** (`v1` → `v3`), then ports and profiles it on **Ada (L4, `sm_89`)** and **Ampere (A100, `sm_80`)** through `cp.async` (`v4`) and a **CuTe** rewrite (`v5`) compared head-to-head against PyTorch FlashAttention-2.

`O = softmax(Q·Kᵀ / √d) · V`, with tiles of Q, K and V in on-chip memory and **online softmax**, so the N×N score matrix is never written to HBM.

## Files

| File | What it does |
|---|---|
| `attention_starter.py` | Baseline: naive attention vs PyTorch's memory-efficient SDPA (time and memory), plus a Triton `tl.dot` test on the T4 |
| `flash_v1.cu` | Stage 1: one thread per query row, online softmax, CUDA cores (correctness baseline) |
| `flash_v2.cu` | Stage 2: WMMA tensor cores for `Q·Kᵀ` and `P·V`, rescaling once per 64-key tile |
| `flash_v3.cu` | Stage 3: 3× occupancy, output kept in registers, register-staged K/V prefetch |
| `flash_v4.cu` | Stage 4: Ampere/Ada hardware `cp.async` + double-buffered K/V shared memory (`sm_80` / `sm_89`) |
| `flash_v5_cute.cu` | Stage 5: CuTe (`SM80_16x8x16` MMA + `ldmatrix` + `Swizzle<3,3,3>` + `cp.async`), keeping `S` and `P` 100% in registers |
| `flash_compare.py` | Fair T4 benchmark: `v3` compiled inside PyTorch, timed in alternating rounds vs PyTorch memory-efficient SDPA |
| `flash_compare_multi_gpu.py` | Fair L4 / A100 benchmark: `v5_cute` timed in alternating rounds vs PyTorch FlashAttention-2 |

---

## T4 (`sm_75`) — Stage by Stage (`N = 8192, B = 1, H = 8, D = 64, fp16`)

| Stage | Key idea | Time | TFLOP/s |
|---|---|---|---|
| 1 | Online softmax on CUDA cores, one thread per query row | 61.6 ms | 2.2 |
| 2 | WMMA tensor cores, rescale once per tile instead of per key | ~15 ms | 9.1 |
| 3 | 3 blocks per SM (was 1), O in registers, K/V prefetch | 8.8 ms | 15.7 |

All stages: max error ~`1e-5` against an exact CPU calculation.

### What changed in Stage 3
- **Occupancy:** 32-key tiles and output accumulators in registers cut shared memory from ~52 KB to ~18.7 KB per block, so 3 blocks (12 warps) fit per SM instead of 1 block (4 warps).
- **Output in registers:** WMMA does not publish which row each accumulator element belongs to, and per-row rescaling needs that. The kernel discovers it once at start-up by loading a 16×16 matrix whose value at `(r, c)` is `r` into an accumulator fragment and reading it back (a "row map").
- **Prefetch:** the next K/V tile is loaded from global memory into registers while the current tile is computed, then stored to shared memory (register-staged, since the T4 has no `cp.async`).

### T4 Fair Comparison vs PyTorch (`flash_compare.py`)
Same GPU, same script, warmed-up clocks, alternating rounds, median of 7.

| N | `v3` (this kernel) | PyTorch memory-efficient | Ratio |
|---|---|---|---|
| 512  | 0.057 ms | 0.052 ms | 0.92× |
| 1024 | 0.192 ms | 0.201 ms | **1.05×** |
| 2048 | 0.651 ms | 0.692 ms | **1.06×** |
| 4096 | 2.361 ms | 2.535 ms | **1.07×** |
| 8192 | 8.927 ms | 9.981 ms | **1.12×** |

---

## L4 (`sm_89`) & A100 (`sm_80`) — Stages 4 & 5 (`cp.async` → CuTe)

### Why `v4` (`cp.async`) stalled, and how `v5` (CuTe) broke the wall (`ncu` on A100, `N = 4096`)

| Stage | Key change | `ncu` Duration | Long Scoreboard | Short Scoreboard | SMEM Store Conflicts | SMEM Load Conflicts | SM Throughput |
|---|---|---|---|---|---|---|---|
| `v3` | WMMA + reg prefetch | 590.8 µs | 0.88 | 1.34 | 6.50M | — | 34% |
| `v4` | WMMA + 2-stage `cp.async` | 571.5 µs *(1.03×)* | **0.09** | 1.43 | 9.44M | 479K | 39% |
| **`v5`** | **CuTe `m16n8k16` + `ldmatrix` + `Swizzle<3,3,3>`** | **326.9 µs *(1.75×)*** | — | — | **13.4K** *(−99.86%)* | **2.4K** *(−99.5%)* | **43.5%** |

- **`v3 → v4` (`cp.async`):** Hiding global latency collapsed `Long Scoreboard` (`0.88 → 0.09`), yet kernel time only dropped ~3%. `ncu` revealed the real bottleneck: WMMA's opaque fragments force writing `S` to shared memory for softmax and reloading `P` back (`Short Scoreboard = 1.43`, `9.44M` store bank conflicts).
- **`v4 → v5` (`flash_v5_cute.cu`):** Switching to CuTe (`SM80_16x8x16_F32F16F16F32_TN` + `ldmatrix` + `Swizzle<3,3,3>`) keeps `S` and `P` **100% in registers** and swizzles `Q/K/V` in SMEM — eliminating 99.86% of store bank conflicts and cutting A100 `N=4096` duration by **1.75×** (`571.5 → 326.9 µs`).

### Fair Comparison vs PyTorch FlashAttention-2 (`flash_compare_multi_gpu.py`)
Setup: `B = 1, H = 8, D = 64, fp16`, non-causal, PyTorch `2.14.1+cu130` (FlashAttention-2 backend forced), alternating rounds, median of 7, `max abs diff ≤ 6.1e-5`.

#### NVIDIA A100-SXM4-40GB (`sm_80`)

| N | `v5_cute` ms (TFLOP/s) | PyTorch FA-2 ms (TFLOP/s) | `v5` vs FA-2 | Max Diff |
|---|---|---|---|---|
| 512  | 0.018 ms (29.9 TF)  | 0.036 ms (14.9 TF)  | **2.01×** | `6.1e-5` |
| 1024 | 0.041 ms (52.4 TF)  | 0.050 ms (42.5 TF)  | **1.23×** | `6.1e-5` |
| 2048 | 0.101 ms (84.8 TF)  | 0.111 ms (77.4 TF)  | **1.10×** | `3.1e-5` |
| 4096 | 0.316 ms (108.7 TF) | 0.315 ms (108.9 TF) | **1.00×** | `1.5e-5` |
| 8192 | 0.916 ms (**150.0 TF**) | 0.800 ms (171.7 TF) | 0.87× | `1.5e-5` |

#### NVIDIA L4 (`sm_89`)

| N | `v5_cute` (TFLOP/s) | `v5` vs PyTorch FA-2 |
|---|---|---|
| 512  | 32.1 TF | **1.68×** |
| 1024 | 50.7 TF | **1.22×** |
| 2048 | **60.3 TF** | **1.14×** |
| 4096 | 55.7 TF | **1.07×** |
| 8192 | 54.5 TF | 0.98× |

**Why `v5_cute` wins for `N ≤ 4096` and trails FA-2 by 13% at `N = 8192` on A100:**
- At shorter `N`, `BR = 64` launches 2× more threadblocks than FA-2's `BR = 128`, saturating more SMs when `B * H = 8`.
- At `N = 8192` on A100, `BR = 128` doubles `K/V` register fragment reuse per warp (at 4 warps) and FA-2 folds `scale * log2(e)` directly into `FMA` before `exp2f`.

---

## Memory (from `attention_starter.py`)

| N | Naive attention (peak) | Memory-efficient attention |
|---|---|---|
| 512  | 21 MB   | 0.5 MB |
| 2048 | 336 MB  | 2.1 MB |
| 8192 | 5369 MB | 8.4 MB |

Naive memory grows as `N²` (4× per doubling); the fused kernel grows as `N`.

## Known Limits & Next Steps
- Causal masking, head dimensions other than `D = 64`, and backward pass are not yet implemented.
- Next optimization targets for `N = 8192` on A100: `BR = 128` tiling for 2× K/V fragment reuse and `ncu` pipe-split tuning (`XU` / `FMA` vs `Tensor` / `LSU`).

## Run

```bash
# Stage 3 (T4, sm_75)
nvcc -O3 -arch=sm_75 flash_v3.cu -o flash_v3 && ./flash_v3
python flash_compare.py

# Stage 4 (L4 sm_89 or A100 sm_80)
nvcc -O3 -arch=sm_89 -lineinfo flash_v4.cu -o flash_v4 && ./flash_v4

# Stage 5 CuTe (requires CUTLASS include path)
nvcc -O3 -arch=sm_80 -I/path/to/cutlass/include -lineinfo flash_v5_cute.cu -o flash_v5_cute && ./flash_v5_cute
python flash_compare_multi_gpu.py
```

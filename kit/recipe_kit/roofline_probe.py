"""Microbenchmarks and hardware TOML updater for `recipe roofline-probe`."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import hardware
from .manifest import ManifestError

MOCK_CEILINGS = {
    "bf16_tflops": 500.0,
    "fp8_tflops": 1000.0,
    "fp4_tflops": 2000.0,
    "dram_gbps": 1800.0,
    "l2_gbps": 6000.0,
}

CUDA_PROBE_SRC = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cublasLt.h>

#define CK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { fprintf(stderr, "cuda err %d\n", (int)e); exit(1); } \
} while (0)

__global__ void stream_read(const float4* __restrict__ src, float* __restrict__ sink, size_t n, int reps) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int r = 0; r < reps; ++r) {
        for (size_t i = idx; i < n; i += stride) {
            float4 v = src[i];
            acc += v.x + v.y + v.z + v.w;
        }
    }
    if (acc == 1.234567e30f) sink[idx] = acc;
}

static double median(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return (double)v[v.size() / 2];
}

static double bench_bw(size_t bytes, int reps, int runs) {
    size_t n = bytes / sizeof(float4);
    float4* buf = nullptr;
    float* sink = nullptr;
    CK(cudaMalloc(&buf, n * sizeof(float4)));
    CK(cudaMemset(buf, 1, n * sizeof(float4)));
    CK(cudaMalloc(&sink, 1024 * sizeof(float)));
    int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
    for (int i = 0; i < 3; ++i) stream_read<<<blocks, 256>>>(buf, sink, n, reps);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> ms;
    ms.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        CK(cudaEventRecord(a));
        stream_read<<<blocks, 256>>>(buf, sink, n, reps);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float dt = 0.0f;
        CK(cudaEventElapsedTime(&dt, a, b));
        ms.push_back(dt);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaFree(buf));
    CK(cudaFree(sink));
    double sec = median(ms) * 1e-3;
    return sec > 0.0 ? ((double)n * sizeof(float4) * reps) / (sec * 1e9) : 0.0;
}

static double bench_gemm(cublasLtHandle_t lt, cudaDataType_t dtype, cudaDataType_t out_type,
                         cublasComputeType_t compute, int m, int n, int k, int runs) {
    size_t elem_b = (dtype == CUDA_R_16BF) ? 2 : 1;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *ws = nullptr;
    size_t ws_bytes = 32 * 1024 * 1024;
    if (cudaMalloc(&dA, (size_t)m * k * elem_b) != cudaSuccess) return -1.0;
    if (cudaMalloc(&dB, (size_t)k * n * elem_b) != cudaSuccess) { cudaFree(dA); return -1.0; }
    if (cudaMalloc(&dC, (size_t)m * n * 2) != cudaSuccess) { cudaFree(dA); cudaFree(dB); return -1.0; }
    CK(cudaMemset(dA, 0, (size_t)m * k * elem_b));
    CK(cudaMemset(dB, 0, (size_t)k * n * elem_b));
    CK(cudaMemset(dC, 0, (size_t)m * n * 2));
    CK(cudaMalloc(&ws, ws_bytes));
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t aL = nullptr, bL = nullptr, cL = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op, compute, CUDA_R_32F);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&aL, dtype, k, m, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&bL, dtype, k, n, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&cL, out_type, m, n, m);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    }
    cublasLtMatmulHeuristicResult_t heur;
    int found = 0;
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulAlgoGetHeuristic(lt, op, aL, bL, cL, cL, pref, 1, &heur, &found);
    double tflops = -1.0;
    if (st == CUBLAS_STATUS_SUCCESS && found > 0) {
        float alpha = 1.0f, beta = 0.0f;
        for (int i = 0; i < 3; ++i) {
            st = cublasLtMatmul(
                lt, op, &alpha, dA, aL, dB, bL, &beta, dC, cL, dC, cL, &heur.algo, ws, ws_bytes, 0);
        }
        CK(cudaDeviceSynchronize());
        if (st == CUBLAS_STATUS_SUCCESS) {
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            std::vector<float> ms;
            for (int i = 0; i < runs; ++i) {
                CK(cudaEventRecord(a));
                st = cublasLtMatmul(
                    lt, op, &alpha, dA, aL, dB, bL, &beta, dC, cL, dC, cL, &heur.algo, ws, ws_bytes, 0);
                CK(cudaEventRecord(b));
                CK(cudaEventSynchronize(b));
                float dt = 0.0f; CK(cudaEventElapsedTime(&dt, a, b));
                ms.push_back(dt);
            }
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
            double sec = median(ms) * 1e-3;
            if (st == CUBLAS_STATUS_SUCCESS && sec > 0.0) tflops = (2.0 * m * n * k) / (sec * 1e12);
        }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (aL) cublasLtMatrixLayoutDestroy(aL);
    if (bL) cublasLtMatrixLayoutDestroy(bL);
    if (cL) cublasLtMatrixLayoutDestroy(cL);
    if (op) cublasLtMatmulDescDestroy(op);
    cudaFree(ws); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return tflops;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
static double bench_fp4_gemm(cublasLtHandle_t lt, int m, int n, int k, int runs) {
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *sA = nullptr, *sB = nullptr, *ws = nullptr;
    size_t ws_bytes = 32 * 1024 * 1024;
    if (cudaMalloc(&dA, (size_t)m * k / 2) != cudaSuccess) return -1.0;
    if (cudaMalloc(&dB, (size_t)k * n / 2) != cudaSuccess) { cudaFree(dA); return -1.0; }
    if (cudaMalloc(&dC, (size_t)m * n * 2) != cudaSuccess) { cudaFree(dA); cudaFree(dB); return -1.0; }
    CK(cudaMalloc(&sA, (size_t)m * (k / 16))); CK(cudaMalloc(&sB, (size_t)n * (k / 16)));
    CK(cudaMalloc(&ws, ws_bytes));
    CK(cudaMemset(dA, 0, (size_t)m * k / 2)); CK(cudaMemset(dB, 0, (size_t)k * n / 2));
    CK(cudaMemset(dC, 0, (size_t)m * n * 2)); CK(cudaMemset(sA, 0x38, (size_t)m * (k / 16)));
    CK(cudaMemset(sB, 0x38, (size_t)n * (k / 16)));
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t aL = nullptr, bL = nullptr, cL = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&aL, CUDA_R_4F_E2M1, k, m, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&bL, CUDA_R_4F_E2M1, k, n, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&cL, CUDA_R_16BF, m, n, m);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    }
    cublasLtMatmulHeuristicResult_t heur; int found = 0;
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulAlgoGetHeuristic(lt, op, aL, bL, cL, cL, pref, 1, &heur, &found);
    double tflops = -1.0;
    if (st == CUBLAS_STATUS_SUCCESS && found > 0) {
        float alpha = 1.0f, beta = 0.0f;
        for (int i = 0; i < 3; ++i) {
            st = cublasLtMatmul(
                lt, op, &alpha, dA, aL, dB, bL, &beta, dC, cL, dC, cL, &heur.algo, ws, ws_bytes, 0);
        }
        CK(cudaDeviceSynchronize());
        if (st == CUBLAS_STATUS_SUCCESS) {
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            std::vector<float> ms;
            for (int i = 0; i < runs; ++i) {
                CK(cudaEventRecord(a));
                st = cublasLtMatmul(
                    lt, op, &alpha, dA, aL, dB, bL, &beta, dC, cL, dC, cL, &heur.algo, ws, ws_bytes, 0);
                CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
                float dt = 0.0f; CK(cudaEventElapsedTime(&dt, a, b)); ms.push_back(dt);
            }
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
            double sec = median(ms) * 1e-3;
            if (st == CUBLAS_STATUS_SUCCESS && sec > 0.0) tflops = (2.0 * m * n * k) / (sec * 1e12);
        }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (aL) cublasLtMatrixLayoutDestroy(aL);
    if (bL) cublasLtMatrixLayoutDestroy(bL);
    if (cL) cublasLtMatrixLayoutDestroy(cL);
    if (op) cublasLtMatmulDescDestroy(op);
    cudaFree(ws); cudaFree(sA); cudaFree(sB); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return tflops;
}
#endif

int main(int argc, char** argv) {
    int dev = (argc > 1) ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    size_t half_l2 = (size_t)prop.l2CacheSize / 2;
    size_t l2_bytes = std::max<size_t>(2 * 1024 * 1024, std::min<size_t>(half_l2, 64 * 1024 * 1024));
    double dram = bench_bw(512ULL * 1024 * 1024, 1, 15);
    double l2 = bench_bw(l2_bytes, 64, 15);
    cublasLtHandle_t lt = nullptr;
    cublasLtCreate(&lt);
    double bf16 = bench_gemm(lt, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, 4096, 4096, 4096, 15);
    double fp8 = -1.0, fp4 = -1.0;
#ifdef CUDA_R_8F_E4M3
    if (prop.major * 10 + prop.minor >= 89)
        fp8 = bench_gemm(lt, CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F, 4096, 4096, 4096, 15);
#endif
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
    if (prop.major * 10 + prop.minor >= 100)
        fp4 = bench_fp4_gemm(lt, 4096, 4096, 4096, 15);
#endif
    cublasLtDestroy(lt);
    printf("{\"backend\":\"cuda\",\"device\":%d,\"gpu_sku\":\"%s\",\"sm\":%d,\"l2_mib\":%.1f,"
           "\"dram_gbps\":%.1f,\"l2_gbps\":%.1f,\"bf16_tflops\":%.1f",
           dev, prop.name, prop.major * 10 + prop.minor, prop.l2CacheSize / (1024.0 * 1024.0), dram, l2, bf16);
    if (fp8 > 0.0) printf(",\"fp8_tflops\":%.1f", fp8);
    if (fp4 > 0.0) printf(",\"fp4_tflops\":%.1f", fp4);
    printf("}\n");
    return 0;
}
"""

HIP_PROBE_SRC = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#define CK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { fprintf(stderr, "hip err %d\n", (int)e); exit(1); } \
} while (0)

__global__ void stream_read(const float4* __restrict__ src, float* __restrict__ sink, size_t n, int reps) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int r = 0; r < reps; ++r)
        for (size_t i = idx; i < n; i += stride) { float4 v = src[i]; acc += v.x + v.y + v.z + v.w; }
    if (acc == 1.234567e30f) sink[idx] = acc;
}

static double median(std::vector<float>& v) { std::sort(v.begin(), v.end()); return (double)v[v.size() / 2]; }

static double bench_bw(size_t bytes, int reps, int runs) {
    size_t n = bytes / sizeof(float4);
    float4* buf = nullptr; float* sink = nullptr;
    CK(hipMalloc(&buf, n * sizeof(float4))); CK(hipMemset(buf, 1, n * sizeof(float4)));
    CK(hipMalloc(&sink, 1024 * sizeof(float)));
    int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
    for (int i = 0; i < 3; ++i)
        hipLaunchKernelGGL(stream_read, dim3(blocks), dim3(256), 0, 0, buf, sink, n, reps);
    CK(hipDeviceSynchronize());
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<float> ms;
    for (int i = 0; i < runs; ++i) {
        CK(hipEventRecord(a));
        hipLaunchKernelGGL(stream_read, dim3(blocks), dim3(256), 0, 0, buf, sink, n, reps);
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float dt = 0.0f; CK(hipEventElapsedTime(&dt, a, b));
        ms.push_back(dt);
    }
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b)); hipFree(buf); hipFree(sink);
    double sec = median(ms) * 1e-3;
    return sec > 0.0 ? ((double)n * sizeof(float4) * reps) / (sec * 1e9) : 0.0;
}

int main(int argc, char** argv) {
    int dev = (argc > 1) ? atoi(argv[1]) : 0;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    size_t half_l2 = (size_t)prop.l2CacheSize / 2;
    size_t l2_bytes = std::max<size_t>(2 * 1024 * 1024, std::min<size_t>(half_l2, 64 * 1024 * 1024));
    double dram = bench_bw(512ULL * 1024 * 1024, 1, 15);
    double l2 = bench_bw(l2_bytes, 64, 15);
    rocblas_handle h = nullptr; rocblas_create_handle(&h);
    const int m = 4096, n = 4096, k = 4096;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CK(hipMalloc(&dA, (size_t)m * k * 2));
    CK(hipMalloc(&dB, (size_t)k * n * 2));
    CK(hipMalloc(&dC, (size_t)m * n * 2));
    CK(hipMemset(dA, 0, (size_t)m * k * 2));
    CK(hipMemset(dB, 0, (size_t)k * n * 2));
    CK(hipMemset(dC, 0, (size_t)m * n * 2));
    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < 3; ++i)
        rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &alpha,
                        dA, rocblas_datatype_bf16_r, k, dB, rocblas_datatype_bf16_r, k, &beta,
                        dC, rocblas_datatype_bf16_r, m, dC, rocblas_datatype_bf16_r, m,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    CK(hipDeviceSynchronize());
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<float> ms;
    for (int i = 0; i < 15; ++i) {
        CK(hipEventRecord(a));
        rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &alpha,
                        dA, rocblas_datatype_bf16_r, k, dB, rocblas_datatype_bf16_r, k, &beta,
                        dC, rocblas_datatype_bf16_r, m, dC, rocblas_datatype_bf16_r, m,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float dt = 0.0f; CK(hipEventElapsedTime(&dt, a, b));
        ms.push_back(dt);
    }
    double bf16 = (2.0 * m * n * k) / (median(ms) * 1e-3 * 1e12);
    hipEventDestroy(a); hipEventDestroy(b); hipFree(dA); hipFree(dB); hipFree(dC); rocblas_destroy_handle(h);
    printf("{\"backend\":\"hip\",\"device\":%d,\"gpu_sku\":\"%s\","
           "\"dram_gbps\":%.1f,\"l2_gbps\":%.1f,\"bf16_tflops\":%.1f}\n",
           dev, prop.name, dram, l2, bf16);
    return 0;
}
"""


def probe_mock(device: int = 0) -> tuple[dict[str, float], dict]:
    """Deterministic synthetic ceilings for CI and non-GPU verification."""
    return dict(MOCK_CEILINGS), {"backend": "mock", "device": device, "method": "synthetic-stand-in"}


def probe_gpu(backend: str = "auto", device: int = 0) -> tuple[dict[str, float], dict]:
    """Compile and run the CUDA or HIP roofline microbenchmark, returning (ceilings, probe_meta)."""
    chosen = _pick_backend(backend)
    with tempfile.TemporaryDirectory(prefix="roofline-probe-") as tmpdir:
        tmp = Path(tmpdir)
        if chosen == "cuda":
            src, exe = tmp / "probe.cu", tmp / "probe"
            src.write_text(CUDA_PROBE_SRC)
            cmd = ["nvcc", "-O3", str(src), "-o", str(exe), "-lcublasLt", "-lcublas"]
        else:
            src, exe = tmp / "probe.cpp", tmp / "probe"
            src.write_text(HIP_PROBE_SRC)
            cmd = ["hipcc", "-O3", str(src), "-o", str(exe), "-lrocblas"]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            raise ManifestError(f"roofline-probe {chosen} build failed: {(comp.stderr or comp.stdout).strip()[:400]}")
        run = subprocess.run([str(exe), str(device)], capture_output=True, text=True)
        if run.returncode != 0:
            raise ManifestError(f"roofline-probe {chosen} run failed: {(run.stderr or run.stdout).strip()[:400]}")
        raw = json.loads(run.stdout.strip().splitlines()[-1])
    ceilings = {
        k: round(float(raw[k]), 1)
        for k in hardware.ROOFLINE_METRICS
        if isinstance(raw.get(k), (int, float)) and raw[k] > 0
    }
    if not ceilings:
        raise ManifestError(f"roofline-probe {chosen} produced no positive ceilings")
    meta = {k: v for k, v in raw.items() if k not in hardware.ROOFLINE_METRICS}
    return ceilings, meta


def _pick_backend(backend: str) -> str:
    if backend in ("cuda", "hip"):
        tool = "nvcc" if backend == "cuda" else "hipcc"
        if not shutil.which(tool):
            raise ManifestError(f"roofline-probe --backend {backend} requires {tool} in PATH")
        return backend
    if shutil.which("nvcc"):
        return "cuda"
    if shutil.which("hipcc"):
        return "hip"
    raise ManifestError("roofline-probe found neither nvcc nor hipcc in PATH (use --mock for non-GPU testing)")


def write_hardware_roofline(hw_path: Path, ceilings: dict[str, float], receipt_ref: str) -> None:
    """Write or replace the [roofline] table in a hardware/*.toml file and re-validate via hardware.load()."""
    if not hw_path.is_file():
        raise ManifestError(f"no hardware profile {hw_path}")
    block_lines = [
        "[roofline]",
        'source = "measured"',
        f'receipt = "{receipt_ref}"',
        *[f"{k} = {ceilings[k]:.1f}" for k in hardware.ROOFLINE_METRICS if k in ceilings],
    ]
    block = "\n".join(block_lines) + "\n"
    text = hw_path.read_text()
    pattern = re.compile(r"(?ms)^\[roofline\]\n.*?(?=^\[|\Z)")
    if pattern.search(text):
        updated = pattern.sub(block + "\n", text, count=1).rstrip() + "\n"
    else:
        updated = text.rstrip() + "\n\n" + block
    hw_path.write_text(updated)
    hardware.load(hw_path.stem, hw_path.parent)

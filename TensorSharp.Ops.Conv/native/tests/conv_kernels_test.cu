// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
//
// Standalone self-test and micro-benchmark of the TensorSharp.Ops.Conv CUDA
// kernels, outside .NET: every algorithm against a double-precision CPU
// reference over a sweep of shapes, then CUDA-event timings of the benchmark
// shapes. It repeats the dispatch rules of the managed side
// (TensorSharp.Ops.Conv/Cuda/ConvAlgorithms.cs); keep the two in step when a
// rule changes.
//
// Build (CUDA 12.4 nvcc, from this directory):
//   nvcc -O3 -arch=sm_75 -o conv_kernels_test.exe conv_kernels_test.cu -lcublas
// Run:
//   conv_kernels_test.exe [test|bench|all]
//   CONV_TEST_ONLY=3,7      test only these shapes (0-based, in the order printed by `test`)
//   CONV_TEST_ALGOS=2,5     test only these algorithms (1 auto, 2 igemm, 3 igemm split3, 4 direct, 5 gemm)
//   CONV_TEST_DEBUG=1       print the first mismatch, and a trace of what ran
#include "tensorsharp_conv_kernel_decls.h"

#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace
{

bool g_debug = false;

void trace(const char* fmt, ...)
{
    if (!g_debug)
        return;
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    putchar('\n');
}

// ---------------------------------------------------------------- shapes

struct Shape
{
    int n = 1, c = 1, k = 1;
    int in[3] = {1, 1, 1}; // spatial dims, slowest-varying first
    int ker[3] = {1, 1, 1};
    int pad[3] = {0, 0, 0};
    int str[3] = {1, 1, 1};
    int dil[3] = {1, 1, 1};
    int spatial = 2;
    int groups = 1;
    int flip = 0;
    int bias = 0;
};

// A 2-D convolution: H, W (and the kernel's KH, KW) slowest-varying first.
Shape make2(int n, int c, int k, int h, int w, int kh, int kw, int ph = 0, int pw = 0, int sh = 1, int sw = 1, int dh = 1,
            int dw = 1, int groups = 1, int flip = 0, int bias = 0)
{
    Shape s;
    s.n = n;
    s.c = c;
    s.k = k;
    s.in[0] = h;
    s.in[1] = w;
    s.ker[0] = kh;
    s.ker[1] = kw;
    s.pad[0] = ph;
    s.pad[1] = pw;
    s.str[0] = sh;
    s.str[1] = sw;
    s.dil[0] = dh;
    s.dil[1] = dw;
    s.spatial = 2;
    s.groups = groups;
    s.flip = flip;
    s.bias = bias;
    return s;
}

// A 3-D convolution: D, H, W (and KT, KH, KW) slowest-varying first.
Shape make3(int n, int c, int k, int d, int h, int w, int kt, int kh, int kw, int pt = 0, int ph = 0, int pw = 0,
            int st = 1, int sh = 1, int sw = 1, int dt = 1, int dh = 1, int dw = 1, int groups = 1, int flip = 0,
            int bias = 0)
{
    Shape s;
    s.n = n;
    s.c = c;
    s.k = k;
    s.in[0] = d;
    s.in[1] = h;
    s.in[2] = w;
    s.ker[0] = kt;
    s.ker[1] = kh;
    s.ker[2] = kw;
    s.pad[0] = pt;
    s.pad[1] = ph;
    s.pad[2] = pw;
    s.str[0] = st;
    s.str[1] = sh;
    s.str[2] = sw;
    s.dil[0] = dt;
    s.dil[1] = dh;
    s.dil[2] = dw;
    s.spatial = 3;
    s.groups = groups;
    s.flip = flip;
    s.bias = bias;
    return s;
}

int taps_of(const Shape& s)
{
    int t = 1;
    for (int i = 0; i < s.spatial; ++i)
        t *= s.ker[i];
    return t;
}

void out_dims(const Shape& s, int* out)
{
    for (int i = 0; i < s.spatial; ++i)
        out[i] = (s.in[i] + 2 * s.pad[i] - s.dil[i] * (s.ker[i] - 1) - 1) / s.str[i] + 1;
}

long long plane_of(const int* d, int spatial)
{
    long long p = 1;
    for (int i = 0; i < spatial; ++i)
        p *= d[i];
    return p;
}

std::string describe(const Shape& s)
{
    char buf[256];
    if (s.spatial == 2)
        snprintf(buf, sizeof buf, "N%d C%d %dx%d K%d %dx%d s%d p%d d%d g%s%d%s%s", s.n, s.c, s.in[0], s.in[1], s.k,
                 s.ker[0], s.ker[1], s.str[0], s.pad[0], s.dil[0], s.groups == s.c ? "dw" : "", s.groups,
                 s.flip ? " flip" : "", s.bias ? " bias" : "");
    else
        snprintf(buf, sizeof buf, "N%d C%d %dx%dx%d K%d %dx%dx%d s%d p%d d%d g%d%s%s", s.n, s.c, s.in[0], s.in[1],
                 s.in[2], s.k, s.ker[0], s.ker[1], s.ker[2], s.str[0], s.pad[0], s.dil[0], s.groups,
                 s.flip ? " flip" : "", s.bias ? " bias" : "");
    return buf;
}

ts_conv_params fill_params(const Shape& s, const float* x, const float* w, const float* b, float* y)
{
    ts_conv_params p;
    memset(&p, 0, sizeof(p));
    p.x = x;
    p.w = w;
    p.b = b;
    p.y = y;
    p.n = s.n;
    p.g = s.groups;
    p.c_in = s.c;
    p.c_out = s.k;
    out_dims(s, p.out_d);
    for (int i = 0; i < 3; ++i)
    {
        p.in_d[i] = 1;
        p.k_d[i] = 1;
        if (i < s.spatial)
        {
            p.in_d[i] = s.in[i];
            p.k_d[i] = s.ker[i];
            p.pad[i] = s.pad[i];
            p.str[i] = s.str[i];
            p.dil[i] = s.dil[i];
        }
    }
    p.spatial = s.spatial;
    p.flip = s.flip;
    p.split_k = 1;
    return p;
}

// Double-precision reference:
//   y[n][k][o] = b[k] + sum_{c, tap} x[n][c][o * stride + tap * dilation - pad] * w[k][c][tap]
void reference(const Shape& s, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
               std::vector<float>& y)
{
    const int S = s.spatial;
    int out[3];
    out_dims(s, out);
    const long long xp = plane_of(s.in, S), yp = plane_of(out, S);
    const int cpg = s.c / s.groups, kpg = s.k / s.groups, taps = taps_of(s);
    y.assign((size_t)s.n * s.k * yp, 0.f);
    int o[3], t[3], pos[3];
    for (int n = 0; n < s.n; ++n)
        for (int k = 0; k < s.k; ++k)
        {
            const int g = k / kpg;
            for (long long m = 0; m < yp; ++m)
            {
                long long r = m;
                for (int i = S - 1; i >= 0; --i)
                {
                    o[i] = (int)(r % out[i]);
                    r /= out[i];
                }
                double acc = s.bias ? b[k] : 0.0;
                for (int c = 0; c < cpg; ++c)
                {
                    for (int tap = 0; tap < taps; ++tap)
                    {
                        int tt = tap;
                        for (int i = S - 1; i >= 0; --i)
                        {
                            t[i] = tt % s.ker[i];
                            tt /= s.ker[i];
                        }
                        bool inside = true;
                        long long off = 0;
                        for (int i = 0; i < S; ++i)
                        {
                            const int ti = s.flip ? s.ker[i] - 1 - t[i] : t[i];
                            pos[i] = o[i] * s.str[i] + ti * s.dil[i] - s.pad[i];
                            inside = inside && pos[i] >= 0 && pos[i] < s.in[i];
                        }
                        if (!inside)
                            continue;
                        for (int i = 0; i < S; ++i)
                            off = off * s.in[i] + pos[i];
                        const double xv = x[((long long)n * s.c + g * cpg + c) * xp + off];
                        const double wv = w[((long long)k * cpg + c) * taps + tap];
                        acc += xv * wv;
                    }
                }
                y[((long long)n * s.k + k) * yp + m] = (float)acc;
            }
        }
}

// ---------------------------------------------------------------- dispatch (mirrors ConvAlgorithms.cs)

enum Algo
{
    ALGO_AUTO = 0,
    ALGO_IGEMM = 1,
    ALGO_DIRECT = 2,
    ALGO_GEMM = 3,
};

int g_sm_count = 68;
cublasHandle_t g_cublas = nullptr;

int blocks_for(long long elements, long long cap)
{
    return (int)std::min<long long>((elements + 255) / 256, cap);
}

void launch_direct(const ts_conv_params& p, bool spatial3)
{
    const long long plane = plane_of(p.out_d, spatial3 ? 3 : 2);
    const int kpg = p.c_out / p.g;
    const int kc = (kpg % 8 == 0) ? 8 : 4;
    const long long total = (long long)p.n * p.g * plane * ((kpg + kc - 1) / kc);
    const int blocks = blocks_for(total, 1 << 20);
    if (spatial3)
    {
        if (kc == 8)
            ts_conv_direct3d_f32_kc8<<<blocks, 256>>>(p);
        else
            ts_conv_direct3d_f32_kc4<<<blocks, 256>>>(p);
    }
    else
    {
        if (kc == 8)
            ts_conv_direct_f32_kc8<<<blocks, 256>>>(p);
        else
            ts_conv_direct_f32_kc4<<<blocks, 256>>>(p);
    }
}

struct GemmGrid
{
    int bm, bn, split, tiles, blocks_m, blocks_n;
};

// Tile and split-K choice of the implicit GEMM: 128-wide tiles unless a GEMM
// dimension is small, and GEMM-K split so that one (image, group) still fills
// the GPU (two resident blocks per SM) when its tiles do not.
GemmGrid choose_gemm_grid(int M, int kpg, int kg, int n, int g, int force_split)
{
    GemmGrid r;
    r.bm = M >= 96 ? 128 : 64;
    r.bn = kpg >= 96 ? 128 : 64;
    r.tiles = (kg + 7) / 8;
    r.blocks_m = (M + r.bm - 1) / r.bm;
    r.blocks_n = (kpg + r.bn - 1) / r.bn;
    if (force_split > 1)
    {
        r.split = std::min(force_split, r.tiles);
        return r;
    }
    const long long mn = (long long)r.blocks_m * r.blocks_n * n * g;
    const long long target = 2LL * g_sm_count;
    r.split = (int)std::min<long long>(r.tiles, std::max<long long>(1, (target + mn - 1) / mn));
    return r;
}

void launch_igemm(ts_conv_params p, bool spatial3, int force_split, float** scratch)
{
    const int S = spatial3 ? 3 : 2;
    const long long plane = plane_of(p.out_d, S);
    const int M = (int)plane;
    const int kpg = p.c_out / p.g, cpg = p.c_in / p.g;
    int taps = 1;
    for (int i = 0; i < S; ++i)
        taps *= p.k_d[i];
    const GemmGrid grid = choose_gemm_grid(M, kpg, cpg * taps, p.n, p.g, force_split);
    trace("igemm: M=%d kpg=%d kg=%d tile %dx%d blocks %dx%d split=%d of %d tiles", M, kpg, cpg * taps, grid.bm, grid.bn,
          grid.blocks_m, grid.blocks_n, grid.split, grid.tiles);
    p.split_k = grid.split;
    if (grid.split > 1)
    {
        cudaMalloc(&p.ws, (size_t)grid.split * p.n * p.c_out * plane * sizeof(float));
        *scratch = p.ws;
    }
    dim3 grid3(grid.blocks_m, grid.blocks_n, p.n * p.g * grid.split);
    if (spatial3)
    {
        if (grid.bm == 128 && grid.bn == 128)
            ts_conv_igemm_f32_128x128_3d<<<grid3, 256>>>(p);
        else if (grid.bm == 128)
            ts_conv_igemm_f32_128x64_3d<<<grid3, 256>>>(p);
        else if (grid.bn == 128)
            ts_conv_igemm_f32_64x128_3d<<<grid3, 256>>>(p);
        else
            ts_conv_igemm_f32_64x64_3d<<<grid3, 256>>>(p);
    }
    else
    {
        if (grid.bm == 128 && grid.bn == 128)
            ts_conv_igemm_f32_128x128<<<grid3, 256>>>(p);
        else if (grid.bm == 128)
            ts_conv_igemm_f32_128x64<<<grid3, 256>>>(p);
        else if (grid.bn == 128)
            ts_conv_igemm_f32_64x128<<<grid3, 256>>>(p);
        else
            ts_conv_igemm_f32_64x64<<<grid3, 256>>>(p);
    }
    if (grid.split > 1)
    {
        const long long total = (long long)p.n * p.c_out * plane;
        const int blocks = blocks_for(total, 4096);
        if (spatial3)
            ts_conv_splitk_reduce3d_f32<<<blocks, 256>>>(p);
        else
            ts_conv_splitk_reduce_f32<<<blocks, 256>>>(p);
    }
}

// im2col + cuBLAS, in bands of output rows. Column block of a band and group:
// col[m][k], m = pixel of the band, k = (input channel of the group, tap).
//   C (col-major: band pixels x output channels, channel stride out_plane) = col^T * W_g
void launch_gemm(ts_conv_params p, bool spatial3)
{
    const int S = spatial3 ? 3 : 2;
    const long long in_plane = plane_of(p.in_d, S), out_plane = plane_of(p.out_d, S);
    const int rows = S == 2 ? p.out_d[0] : p.out_d[0] * p.out_d[1];
    const int qw = p.out_d[S - 1];
    const int cpg = p.c_in / p.g, kpg = p.c_out / p.g;
    int taps = 1;
    for (int i = 0; i < S; ++i)
        taps *= p.k_d[i];
    const int kg = cpg * taps;
    // A band is as many whole output rows as keep the column block of one group
    // under 256 MB, and at least 256 pixels wide when the output has that many.
    long long band_rows = 1;
    while (band_rows * 2 * qw * kg * 4LL < 256LL * 1024 * 1024 && band_rows * 2 <= rows)
        band_rows *= 2;
    if (band_rows * qw < 256 && band_rows < rows)
        band_rows = std::min<long long>(rows, (256 + qw - 1) / qw);
    const int vec = (kg % 4 == 0) ? 4 : 1;
    trace("gemm: rows=%d qw=%d kpg=%d kg=%d vec=%d band_rows=%lld", rows, qw, kpg, kg, vec, band_rows);
    for (int n = 0; n < p.n; ++n)
    {
        for (int row0 = 0; row0 < rows; row0 += (int)band_rows)
        {
            const int row1 = (int)std::min<long long>(rows, row0 + band_rows);
            const long long band_m = (long long)(row1 - row0) * qw;
            float* col = nullptr;
            cudaMalloc(&col, (size_t)p.g * band_m * kg * sizeof(float));
            for (int g = 0; g < p.g; ++g)
            {
                ts_conv_params q = p;
                q.ws = col + (long long)g * band_m * kg;
                q.row0 = row0;
                q.row1 = row1;
                q.group = g;
                q.image = n;
                const int blocks = blocks_for(band_m * (kg / vec), 65535);
                if (spatial3)
                {
                    if (vec == 4)
                        ts_conv_im2col3d_f32_v4<<<blocks, 256>>>(q);
                    else
                        ts_conv_im2col3d_f32_v1<<<blocks, 256>>>(q);
                }
                else
                {
                    if (vec == 4)
                        ts_conv_im2col_f32_v4<<<blocks, 256>>>(q);
                    else
                        ts_conv_im2col_f32_v1<<<blocks, 256>>>(q);
                }
            }
            const float alpha = 1.f, beta = 0.f;
            const cublasStatus_t st = cublasGemmStridedBatchedEx(
                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)band_m, kpg, kg, &alpha, col, CUDA_R_32F, kg, band_m * kg, p.w,
                CUDA_R_32F, kg, (long long)kpg * kg, &beta,
                p.y + (long long)n * p.c_out * out_plane + (long long)row0 * qw, CUDA_R_32F, (int)out_plane,
                (long long)kpg * out_plane, p.g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                printf("cublasGemmStridedBatchedEx failed with status %d\n", (int)st);
            cudaFree(col);
        }
    }
    if (p.b)
    {
        const long long total = (long long)p.n * p.c_out * out_plane;
        const int blocks = blocks_for(total, 4096);
        if (spatial3)
            ts_conv_add_bias3d_f32<<<blocks, 256>>>(p);
        else
            ts_conv_add_bias_f32<<<blocks, 256>>>(p);
    }
}

void launch_conv(const Shape& s, const ts_conv_params& p, int algo, int force_split, float** scratch)
{
    const bool spatial3 = s.spatial == 3;
    const int cpg = s.c / s.groups;
    if (algo == ALGO_AUTO)
        algo = cpg <= 4 ? ALGO_DIRECT : ALGO_IGEMM;
    if (algo == ALGO_DIRECT)
    {
        trace("direct: kc=%d", (s.k / s.groups) % 8 == 0 ? 8 : 4);
        launch_direct(p, spatial3);
    }
    else if (algo == ALGO_IGEMM)
    {
        launch_igemm(p, spatial3, force_split, scratch);
    }
    else
    {
        launch_gemm(p, spatial3);
    }
}

void conv_forward_checked(const Shape& s, const float* x, const float* w, const float* b, float* y, int algo,
                          int force_split)
{
    ts_conv_params p = fill_params(s, x, w, b, y);
    float* scratch = nullptr;
    launch_conv(s, p, algo, force_split, &scratch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA error after the launch: %s\n", cudaGetErrorString(err));
        exit(2);
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("CUDA error running the convolution: %s\n", cudaGetErrorString(err));
        exit(2);
    }
    if (scratch)
        cudaFree(scratch);
}

// ---------------------------------------------------------------- tests

int g_failures = 0;

// The checks of one algorithm against a ready reference (shared by the shape's algorithms).
void check_with(const Shape& s, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
                const std::vector<float>& ref, int algo, int force_split, const char* label);

void check(const Shape& s, std::mt19937& rng, int algo, int force_split, const char* label)
{
    const int S = s.spatial;
    int out[3];
    out_dims(s, out);
    for (int i = 0; i < S; ++i)
    {
        if (out[i] < 1 || out[i] > 100000)
        {
            printf("SKIP %-62s %-12s (degenerate: output dim %d is %d)\n", describe(s).c_str(), label, i, out[i]);
            return;
        }
    }
    const long long xp = plane_of(s.in, S), yp = plane_of(out, S);
    const int taps = taps_of(s);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)s.n * s.c * xp), w((size_t)s.k * (s.c / s.groups) * taps), b(s.bias ? s.k : 0);
    for (auto& v : x)
        v = nd(rng);
    for (auto& v : w)
        v = nd(rng);
    for (auto& v : b)
        v = nd(rng);
    std::vector<float> ref;
    reference(s, x, w, b, ref);
    check_with(s, x, w, b, ref, algo, force_split, label);
}

// The checks of one algorithm against a ready reference (shared by the shape's algorithms).
void check_with(const Shape& s, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
                const std::vector<float>& ref, int algo, int force_split, const char* label)
{
    const int S = s.spatial;
    int out[3];
    out_dims(s, out);
    const long long xp = plane_of(s.in, S), yp = plane_of(out, S);
    const int taps = taps_of(s);
    trace("reference ready (%zu outputs)", ref.size());

    float *dx, *dw, *db = nullptr, *dy;
    cudaMalloc(&dx, x.size() * sizeof(float));
    cudaMalloc(&dw, w.size() * sizeof(float));
    cudaMalloc(&dy, ref.size() * sizeof(float));
    if (s.bias)
        cudaMalloc(&db, b.size() * sizeof(float));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (s.bias)
        cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, ref.size() * sizeof(float));
    trace("inputs uploaded");
    conv_forward_checked(s, dx, dw, db, dy, algo, force_split);
    trace("convolution done");
    std::vector<float> got(ref.size());
    cudaMemcpy(got.data(), dy, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double max_abs = 0, ref_scale = 0;
    size_t first_bad = ref.size();
    bool nan_mismatch = false;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        const bool ref_nan = std::isnan(ref[i]);
        const bool got_nan = std::isnan(got[i]);
        if (ref_nan || got_nan)
        {
            if (ref_nan != got_nan)
            {
                nan_mismatch = true;
                first_bad = i;
                max_abs = std::numeric_limits<double>::infinity();
            }
            continue;
        }
        const double d = std::fabs(got[i] - ref[i]);
        if (d > max_abs)
        {
            max_abs = d;
            first_bad = i;
        }
        ref_scale = std::max(ref_scale, (double)std::fabs(ref[i]));
    }
    // float accumulation of cpg * taps products of unit-normal values.
    const double tol = 2e-6 * std::sqrt((double)(s.c / s.groups) * taps) * std::max(1.0, ref_scale) + 1e-5;
    const bool ok = !nan_mismatch && max_abs <= tol;
    if (!ok)
        ++g_failures;
    printf("%s %-62s %-12s max|d|=%.3e tol=%.1e%s\n", ok ? "PASS" : "FAIL", describe(s).c_str(), label, max_abs, tol,
           ok ? "" : "  <<< WRONG");
    if (!ok && g_debug)
    {
        // The worst element and a few samples, to tell a wrong value from a shifted or missing one.
        printf("    worst at %zu (k=%lld m=%lld): got %.5f ref %.5f\n", first_bad,
               (long long)((first_bad / yp) % s.k), (long long)(first_bad % yp), got[first_bad], ref[first_bad]);
        for (int t = 0; t < 4; ++t)
        {
            const size_t i = (ref.size() / 4) * t;
            printf("    sample %zu: got %.5f ref %.5f\n", i, got[i], ref[i]);
        }
    }
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    if (db)
        cudaFree(db);
}

std::vector<Shape> test_shapes()
{
    std::vector<Shape> shapes = {
        // 2-D: odd sizes, strides, dilation, flips, groups, depthwise, both tile sizes and their edges.
        make2(2, 16, 32, 17, 13, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        make2(1, 64, 64, 80, 80, 3, 3, 1, 1),
        make2(2, 256, 128, 80, 80, 3, 3, 1, 1, 2, 2, 1, 1, 1, 0, 1),
        make2(1, 64, 128, 160, 160, 1, 1),
        make2(1, 3, 64, 35, 41, 3, 3, 1, 1, 2, 2, 1, 1, 1, 0, 1),
        make2(1, 12, 64, 33, 47, 7, 7, 3, 3, 2, 2),
        make2(1, 32, 32, 20, 20, 3, 3, 2, 2, 1, 1, 2, 2),
        make2(1, 8, 8, 29, 31, 5, 5, 4, 4, 1, 1, 3, 3, 1, 1, 0),
        make2(3, 32, 64, 9, 9, 1, 1, 0, 0, 1, 1, 1, 1, 4, 0, 1),
        make2(1, 64, 128, 21, 27, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1, 0),
        make2(1, 64, 64, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 64, 0, 1),
        make2(1, 16, 16, 23, 23, 3, 3, 2, 2, 2, 2, 2, 2, 16, 0, 1),
        make2(1, 16, 16, 7, 7, 3, 3, 1, 1, 1, 1, 1, 1, 16, 1, 0),
        make2(1, 1, 1, 5, 5, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        make2(1, 64, 32, 130, 130, 9, 9, 4, 4, 1, 1, 1, 1, 1, 0, 1),
        make2(1, 32, 48, 16, 19, 3, 2, 1, 0),
        // Non-square kernels: a last-dim kernel of 1 (the magic-division divisor-1 case),
        // and a first-dim kernel of 1.
        make2(1, 8, 8, 13, 11, 7, 1, 3, 0, 1, 1, 1, 1, 1, 0, 1),
        make2(1, 8, 8, 13, 11, 1, 7, 0, 3, 1, 1, 1, 1, 1, 0, 0),
        make2(1, 8, 16, 9, 17, 3, 1, 1, 0, 2, 1, 1, 1, 1, 0, 1),
        make2(1, 8, 8, 11, 13, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1),
        make2(1, 27, 54, 11, 11, 3, 3, 0, 0, 3, 3, 1, 1, 3, 0, 1),
        make2(1, 4, 8, 13, 7, 3, 5, 0, 2, 2, 1, 1, 2, 2, 0, 1),
        make2(1, 96, 96, 33, 65, 3, 3, 1, 1),
        make2(1, 128, 100, 100, 3, 3, 3, 1, 1),
        make2(1, 100, 128, 3, 100, 3, 3, 1, 1),
        make2(1, 64, 64, 127, 129, 3, 3, 1, 1),
        make2(1, 64, 64, 200, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        // More than 128 output channels (several block columns), few output pixels (the 64x128 tile).
        make2(1, 256, 256, 7, 7, 1, 1),
        make2(1, 256, 256, 7, 7, 3, 3, 1, 1),
        make2(1, 256, 256, 9, 11, 1, 1),
        make2(1, 64, 256, 9, 11, 1, 1),
        make2(1, 256, 192, 7, 7, 1, 1),
        make2(1, 8, 96, 7, 7, 1, 1),
        make2(1, 96, 96, 9, 10, 3, 3, 1, 1),
        make2(1, 96, 128, 3, 32, 3, 3, 1, 1),
        make2(1, 128, 256, 320, 320, 3, 3, 1, 1),
        // 3-D
        make3(1, 16, 32, 5, 17, 13, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        make3(2, 32, 64, 4, 20, 20, 1, 3, 3, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        make3(1, 128, 256, 2, 16, 16, 3, 3, 3, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 0, 1),
        make3(1, 64, 128, 3, 40, 40, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        make3(1, 3, 16, 9, 11, 13, 1, 5, 5, 0, 2, 2, 1, 2, 2, 1, 1, 1, 1, 0, 1),
        make3(1, 32, 32, 6, 8, 9, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 32, 0, 1),
        make3(2, 32, 64, 7, 19, 21, 1, 3, 3, 0, 2, 2, 1, 2, 1, 1, 1, 2, 4, 1, 0),
        make3(1, 64, 128, 5, 10, 10, 2, 2, 2, 0, 0, 0, 2, 2, 2, 1, 1, 1, 1, 0, 1),
        make3(1, 16, 16, 3, 33, 47, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 16, 0, 0),
        make3(1, 1, 1, 2, 4, 4, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        // Minimal shapes (a wrong index shows as one shifted value).
        make2(1, 1, 1, 1, 5, 1, 1),
        make2(1, 1, 1, 5, 1, 1, 1),
        make2(1, 2, 2, 2, 3, 1, 1),
        make2(1, 1, 1, 1, 5, 3, 3, 0, 1),
        make3(1, 1, 1, 1, 1, 5, 1, 1, 1, 0, 0, 1),
        make3(1, 1, 1, 1, 5, 1, 1, 1, 1, 0, 0, 1),
        make3(1, 1, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0),
    };
    return shapes;
}

bool selected(const char* env, int index)
{
    const char* list = getenv(env);
    if (!list || !*list)
        return true;
    return ("," + std::string(list) + ",").find("," + std::to_string(index) + ",") != std::string::npos;
}

void run_tests()
{
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const std::vector<Shape> shapes = test_shapes();
    // Every algorithm on every shape (also where the dispatch would not choose it),
    // forced split-K, both spatial ranks.
    const char* names[] = {"auto", "igemm", "igemm split3", "direct", "gemm"};
    const int kinds[] = {ALGO_AUTO, ALGO_IGEMM, ALGO_IGEMM, ALGO_DIRECT, ALGO_GEMM};
    const int splits[] = {0, 0, 3, 0, 0};
    int runs = 0;
    for (size_t si = 0; si < shapes.size(); ++si)
    {
        if (!selected("CONV_TEST_ONLY", (int)si))
            continue;
        // The double reference is the same for every algorithm of a shape: compute it once.
        // Its draws use the shape's own seed, so what an algorithm sees never depends on
        // how many algorithms run.
        const Shape& shape = shapes[si];
        const int S = shape.spatial;
        int out[3];
        out_dims(shape, out);
        bool degenerate = false;
        for (int i = 0; i < S; ++i)
            degenerate = degenerate || out[i] < 1 || out[i] > 100000;
        if (degenerate)
            continue;
        const long long xp = plane_of(shape.in, S), yp = plane_of(out, S);
        const int taps = taps_of(shape);
        std::mt19937 shape_rng(1234u + (unsigned)si);
        std::vector<float> x((size_t)shape.n * shape.c * xp), w((size_t)shape.k * (shape.c / shape.groups) * taps), b(shape.bias ? shape.k : 0);
        for (auto& v : x)
            v = nd(shape_rng);
        for (auto& v : w)
            v = nd(shape_rng);
        for (auto& v : b)
            v = nd(shape_rng);
        std::vector<float> ref;
        reference(shape, x, w, b, ref);
        for (int a = 0; a < 5; ++a)
        {
            if (!selected("CONV_TEST_ALGOS", a + 1))
                continue;
            trace("--- shape %zu (%s), %s", si, describe(shapes[si]).c_str(), names[a]);
            check_with(shape, x, w, b, ref, kinds[a], splits[a], names[a]);
            ++runs;
        }
    }
    printf("\n%d runs, %d failure(s): %s\n", runs, g_failures, g_failures ? "FAILED" : "ALL PASSED");
}

// ---------------------------------------------------------------- benchmark

// CUDA events as a stopwatch: the GPU time of everything queued since start().
struct Stopwatch
{
    cudaEvent_t start_event, stop_event;

    Stopwatch()
    {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
    }

    void start() { cudaEventRecord(start_event); }

    // Seconds since start(); synchronizes, so call it between rounds.
    float seconds()
    {
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);
        float ms = 0;
        cudaEventElapsedTime(&ms, start_event, stop_event);
        return ms / 1000.f;
    }
};

double time_ms(const Shape& s, const float* x, const float* w, const float* b, float* y, int algo, int iters)
{
    const ts_conv_params p = fill_params(s, x, w, b, y);
    float* scratch = nullptr;
    // Busy for a while before timing, whatever the shape: a GPU coming out of idle runs at a
    // fraction of its clocks (300 MHz against 1600 and more here) for its first tenth of a second.
    for (int i = 0; i < 3; ++i)
        launch_conv(s, p, algo, 0, &scratch);
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    std::vector<float> samples;
    for (int i = 0; i < iters; ++i)
    {
        scratch = nullptr;
        cudaEventRecord(start);
        launch_conv(s, p, algo, 0, &scratch);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        if (scratch)
            cudaFree(scratch);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return samples[samples.size() / 2];
}

std::vector<Shape> bench_shapes()
{
    std::vector<Shape> shapes = {
        // YOLOX-L's conv shapes (batch 1) ...
        make2(1, 12, 64, 320, 320, 3, 3, 1, 1),
        make2(1, 64, 128, 320, 320, 3, 3, 1, 1, 2, 2),
        make2(1, 128, 64, 160, 160, 1, 1),
        make2(1, 64, 64, 160, 160, 3, 3, 1, 1),
        make2(1, 128, 128, 160, 160, 1, 1),
        make2(1, 128, 256, 160, 160, 3, 3, 1, 1, 2, 2),
        make2(1, 256, 128, 80, 80, 1, 1),
        make2(1, 128, 128, 80, 80, 3, 3, 1, 1),
        make2(1, 256, 256, 80, 80, 3, 3, 1, 1),
        make2(1, 256, 512, 80, 80, 3, 3, 1, 1, 2, 2),
        make2(1, 512, 256, 40, 40, 1, 1),
        make2(1, 256, 256, 40, 40, 3, 3, 1, 1),
        make2(1, 512, 512, 40, 40, 3, 3, 1, 1),
        make2(1, 512, 1024, 40, 40, 3, 3, 1, 1, 2, 2),
        make2(1, 1024, 512, 20, 20, 1, 1),
        make2(1, 512, 512, 20, 20, 3, 3, 1, 1),
        // ... then VAE-like, classification-like and video-like shapes.
        make2(1, 256, 80, 80, 80, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1),
        make2(1, 64, 64, 640, 640, 3, 3, 1, 1),
        make2(1, 512, 512, 32, 32, 3, 3, 1, 1),
        make2(1, 512, 512, 16, 16, 3, 3, 1, 1),
        make2(1, 256, 256, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 256, 0, 1),
        make2(1, 128, 128, 320, 320, 3, 3, 1, 1),
        make2(1, 3, 64, 224, 224, 7, 7, 3, 3, 2, 2),
        make2(1, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 64, 0, 1),
        make3(1, 16, 32, 8, 32, 32, 3, 3, 3, 1, 1, 1),
        make3(1, 128, 256, 4, 24, 24, 1, 3, 3, 0, 1, 1),
        make3(1, 128, 512, 2, 32, 32, 3, 3, 3, 0, 1, 1, 1, 2, 2),
        make3(1, 512, 512, 4, 16, 16, 3, 3, 3, 1, 1, 1),
        make3(1, 96, 96, 16, 32, 32, 1, 3, 3, 0, 1, 1),
        make3(1, 512, 512, 4, 32, 32, 3, 3, 3, 1, 1, 1),
    };
    return shapes;
}

void run_bench()
{
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const std::vector<Shape> shapes = bench_shapes();
    printf("%-58s %11s %11s %11s %11s\n", "shape", "auto(ms)", "igemm", "direct", "gemm");
    for (size_t si = 0; si < shapes.size(); ++si)
    {
        if (!selected("CONV_TEST_ONLY", (int)si))
            continue;
        const Shape& s = shapes[si];
        int out[3];
        out_dims(s, out);
        const long long xp = plane_of(s.in, s.spatial), yp = plane_of(out, s.spatial);
        const int taps = taps_of(s);
        const size_t nx = (size_t)s.n * s.c * xp, nw = (size_t)s.k * (s.c / s.groups) * taps, ny = (size_t)s.n * s.k * yp;
        std::vector<float> h(std::min<size_t>(nx, 1u << 20));
        float *x, *w, *y;
        cudaMalloc(&x, nx * sizeof(float));
        cudaMalloc(&w, nw * sizeof(float));
        cudaMalloc(&y, ny * sizeof(float));
        for (auto& v : h)
            v = nd(rng);
        for (size_t off = 0; off < nx; off += h.size())
            cudaMemcpy(x + off, h.data(), std::min(h.size(), nx - off) * sizeof(float), cudaMemcpyHostToDevice);
        for (size_t off = 0; off < nw; off += h.size())
            cudaMemcpy(w + off, h.data(), std::min(h.size(), nw - off) * sizeof(float), cudaMemcpyHostToDevice);
        const double flops = 2.0 * ny * (double)(s.c / s.groups) * taps;
        const int iters = 20;
        const double a = time_ms(s, x, w, nullptr, y, ALGO_AUTO, iters);
        const double i = s.c / s.groups >= 8 ? time_ms(s, x, w, nullptr, y, ALGO_IGEMM, iters) : 0;
        const double d = time_ms(s, x, w, nullptr, y, ALGO_DIRECT, iters);
        const double g = time_ms(s, x, w, nullptr, y, ALGO_GEMM, iters);
        printf("%-58s %7.3f(%4.1fT) %7.3f(%4.1fT) %7.3f(%4.1fT) %7.3f(%4.1fT)\n", describe(s).c_str(), a, flops / a / 1e9,
               i, i > 0 ? flops / i / 1e9 : 0, d, flops / d / 1e9, g, flops / g / 1e9);
        cudaFree(x);
        cudaFree(w);
        cudaFree(y);
    }
}

} // namespace

int main(int argc, char** argv)
{
    // Unbuffered: a crashed run must still show what ran before it.
    setvbuf(stdout, nullptr, _IONBF, 0);
    g_debug = getenv("CONV_TEST_DEBUG") != nullptr;
    int device = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    g_sm_count = prop.multiProcessorCount;
    printf("%s, sm_%d%d, %d SMs, CUDA runtime %d.%d\n", prop.name, prop.major, prop.minor, g_sm_count, CUDART_VERSION / 1000,
           (CUDART_VERSION % 1000) / 10);
    if (cublasCreate(&g_cublas) != CUBLAS_STATUS_SUCCESS)
    {
        printf("cublasCreate failed\n");
        return 1;
    }
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "test" || mode == "all")
        run_tests();
    if (mode == "bench" || mode == "all")
        run_bench();
    cublasDestroy(g_cublas);
    return g_failures ? 1 : 0;
}

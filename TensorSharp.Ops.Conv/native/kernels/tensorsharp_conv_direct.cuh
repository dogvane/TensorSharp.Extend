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
// Direct convolution, F32 (cuDNN's CUDNN_CONVOLUTION_FWD_ALGO_DIRECT), im2col
// (the GEMM algorithm's first half) and the helpers of the GEMM path.
#ifndef TENSORSHARP_CONV_DIRECT_CUH
#define TENSORSHARP_CONV_DIRECT_CUH

#include "tensorsharp_conv_common.cuh"

namespace tsc
{

// Direct convolution: one thread computes KC consecutive output channels of one
// output pixel. Every input value of the pixel's receptive field is loaded once
// and reused for the KC channels; the weight reads are the same for every
// thread of a warp (a broadcast). That is the right trade for few input channels
// per group, where a GEMM tile would mostly multiply padding zeros: the first
// layer (C = 3 .. 12) and depthwise convolution (C/g = 1).
template <int S, int KC>
__device__ __forceinline__ void conv_direct_f32(const ts_conv_params& p)
{
    static_assert(KC == 4 || KC == 8, "");

    Geo<S> geo;
    geo.init(p);

    const int cpg = p.c_in / p.g;
    const int kpg = p.c_out / p.g;
    const int ktiles = (kpg + KC - 1) / KC;
    const long long total = (long long)p.n * p.g * geo.out_plane * ktiles;

    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const int kt = (int)(idx % ktiles);
        long long rest = idx / ktiles;
        const int m = (int)(rest % geo.out_plane);
        rest /= geo.out_plane;
        const int gi = (int)(rest % p.g);
        const int ni = (int)(rest / p.g);
        const int k0 = kt * KC;

        int oc[S];
        decompose<S>(m, geo.out, oc);
        int os[S];
        long long ooff = 0;
#pragma unroll
        for (int i = 0; i < S; ++i)
        {
            os[i] = oc[i] * geo.str[i];
            ooff += (long long)os[i] * geo.ist[i];
        }

        const float* __restrict__ xg = p.x + ((long long)ni * p.c_in + (long long)gi * cpg) * geo.in_plane + ooff;
        // w[k0 + i][c][tap] for the group: (k0 + i) * cpg * taps + c * taps + tap.
        const float* __restrict__ wg = p.w + ((long long)gi * kpg + k0) * cpg * geo.taps;

        float acc[KC];
#pragma unroll
        for (int i = 0; i < KC; ++i)
            acc[i] = (p.b && k0 + i < kpg) ? p.b[(long long)gi * kpg + k0 + i] : 0.0f;

        int at[S];
#pragma unroll
        for (int i = 0; i < S; ++i)
            at[i] = 0;
        int unused_channel = 0;
        for (int tap = 0; tap < geo.taps; ++tap)
        {
            bool inside;
            const long long toff = tap_offset<S>(geo, at, os, p.flip != 0, inside);
            if (inside)
            {
                const float* __restrict__ xp = xg + toff;
                for (int c = 0; c < cpg; ++c)
                {
                    const float xv = xp[(long long)c * geo.in_plane];
                    const float* __restrict__ wp = wg + (long long)c * geo.taps + tap;
#pragma unroll
                    for (int i = 0; i < KC; ++i)
                        // The last channel group of a group may be partial: its accumulators are never stored.
                        if (k0 + i < kpg)
                            acc[i] = fmaf(xv, wp[(long long)i * cpg * geo.taps], acc[i]);
                }
            }
            tap_advance<S>(at, geo.ker, unused_channel, 1);
        }

        float* __restrict__ yp = p.y + ((long long)ni * p.c_out + (long long)gi * kpg + k0) * geo.out_plane + m;
#pragma unroll
        for (int i = 0; i < KC; ++i)
            if (k0 + i < kpg)
                yp[(long long)i * geo.out_plane] = acc[i];
    }
}

// im2col into col[m][k] (m = output pixel, row-major over the band's output
// rows [row0, row1); k = (input channel of the group, tap), cuDNN's GEMM
// algorithm). Out-of-range taps are zero. VEC consecutive k per thread, one
// vector store, so kg must be a multiple of VEC (the caller picks VEC).
// The column block of one band and group is contiguous, in the order cuBLAS
// reads it as the transposed operand of the GEMM (see the managed side).
template <int S, int VEC>
__device__ __forceinline__ void im2col_f32(const ts_conv_params& p)
{
    static_assert(VEC == 1 || VEC == 4, "");

    Geo<S> geo;
    geo.init(p);

    const int cpg = p.c_in / p.g;
    const int kg = cpg * geo.taps;
    const int qw = geo.out[S - 1];
    const long long band_m = (long long)(p.row1 - p.row0) * qw;
    const long long kq = kg / VEC;
    const long long total = band_m * kq;

        const float* __restrict__ xg =
            p.x + ((long long)p.image * p.c_in + (long long)p.group * cpg) * geo.in_plane;
        float* __restrict__ col = p.ws;

    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const int kq_i = (int)(idx % kq);
        const long long ml = idx / kq;
        const int m = (int)(p.row0 * qw + ml);
        const int kfirst = kq_i * VEC;

        int oc[S];
        decompose<S>(m, geo.out, oc);
        int os[S];
        long long ooff = 0;
#pragma unroll
        for (int i = 0; i < S; ++i)
        {
            os[i] = oc[i] * geo.str[i];
            ooff += (long long)os[i] * geo.ist[i];
        }
        int c = kfirst / geo.taps;
        int at[S];
        tap_digits<S>(kfirst - c * geo.taps, geo.ker, at);

        float v[VEC];
#pragma unroll
        for (int i = 0; i < VEC; ++i)
        {
            bool inside = c < cpg;
            long long toff = 0;
#pragma unroll
            for (int d = 0; d < S; ++d)
            {
                const int tt = p.flip ? geo.ker[d] - 1 - at[d] : at[d];
                const int td = tt * geo.dil[d] - geo.pad[d];
                inside = inside && (unsigned)(os[d] + td) < (unsigned)geo.in[d];
                toff += (long long)td * geo.ist[d];
            }
            v[i] = inside ? xg[(long long)c * geo.in_plane + toff + ooff] : 0.0f;
            tap_advance<S>(at, geo.ker, c, 1);
        }

        float* dst = col + ml * kg + kfirst;
        if constexpr (VEC == 4)
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        else
            dst[0] = v[0];
    }
}

// y[n][c][pixel] += b[c] (the GEMM algorithm's epilogue: cuBLAS writes the
// product without a per-row bias).
__device__ __forceinline__ void add_bias_f32(const ts_conv_params& p, int spatial)
{
    long long plane = 1;
    for (int i = 0; i < spatial; ++i)
        plane *= p.out_d[i];
    const long long total = (long long)p.n * p.c_out * plane;
    const float* __restrict__ b = p.b;
    float* __restrict__ y = p.y;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const int c = (int)((idx / plane) % p.c_out);
        y[idx] += b[c];
    }
}

} // namespace tsc

#endif // TENSORSHARP_CONV_DIRECT_CUH

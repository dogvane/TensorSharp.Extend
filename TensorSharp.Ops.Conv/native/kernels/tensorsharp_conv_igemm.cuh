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
// Implicit GEMM, F32, FMA (cuDNN's CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM).
//
// The convolution of one (image, group) is a GEMM
//     y[pixel, k] = sum_{c, tap} x[pixel * stride + tap * dilation - pad, c] * w[k, c, tap]
// with GEMM-M = output pixels, GEMM-N = output channels of the group and
// GEMM-K = (input channels of the group) x taps. No im2col matrix exists: the
// A tile is gathered straight from the input into shared memory.
//
// Tiling (the dispatch on the managed side picks the tile per shape):
//   block tile BM x BN x 8, 256 threads as NTX x NTY, each thread owning a
//   TM x TN register tile of the BM x BN tile.
//   A thread's 8 rows (columns) are two groups of 4 that sit BM/2 (BN/2) apart.
//   With that ownership every float4 read of the main loop is broadcast or
//   hits four distinct banks (a thread group starts every 4 banks), so the
//   shared tiles need no XOR swizzle.
//   As is [k][m] with a +4 row pad: the 8 k-slots of one store phase then land
//   on 8 different bank quadruples. Bs is [k][n].
// Global -> shared goes through registers, so the loads of tile i+1 are in
// flight while tile i is computed (two __syncthreads per k-step).
//
// The main loop is kept short enough to feed the FMA pipe: 512 FMAs per thread
// and k-step against about 60 other instructions. The (channel, tap) position
// of a thread's k-slot advances by 8 a step without a division or a loop (a
// carry when the taps number 8 or more, digits by a magic multiplication), and
// whether the weights take float4 loads is decided when the kernel starts, not
// per step. A block tile whose every pixel reads every tap from inside the
// input (an interior tile: most of a feature map) loads without bounds checks;
// only the border tiles run the predicated loads.
//
// Weights are read in their native OIHW / OIDHW layout, 4 (2) consecutive k per
// thread, which is a coalesced row-major read.
//
// Split-K (deterministic, like cuDNN's split-k convolutions): when the tiles
// of one (image, group) do not fill the GPU, GEMM-K is split too; each split
// writes a partial sum to ws and ts_conv_splitk_reduce_f32 sums them with the
// bias.
#ifndef TENSORSHARP_CONV_IGEMM_CUH
#define TENSORSHARP_CONV_IGEMM_CUH

#include "tensorsharp_conv_common.cuh"

#include <type_traits>

namespace tsc
{

template <int S, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void conv_igemm_f32(const ts_conv_params& p)
{
    constexpr int BK = 8;
    constexpr int NTX = BN / TN;
    constexpr int NTY = BM / TM;
    constexpr int GA = BM / 32; // A elements per thread
    constexpr int GB = BN / 32; // B elements per thread
    constexpr int SA = BM + 4;
    constexpr int SB = BN + 4;
    static_assert(NTX * NTY == 256, "the implicit GEMM block has 256 threads");
    static_assert(GA * 32 == BM && GB * 32 == BN, "BM and BN are 64 or 128");
    static_assert(GA == 2 || GA == 4, "");
    static_assert(GB == 2 || GB == 4, "");
    static_assert((TM == 4 || TM == 8) && (TN == 4 || TN == 8), "thread tiles are 4x4 .. 8x8");
    static_assert(SA % 4 == 0 && SB % 4 == 0, "rows of the shared tiles are 16-byte aligned");

    __shared__ __align__(16) float As[2][BK * SA];
    __shared__ __align__(16) float Bs[2][BK * SB];

    Geo<S> geo;
    geo.init(p);

    const int tid = threadIdx.x;
    const int tx = tid % NTX;
    const int ty = tid / NTX;
    const int taps = geo.taps;

    const int cpg = p.c_in / p.g;
    const int kpg = p.c_out / p.g;
    const int kg = cpg * taps;
    const int M = (int)geo.out_plane;
    const int ip = (int)geo.in_plane; // elements of one input channel plane (the caller keeps it below 2^31)

    const int split = blockIdx.z % p.split_k;
    const int ng = blockIdx.z / p.split_k;
    const int gi = ng % p.g;
    const int ni = ng / p.g;

    const float* __restrict__ xg = p.x + ((long long)ni * p.c_in + (long long)gi * cpg) * geo.in_plane;
    const float* __restrict__ wg = p.w + (long long)gi * kpg * kg;

    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;

    // GEMM-K range of this split, in whole k-tiles.
    const int tiles = (kg + BK - 1) / BK;
    const int t_begin = (int)((long long)tiles * split / p.split_k);
    const int t_end = (int)((long long)tiles * (split + 1) / p.split_k);

    // ---- A side: the im2col gather of the thread's k-slot over GA consecutive pixels.
    const int akk = tid % BK;
    const int amg = tid / BK;
    int os[GA][S];  // strided origin of the pixel, in input coordinates
    int ooff[GA];   // memory offset of that origin in the (image, group) input
    unsigned ovmask = 0; // bit j: the pixel exists
#pragma unroll
    for (int j = 0; j < GA; ++j)
    {
        const int mm = m0 + amg * GA + j;
        int oc[S];
        ovmask |= (mm < M) ? (1u << j) : 0u;
        decompose<S>(mm < M ? mm : 0, geo.out, oc);
        int off = 0;
#pragma unroll
        for (int i = 0; i < S; ++i)
        {
            os[j][i] = oc[i] * geo.str[i];
            off += os[j][i] * geo.ist[i];
        }
        ooff[j] = off;
    }
    int ac; // input channel of the thread's k-slot
    int at; // flattened tap index of the thread's k-slot
    {
        const int k = t_begin * BK + akk;
        ac = k / taps;
        at = k - ac * taps;
    }
    // 1x1 (and any taps that divide 8): a k-step never crosses a tap boundary,
    // so the tap digits never change and only the channel advances.
    const bool taps_tile = (BK % taps) == 0;
    const int ac_step = BK / taps;

    // The input offset of the current tap from the strided origin of an output
    // pixel, in td, and its distance in the input, in toff. A tap's digits are
    // read off the flattened index with multiplications alone.
    auto tap_delta = [&](int (&td)[S], int& toff)
    {
        int rest = at;
        toff = 0;
#pragma unroll
        for (int i = 0; i < S - 1; ++i)
        {
            // A divisor of 1 has no 32-bit magic (ceil(2^32 / 1) overflows): the digit is the rest.
            const int d = geo.tprod[i] == 1 ? rest : (int)__umulhi((unsigned)rest, geo.tmagic[i]);
            const int tt = p.flip ? geo.ker[i] - 1 - d : d;
            td[i] = tt * geo.dil[i] - geo.pad[i];
            toff += td[i] * geo.ist[i];
            rest -= d * geo.tprod[i];
        }
        const int tt = p.flip ? geo.ker[S - 1] - 1 - rest : rest;
        td[S - 1] = tt * geo.dil[S - 1] - geo.pad[S - 1];
        toff += td[S - 1] * geo.ist[S - 1];
    };
    int td0[S];
    int toff0 = 0;
    tap_delta(td0, toff0);

    auto advance = [&]()
    {
        if (taps_tile)
        {
            ac += ac_step;
        }
        else if (taps >= BK)
        {
            // At most one carry out of the tap digits.
            at += BK;
            if (at >= taps)
            {
                at -= taps;
                ++ac;
            }
        }
        else
        {
            at += BK;
            while (at >= taps)
            {
                at -= taps;
                ++ac;
            }
        }
    };

    auto load_a_inside = [&](float (&av)[GA])
    {
        int td[S];
        int toff;
        if (taps_tile)
        {
#pragma unroll
            for (int i = 0; i < S; ++i)
                td[i] = td0[i];
            toff = toff0;
        }
        else
        {
            tap_delta(td, toff);
        }
        const int cb = ac * ip + toff;
        const bool cvalid = ac < cpg;
#pragma unroll
        for (int j = 0; j < GA; ++j)
            av[j] = (cvalid && (ovmask & (1u << j))) ? xg[cb + ooff[j]] : 0.0f;
        advance();
    };
    auto load_a_border = [&](float (&av)[GA])
    {
        int td[S];
        int toff;
        tap_delta(td, toff);
        const int cb = ac * ip + toff;
        const bool cvalid = ac < cpg;
#pragma unroll
        for (int j = 0; j < GA; ++j)
        {
            bool v = cvalid && (ovmask & (1u << j));
#pragma unroll
            for (int i = 0; i < S; ++i)
                v = v && (unsigned)(os[j][i] + td[i]) < (unsigned)geo.in[i];
            av[j] = v ? xg[cb + ooff[j]] : 0.0f;
        }
        advance();
    };

    // ---- B side: GB consecutive k of one output channel row of the group's weights.
    const int bn = tid % BN;
    const int bkg = tid / BN;
    const bool bnvalid = n0 + bn < kpg;
    const float* __restrict__ wrow = wg + (long long)(n0 + bn) * kg;
    // Row-major weights of a k that is a multiple of GB, from an aligned base, take one
    // vector load per thread; anything else goes one k at a time.
    const bool wvec = (kg % GB == 0) && ((reinterpret_cast<uintptr_t>(wg) & (4 * GB - 1)) == 0);

    auto load_b = [&](int k0, float (&bv)[GB])
    {
#pragma unroll
        for (int i = 0; i < GB; ++i)
            bv[i] = 0.0f;
        if (!bnvalid)
            return;
        const int k = k0 + bkg * GB;
        if (wvec && k + GB <= kg)
        {
            if constexpr (GB == 4)
            {
                const float4 v = *reinterpret_cast<const float4*>(wrow + k);
                bv[0] = v.x;
                bv[1] = v.y;
                bv[2] = v.z;
                bv[3] = v.w;
            }
            else
            {
                const float2 v = *reinterpret_cast<const float2*>(wrow + k);
                bv[0] = v.x;
                bv[1] = v.y;
            }
            return;
        }
#pragma unroll
        for (int i = 0; i < GB; ++i)
            if (k + i < kg)
                bv[i] = wrow[k + i];
    };

    // Every pixel of the block reads every tap from inside the input.
    bool interior = true;
    {
        const int last = min(m0 + BM, M) - 1;
        int firstc[S], lastc[S];
        decompose<S>(m0, geo.out, firstc);
        decompose<S>(last, geo.out, lastc);
        bool same_line = true;
#pragma unroll
        for (int i = 0; i < S; ++i)
        {
            const int lo = same_line ? firstc[i] : 0;
            const int hi = same_line ? lastc[i] : geo.out[i] - 1;
            interior = interior && lo * geo.str[i] - geo.pad[i] >= 0 &&
                       (long long)hi * geo.str[i] + (geo.ker[i] - 1) * geo.dil[i] - geo.pad[i] < geo.in[i];
            same_line = same_line && firstc[i] == lastc[i];
        }
    }

    float acc[TM][TN];
#pragma unroll
    for (int ar = 0; ar < TM; ++ar)
#pragma unroll
        for (int cu = 0; cu < TN; ++cu)
            acc[ar][cu] = 0.0f;

    // The k-loop over this split's tiles.
    auto run = [&]()
    {
        float av[GA];
        float bv[GB];
        if (interior)
            load_a_inside(av);
        else
            load_a_border(av);
        load_b(t_begin * BK, bv);

        for (int step = t_begin; step < t_end; ++step)
        {
            const int buf = step & 1;
            // Everyone finished reading the tile that last used this buffer (two steps ago).
            if (step > t_begin)
                __syncthreads();
            if constexpr (GA == 4)
                *reinterpret_cast<float4*>(&As[buf][akk * SA + amg * 4]) = make_float4(av[0], av[1], av[2], av[3]);
            else
                *reinterpret_cast<float2*>(&As[buf][akk * SA + amg * 2]) = make_float2(av[0], av[1]);
#pragma unroll
            for (int i = 0; i < GB; ++i)
                Bs[buf][(bkg * GB + i) * SB + bn] = bv[i];
            __syncthreads();
            // The next tile's global loads are issued before this tile's math.
            if (step + 1 < t_end)
            {
                if (interior)
                    load_a_inside(av);
                else
                    load_a_border(av);
                load_b((step + 1) * BK, bv);
            }

            const float* __restrict__ Asb = As[buf];
            const float* __restrict__ Bsb = Bs[buf];
#pragma unroll
            for (int kk = 0; kk < BK; ++kk)
            {
                float a[TM];
#pragma unroll
                for (int u = 0; u < TM / 4; ++u)
                {
                    const float4 v = *reinterpret_cast<const float4*>(&Asb[kk * SA + ty * 4 + u * (BM / 2)]);
                    a[u * 4 + 0] = v.x;
                    a[u * 4 + 1] = v.y;
                    a[u * 4 + 2] = v.z;
                    a[u * 4 + 3] = v.w;
                }
#pragma unroll
                for (int v = 0; v < TN / 4; ++v)
                {
                    float b[4];
                    const float4 w4 = *reinterpret_cast<const float4*>(&Bsb[kk * SB + tx * 4 + v * (BN / 2)]);
                    b[0] = w4.x;
                    b[1] = w4.y;
                    b[2] = w4.z;
                    b[3] = w4.w;
#pragma unroll
                    for (int u = 0; u < TM / 4; ++u)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
#pragma unroll
                            for (int cu = 0; cu < 4; ++cu)
                                acc[u * 4 + j][v * 4 + cu] = fmaf(a[u * 4 + j], b[cu], acc[u * 4 + j][v * 4 + cu]);
                }
            }
        }
    };
    run();

    // ---- Epilogue: bias (fused, like cudnnConvolutionBiasActivationForward), then the output
    // tile in NCHW / NCDHW order. A thread's 4 consecutive pixels of one row are one
    // float4 store whenever output rows are a multiple of 4 pixels.
    const bool partial = p.split_k > 1;
    float* __restrict__ out;
    const float* __restrict__ bias;
    if (partial)
    {
        out = p.ws + ((long long)split * p.n + ni) * p.c_out * geo.out_plane + (long long)gi * kpg * geo.out_plane;
        bias = nullptr; // the reduction adds it
    }
    else
    {
        out = p.y + ((long long)ni * p.c_out + (long long)gi * kpg) * geo.out_plane;
        bias = p.b ? p.b + (long long)gi * kpg : nullptr;
    }
    const int qw = geo.out[S - 1];
    // Width multiple of 4 is necessary but not sufficient: a contiguous view with a
    // non-16-byte-aligned base (StorageOffset % 4 != 0) must take the scalar path.
    const bool vecy = (qw & 3) == 0
        && ((reinterpret_cast<uintptr_t>(out) & (sizeof(float4) - 1)) == 0);

#pragma unroll
    for (int cu = 0; cu < TN; ++cu)
    {
        const int col = n0 + tx * 4 + (cu & 3) + (cu >> 2) * (BN / 2);
        if (col >= kpg)
            continue;
        const float bias_v = bias ? bias[col] : 0.0f;
        float* __restrict__ orow = out + (long long)col * geo.out_plane;
#pragma unroll
        for (int u = 0; u < TM / 4; ++u)
        {
            const int mfirst = m0 + ty * 4 + u * (BM / 2);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = acc[u * 4 + j][cu] + bias_v;
            if (vecy && mfirst + 4 <= M && (mfirst % qw) + 4 <= qw)
            {
                *reinterpret_cast<float4*>(orow + mfirst) = make_float4(v[0], v[1], v[2], v[3]);
            }
            else
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (mfirst + j < M)
                        orow[mfirst + j] = v[j];
            }
        }
    }
}

// Sum the split-K partials and add the bias: y = b + sum_s ws[s].
__device__ __forceinline__ void conv_splitk_reduce_f32(const ts_conv_params& p, int spatial)
{
    long long plane = 1;
    for (int i = 0; i < spatial; ++i)
        plane *= p.out_d[i];
    const long long total = (long long)p.n * p.c_out * plane;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const int c = (int)((idx / plane) % p.c_out);
        float sum = p.b ? p.b[c] : 0.0f;
        const float* __restrict__ ws = p.ws + idx;
        for (int s = 0; s < p.split_k; ++s)
            sum += ws[(long long)s * total];
        p.y[idx] = sum;
    }
}

} // namespace tsc

#endif // TENSORSHARP_CONV_IGEMM_CUH

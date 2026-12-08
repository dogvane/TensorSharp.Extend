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
// Shared definitions of the TensorSharp.Ops.Conv CUDA kernels (F32, NCHW / NCDHW).
//
// Baseline toolchain: CUDA 12.4 nvcc. Every exported kernel is extern "C" and takes
// one POD argument struct (ts_conv_params) by value, so the managed side launches it
// through the CUDA driver API with a single kernel parameter. The struct layout is
// mirrored by TensorSharp.Ops.Conv/Cuda/ConvKernelParams.cs: pointers first, then
// long long, then int, in this order, with no padding between them on either side.
//
// Layouts (row-major):
//   x [N, C, in_d[0], .., in_d[S-1]]        w [K, C/g, k_d[0], .., k_d[S-1]]
//   y [N, K, out_d[0], .., out_d[S-1]]      b [K] (optional)
// Spatial arrays are ordered slowest-varying first ([D], H, W) like cuDNN's padA /
// filterStrideA / dilationA. Only the first S entries are used (S = 2 or 3).
//
// flip = 0 is cross-correlation (PyTorch / most frameworks' "conv2d"); flip = 1
// mirrors every tap (cuDNN's CUDNN_CONVOLUTION mode).
#ifndef TENSORSHARP_CONV_COMMON_CUH
#define TENSORSHARP_CONV_COMMON_CUH

#include <stdint.h>
#include <vector_types.h>

struct ts_conv_params
{
    const float* x;    // input
    const float* w;    // weights
    const float* b;    // bias [c_out], or null
    float*       y;    // output
    float*       ws;   // split-K partials [split_k][N][K][out plane], or null
    long long    ws_elems;
    int n;             // batch
    int g;             // groups
    int c_in;          // input channels (all groups)
    int c_out;         // output channels (all groups)
    int in_d[3];       // input spatial dims, slowest first
    int out_d[3];      // output spatial dims, slowest first
    int k_d[3];        // kernel spatial dims, slowest first
    int pad[3];        // zero padding before the input (cuDNN's padA); a post padding
                      // only shows up through out_d
    int str[3];        // strides
    int dil[3];        // dilations
    int spatial;       // 2 or 3
    int flip;          // 0 = cross-correlation, 1 = convolution (mirrored taps)
    int split_k;       // 1 = store straight to y; > 1 = store partials to ws
    int row0;          // im2col: first output row (index over out_d[0..S-2]) of the band
    int row1;          // im2col: one past the last output row of the band
    int group;         // im2col: the group whose input channels are expanded
    int image;         // im2col: the image whose pixels are expanded
};

namespace tsc
{
constexpr int BK = 8;

// ceil(2^32 / d): floor(n * magic_div(d) / 2^32) is n / d for every n below 2^32 / (d - 1),
// so for all n below 2^16 while d is below 2^16. The kernels keep their dividends there.
__device__ __forceinline__ unsigned magic_div(unsigned d)
{
    return (unsigned)((0x100000000ULL + d - 1) / d);
}

// The dimensions and derived strides of one convolution, as register-resident
// values (every loop over S is unrolled at compile time).
template <int S>
struct Geo
{
    int in[S], out[S], ker[S], pad[S], str[S], dil[S];
    int ist[S];         // element strides of one input channel plane
    long long in_plane; // elements of one input channel plane
    long long out_plane;
    int taps;
    int tprod[S > 1 ? S - 1 : 1];     // taps below one digit: the product of the kernel dims after it
    unsigned tmagic[S > 1 ? S - 1 : 1]; // magic_div of the same, to read a tap's digits off its index

    __device__ __forceinline__ void init(const ts_conv_params& p)
    {
        long long stride = 1;
        taps = 1;
        in_plane = 1;
#pragma unroll
        for (int i = S - 1; i >= 0; --i)
        {
            in[i] = p.in_d[i];
            out[i] = p.out_d[i];
            ker[i] = p.k_d[i];
            pad[i] = p.pad[i];
            str[i] = p.str[i];
            dil[i] = p.dil[i];
            ist[i] = (int)stride;
            in_plane *= in[i];
            stride *= in[i];
            taps *= ker[i];
        }
        out_plane = 1;
#pragma unroll
        for (int i = 0; i < S; ++i)
            out_plane *= out[i];
#pragma unroll
        for (int i = 0; i < S - 1; ++i)
        {
            int prod = 1;
#pragma unroll
            for (int j = i + 1; j < S; ++j)
                prod *= ker[j];
            tprod[i] = prod;
            tmagic[i] = magic_div((unsigned)prod);
        }
    }
};

// Output pixel index -> spatial coordinates (slowest first). Uses the runtime
// divisors only where an index is decomposed once per thread.
template <int S>
__device__ __forceinline__ void decompose(int m, const int (&d)[S], int (&o)[S])
{
    if constexpr (S == 2)
    {
        o[0] = m / d[1];
        o[1] = m - o[0] * d[1];
    }
    else
    {
        const int pq = d[1] * d[2];
        o[0] = m / pq;
        const int r = m - o[0] * pq;
        o[1] = r / d[2];
        o[2] = r - o[1] * d[2];
    }
}

// Flattened tap index -> tap coordinates (slowest first).
template <int S>
__device__ __forceinline__ void tap_digits(int t, const int (&ker)[S], int (&d)[S])
{
    if constexpr (S == 2)
    {
        d[0] = t / ker[1];
        d[1] = t - d[0] * ker[1];
    }
    else
    {
        const int rs = ker[1] * ker[2];
        d[0] = t / rs;
        const int r = t - d[0] * rs;
        d[1] = r / ker[2];
        d[2] = r - d[1] * ker[2];
    }
}

// Advance (channel, tap digits) by dk flattened taps with carries only: the
// GEMM-K tiles of the implicit GEMM cross tap and channel boundaries without a
// single integer division in the main loop. The fastest digit absorbs dk, every
// overflow of a digit carries into the next one, the last into the channel.
template <int S>
__device__ __forceinline__ void tap_advance(int (&t)[S], const int (&ker)[S], int& c, int dk)
{
    int carry = dk;
#pragma unroll
    for (int i = S - 1; i >= 0; --i)
    {
        t[i] += carry;
        carry = 0;
        while (t[i] >= ker[i])
        {
            t[i] -= ker[i];
            ++carry;
        }
    }
    c += carry;
}

// The input offset of a tap from the strided origin of an output pixel (the
// pixel's own offset is not included), and whether that tap is inside the input
// for the pixel whose strided origin is os.
template <int S>
__device__ __forceinline__ long long tap_offset(const Geo<S>& geo, const int (&t)[S], const int (&os)[S],
                                                 bool flip, bool& inside)
{
    long long off = 0;
    inside = true;
#pragma unroll
    for (int i = 0; i < S; ++i)
    {
        const int tt = flip ? geo.ker[i] - 1 - t[i] : t[i];
        const int td = tt * geo.dil[i] - geo.pad[i];
        const int pos = os[i] + td;
        inside = inside && (unsigned)pos < (unsigned)geo.in[i];
        off += (long long)td * geo.ist[i];
    }
    return off;
}

} // namespace tsc

#endif // TENSORSHARP_CONV_COMMON_CUH

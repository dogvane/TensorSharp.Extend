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
// The exported entry points of the TensorSharp.Ops.Conv CUDA kernels. The
// managed side (TensorSharp.Ops.Conv/Cuda/ConvKernels.cs) looks each of them up
// by these names; the suffixes name the tile, not the shape, and the dispatch
// on the managed side picks one per convolution (see ConvAlgorithms.cs).
//
//   ts_conv_igemm_f32_<BM>x<BN>[_3d]     implicit GEMM, F32, one (image, group, split) per blockIdx.z
//   ts_conv_direct[_3d]_f32_kc<KC>       direct convolution, KC output channels per thread
//   ts_conv_im2col[_3d]_f32_v<VEC>       im2col of one band, image and group into the workspace
//   ts_conv_add_bias[_3d]_f32            y += b[c]
//   ts_conv_splitk_reduce[_3d]_f32       y = b + sum of the split-K partials
#include "tensorsharp_conv_common.cuh"
#include "tensorsharp_conv_igemm.cuh"
#include "tensorsharp_conv_direct.cuh"

#define TSC_IGEMM_EXPORT(NAME, S, BM, BN, TM, TN)                                                      \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME(const ts_conv_params p)                 \
    {                                                                                                  \
        tsc::conv_igemm_f32<S, BM, BN, TM, TN>(p);                                                     \
    }

TSC_IGEMM_EXPORT(ts_conv_igemm_f32_128x128, 2, 128, 128, 8, 8)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_128x64, 2, 128, 64, 8, 4)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_64x128, 2, 64, 128, 4, 8)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_64x64, 2, 64, 64, 4, 4)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_128x128_3d, 3, 128, 128, 8, 8)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_128x64_3d, 3, 128, 64, 8, 4)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_64x128_3d, 3, 64, 128, 4, 8)
TSC_IGEMM_EXPORT(ts_conv_igemm_f32_64x64_3d, 3, 64, 64, 4, 4)

#define TSC_DIRECT_EXPORT(NAME, S, KC)                                                                 \
    extern "C" __global__ void __launch_bounds__(256) NAME(const ts_conv_params p)                    \
    {                                                                                                  \
        tsc::conv_direct_f32<S, KC>(p);                                                                \
    }

TSC_DIRECT_EXPORT(ts_conv_direct_f32_kc8, 2, 8)
TSC_DIRECT_EXPORT(ts_conv_direct_f32_kc4, 2, 4)
TSC_DIRECT_EXPORT(ts_conv_direct3d_f32_kc8, 3, 8)
TSC_DIRECT_EXPORT(ts_conv_direct3d_f32_kc4, 3, 4)

#define TSC_IM2COL_EXPORT(NAME, S, VEC)                                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(const ts_conv_params p)                    \
    {                                                                                                  \
        tsc::im2col_f32<S, VEC>(p);                                                                    \
    }

TSC_IM2COL_EXPORT(ts_conv_im2col_f32_v4, 2, 4)
TSC_IM2COL_EXPORT(ts_conv_im2col_f32_v1, 2, 1)
TSC_IM2COL_EXPORT(ts_conv_im2col3d_f32_v4, 3, 4)
TSC_IM2COL_EXPORT(ts_conv_im2col3d_f32_v1, 3, 1)

extern "C" __global__ void __launch_bounds__(256) ts_conv_add_bias_f32(const ts_conv_params p)
{
    tsc::add_bias_f32(p, 2);
}

extern "C" __global__ void __launch_bounds__(256) ts_conv_add_bias3d_f32(const ts_conv_params p)
{
    tsc::add_bias_f32(p, 3);
}

extern "C" __global__ void __launch_bounds__(256) ts_conv_splitk_reduce_f32(const ts_conv_params p)
{
    tsc::conv_splitk_reduce_f32(p, 2);
}

extern "C" __global__ void __launch_bounds__(256) ts_conv_splitk_reduce3d_f32(const ts_conv_params p)
{
    tsc::conv_splitk_reduce_f32(p, 3);
}

// ---------------------------------------------------------------- MaxPool2d, channel affine, global average pool
// The ops a ConvNet needs around the convolutions: torch's MaxPool2d (padded taps read
// -infinity, so only in-range taps count), BatchNorm folded to a per-channel affine
// (y[n,c,p] = gamma[c] * x[n,c,p] + beta[c], gamma then beta packed in one 2C vector) and
// AdaptiveAvgPool2d(1) (the mean of each channel plane).

#include <float.h>

namespace tsc
{

__device__ __forceinline__ void maxpool2d_f32(const ts_conv_params& p)
{
    // x [n, c, ih, iw] -> y [n, c, oh, ow]; k_d[0..1] = kh, kw; pad, str as conv's.
    const int ih = p.in_d[0], iw = p.in_d[1];
    const int oh = p.out_d[0], ow = p.out_d[1];
    const int kh = p.k_d[0], kw = p.k_d[1];
    const long long plane = (long long)ih * iw;
    const long long outPlane = (long long)oh * ow;
    const long long total = (long long)p.n * p.c_out * outPlane;

    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const int ow_i = (int)(idx % ow);
        const int oh_i = (int)((idx / ow) % oh);
        const int c = (int)((idx / outPlane) % p.c_out);
        const int n = (int)(idx / (outPlane * p.c_out));
        const float* __restrict__ xc = p.x + ((long long)n * p.c_out + c) * plane;
        float acc = -FLT_MAX;
        for (int t = 0; t < kh * kw; ++t)
        {
            const int ty = t / kw, tx = t - ty * kw;
            const int iy = oh_i * p.str[0] + ty - p.pad[0];
            const int ix = ow_i * p.str[1] + tx - p.pad[1];
            if ((unsigned)iy < (unsigned)ih && (unsigned)ix < (unsigned)iw)
                acc = fmaxf(acc, xc[(long long)iy * iw + ix]);
        }
        p.y[idx] = acc;
    }
}

__device__ __forceinline__ void channel_affine_f32(const ts_conv_params& p)
{
    // y[n,c,p] = gamma[c] * x[n,c,p] + beta[c]; b = [gamma (c_out), beta (c_out)].
    const int cOut = p.c_out;
    const int channels = cOut * p.g;
    const long long plane = (long long)p.in_d[0] * p.in_d[1] * p.in_d[2];
    const long long total = (long long)p.n * channels * plane;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const int c = (int)((idx / plane) % channels);
        p.y[idx] = fmaf(p.b[c], p.x[idx], p.b[cOut + c]);
    }
}

__device__ __forceinline__ void gap_f32(const ts_conv_params& p)
{
    // y[n, c] = mean of x[n, c, :]: AdaptiveAvgPool2d(1).
    const int channels = p.c_out * p.g;
    const long long plane = (long long)p.in_d[0] * p.in_d[1] * p.in_d[2];
    const long long total = (long long)p.n * channels;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x)
    {
        const float* __restrict__ xc = p.x + idx * plane;
        float sum = 0.0f;
        for (long long i = 0; i < plane; ++i)
            sum += xc[i];
        p.y[idx] = sum / (float)plane;
    }
}

} // namespace tsc

extern "C" __global__ void __launch_bounds__(256) ts_maxpool2d_f32(const ts_conv_params p)
{
    tsc::maxpool2d_f32(p);
}

extern "C" __global__ void __launch_bounds__(256) ts_channel_affine_f32(const ts_conv_params p)
{
    tsc::channel_affine_f32(p);
}

extern "C" __global__ void __launch_bounds__(256) ts_gap_f32(const ts_conv_params p)
{
    tsc::gap_f32(p);
}

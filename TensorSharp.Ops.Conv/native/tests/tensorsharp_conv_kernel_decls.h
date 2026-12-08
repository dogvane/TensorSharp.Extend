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
// The exported kernels of native/kernels/tensorsharp_conv_kernels.cu, as declarations for
// host code that links against the compiled kernels (nvcc -c) instead of including them:
// one translation unit per device-code set keeps cudafe++ well away from its size limits.
#ifndef TENSORSHARP_CONV_KERNEL_DECLS_H
#define TENSORSHARP_CONV_KERNEL_DECLS_H

#include "../kernels/tensorsharp_conv_common.cuh"

struct ts_conv_params;

extern "C" __global__ void ts_conv_igemm_f32_128x128(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_128x64(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_64x128(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_64x64(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_128x128_3d(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_128x64_3d(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_64x128_3d(const ts_conv_params p);
extern "C" __global__ void ts_conv_igemm_f32_64x64_3d(const ts_conv_params p);
extern "C" __global__ void ts_conv_direct_f32_kc8(const ts_conv_params p);
extern "C" __global__ void ts_conv_direct_f32_kc4(const ts_conv_params p);
extern "C" __global__ void ts_conv_direct3d_f32_kc8(const ts_conv_params p);
extern "C" __global__ void ts_conv_direct3d_f32_kc4(const ts_conv_params p);
extern "C" __global__ void ts_conv_im2col_f32_v4(const ts_conv_params p);
extern "C" __global__ void ts_conv_im2col_f32_v1(const ts_conv_params p);
extern "C" __global__ void ts_conv_im2col3d_f32_v4(const ts_conv_params p);
extern "C" __global__ void ts_conv_im2col3d_f32_v1(const ts_conv_params p);
extern "C" __global__ void ts_conv_add_bias_f32(const ts_conv_params p);
extern "C" __global__ void ts_conv_add_bias3d_f32(const ts_conv_params p);
extern "C" __global__ void ts_conv_splitk_reduce_f32(const ts_conv_params p);
extern "C" __global__ void ts_conv_splitk_reduce3d_f32(const ts_conv_params p);
extern "C" __global__ void ts_maxpool2d_f32(const ts_conv_params p);
extern "C" __global__ void ts_channel_affine_f32(const ts_conv_params p);
extern "C" __global__ void ts_gap_f32(const ts_conv_params p);

#endif // TENSORSHARP_CONV_KERNEL_DECLS_H

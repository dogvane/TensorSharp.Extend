// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using TensorSharp.Core;
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Cuda
{
    /// <summary>
    /// The CUDA handlers of the spatial ops (maxpool2d, channel_affine, gap): one kernel each
    /// in the pack's module, launched with a <see cref="ConvKernelParams"/> argument like the
    /// convolutions. Non-contiguous inputs (and gamma/beta) are made contiguous once, matching
    /// the CPU spatial path and ConvOperands.
    /// </summary>
    [OpsClass]
    public sealed unsafe class CudaSpatialOps
    {
        [RegisterOpStorageType(SpatialOps.MaxPool2dOpName, typeof(CudaStorage))]
        public static Tensor MaxPool2d(Tensor result, Tensor input, int kernelH, int kernelW, int strideH, int strideW,
            int padH, int padW)
        {
            ValidateInput(input, maxRank: 4, minRank: 4);
            using Tensor x = Ops.AsContiguous(input);
            int ih = checked((int)x.Sizes[2]), iw = checked((int)x.Sizes[3]);
            int oh = (ih + 2 * padH - kernelH) / strideH + 1, ow = (iw + 2 * padW - kernelW) / strideW + 1;
            if (oh < 1 || ow < 1)
                throw new ArgumentException($"The kernel leaves no output (input {ih}x{iw}, kernel {kernelH}x{kernelW}, stride {strideH}, pad {padH}).");

            ConvKernelParams parameters = BaseParams(x);
            Tensor output = TensorResultBuilder.GetWriteTarget(result, x, true, parameters.n, parameters.c_out, oh, ow);
            parameters.in_d[0] = ih;
            parameters.in_d[1] = iw;
            parameters.out_d[0] = oh;
            parameters.out_d[1] = ow;
            parameters.k_d[0] = kernelH;
            parameters.k_d[1] = kernelW;
            parameters.pad[0] = padH;
            parameters.pad[1] = padW;
            parameters.str[0] = strideH;
            parameters.str[1] = strideW;
            Launch("ts_maxpool2d_f32", x, output, parameters);
            return output;
        }

        [RegisterOpStorageType(SpatialOps.ChannelAffineOpName, typeof(CudaStorage))]
        public static Tensor ChannelAffine(Tensor result, Tensor input, Tensor gammaBeta)
        {
            ValidateInput(input, maxRank: 5, minRank: 3);
            ArgumentNullException.ThrowIfNull(gammaBeta);
            if (gammaBeta.Allocator is not CudaAllocator || !ReferenceEquals(gammaBeta.Allocator, input.Allocator))
                throw new ArgumentException("gamma/beta must come from the input's allocator.", nameof(gammaBeta));
            if (gammaBeta.Sizes[0] != 2 * input.Sizes[1])
                throw new ArgumentException($"gamma/beta are packed as [2C] with C = {input.Sizes[1]}; got {gammaBeta.Sizes[0]} values.", nameof(gammaBeta));

            using Tensor x = Ops.AsContiguous(input);
            using Tensor gb = Ops.AsContiguous(gammaBeta);
            ConvKernelParams parameters = BaseParams(x);
            Tensor output = TensorResultBuilder.GetWriteTarget(result, x, true, x.Sizes);
            parameters.in_d[0] = checked((int)x.Sizes[2]);
            parameters.in_d[1] = x.DimensionCount > 3 ? checked((int)x.Sizes[3]) : 1;
            parameters.in_d[2] = x.DimensionCount > 4 ? checked((int)x.Sizes[4]) : 1;
            Launch("ts_channel_affine_f32", x, output, parameters, gb);
            return output;
        }

        [RegisterOpStorageType(SpatialOps.GlobalAvgPoolOpName, typeof(CudaStorage))]
        public static Tensor GlobalAvgPool(Tensor result, Tensor input)
        {
            ValidateInput(input, maxRank: 5, minRank: 3);
            using Tensor x = Ops.AsContiguous(input);
            ConvKernelParams parameters = BaseParams(x);
            Tensor output = TensorResultBuilder.GetWriteTarget(result, x, true, parameters.n, parameters.c_out);
            parameters.in_d[0] = checked((int)x.Sizes[2]);
            parameters.in_d[1] = x.DimensionCount > 3 ? checked((int)x.Sizes[3]) : 1;
            parameters.in_d[2] = x.DimensionCount > 4 ? checked((int)x.Sizes[4]) : 1;
            Launch("ts_gap_f32", x, output, parameters);
            return output;
        }

        private static ConvKernelParams BaseParams(Tensor input)
        {
            ConvKernelParams parameters = default;
            parameters.x = ((CudaStorage)input.Storage).DevicePtrAtElement(input.StorageOffset);
            parameters.n = checked((int)input.Sizes[0]);
            parameters.g = 1;
            parameters.c_out = checked((int)input.Sizes[1]);
            parameters.spatial = 2;
            parameters.flip = 0;
            parameters.split_k = 1;
            return parameters;
        }

        private static void ValidateInput(Tensor input, int maxRank, int minRank)
        {
            ArgumentNullException.ThrowIfNull(input);
            if (input.Allocator is not CudaAllocator)
                throw new ArgumentException(
                    $"The input lives on {input.Storage.LocationDescription()}; the CUDA op needs a TensorSharp.Cuda.CudaAllocator.", nameof(input));
            if (input.ElementType != DType.Float32 || input.DimensionCount < minRank || input.DimensionCount > maxRank)
                throw new NotSupportedException($"The CUDA spatial ops take Float32 with rank {minRank}..{maxRank}; got {input.ElementType}, "
                    + $"{input.DimensionCount} dimensions.");
        }

        private static void Launch(string kernelName, Tensor input, Tensor output, in ConvKernelParams parameters, Tensor? extra = null)
        {
            CudaAllocator allocator = (CudaAllocator)input.Allocator;
            ConvKernels kernels = ConvKernels.Get(allocator);
            allocator.Context.MakeCurrent();
            IntPtr stream = allocator.Stream.Handle;
            ((CudaStorage)input.Storage).EnsureDeviceCurrent();
            ConvKernelParams launch = parameters;
            launch.y = ((CudaStorage)output.Storage).DevicePtrAtElement(output.StorageOffset);

            // The channel-affine gamma/beta vector rides in the params' bias slot.
            if (extra != null)
            {
                ((CudaStorage)extra.Storage).EnsureDeviceCurrent();
                launch.b = ((CudaStorage)extra.Storage).DevicePtrAtElement(extra.StorageOffset);
            }

            ConvKernels.Launch(kernels[kernelName], ConvKernels.Blocks(output.ElementCount(), 1 << 22), 1, 1, stream, launch);
            ((CudaStorage)output.Storage).MarkDeviceModified();
        }
    }
}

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
    /// The CUDA handlers of the convolution ops (<see cref="CudaStorage"/>): every entry point of
    /// <see cref="ConvOps"/> on a CUDA tensor lands here.
    /// </summary>
    [OpsClass]
    public sealed unsafe class CudaConvOps
    {
        [RegisterOpStorageType(ConvOps.Conv2dOpName, typeof(CudaStorage))]
        public static Tensor Conv2d(Tensor result, Tensor input, Tensor filter, Tensor bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo)
            => Forward(2, result, input, filter, bias, descriptor, algo);

        [RegisterOpStorageType(ConvOps.Conv3dOpName, typeof(CudaStorage))]
        public static Tensor Conv3d(Tensor result, Tensor input, Tensor filter, Tensor bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo)
            => Forward(3, result, input, filter, bias, descriptor, algo);

        /// <summary>
        /// y[n,c,...] = x[n,c,...] + b[c] on CUDA: the GEMM algorithm's bias epilogue kernel
        /// over a plain copy of the input (plane = the product of every dimension after the
        /// channel, so a [N, C] classifier input works the same as [N, C, H, W]).
        /// Non-contiguous inputs are copied once, matching the CPU path and ConvOperands.
        /// </summary>
        [RegisterOpStorageType(ConvOps.AddChannelBiasOpName, typeof(CudaStorage))]
        public static Tensor AddChannelBias(Tensor result, Tensor input, Tensor bias)
        {
            if (input.Allocator is not CudaAllocator allocator)
                throw new ArgumentException(
                    $"The input lives on {input.Storage.LocationDescription()}; the CUDA op needs a TensorSharp.Cuda.CudaAllocator.", nameof(input));
            if (bias.Allocator is not CudaAllocator || !ReferenceEquals(bias.Allocator, allocator))
                throw new ArgumentException("The bias must come from the input's allocator.", nameof(bias));
            if (input.ElementType != DType.Float32 || bias.ElementType != DType.Float32)
                throw new NotSupportedException($"AddChannelBias takes Float32; got {input.ElementType}/{bias.ElementType}.");

            using Tensor contiguousInput = Ops.AsContiguous(input);
            using Tensor contiguousBias = Ops.AsContiguous(bias);

            int n = checked((int)contiguousInput.Sizes[0]);
            int channels = checked((int)contiguousInput.Sizes[1]);
            long plane = 1;
            for (int i = 2; i < contiguousInput.DimensionCount; i++)
                plane *= contiguousInput.Sizes[i];
            if (plane > int.MaxValue)
                throw new NotSupportedException($"The channel plane of {plane} values is too large for the kernel.");

            CudaStorage xs = (CudaStorage)contiguousInput.Storage;
            CudaStorage bs = (CudaStorage)contiguousBias.Storage;
            xs.EnsureDeviceCurrent();
            bs.EnsureDeviceCurrent();

            Tensor output = TensorResultBuilder.GetWriteTarget(result, contiguousInput, true, contiguousInput.Sizes);
            CudaStorage ys = (CudaStorage)output.Storage;
            // The kernel accumulates into y, so it starts from a copy of x.
            Ops.Copy(output, contiguousInput);
            ys.EnsureDeviceCurrent();

            ConvKernels kernels = ConvKernels.Get(allocator);
            allocator.Context.MakeCurrent();
            ConvKernelParams parameters = default;
            parameters.b = bs.DevicePtrAtElement(contiguousBias.StorageOffset);
            parameters.y = ys.DevicePtrAtElement(output.StorageOffset);
            parameters.n = n;
            parameters.g = 1;
            parameters.c_out = channels;
            parameters.spatial = 2;
            parameters.out_d[0] = (int)Math.Max(plane, 1);
            parameters.out_d[1] = 1;
            parameters.split_k = 1;
            ConvKernels.Launch(kernels["ts_conv_add_bias_f32"], ConvKernels.Blocks((long)n * channels * plane, 1 << 22),
                1, 1, allocator.Stream.Handle, parameters);
            ys.MarkDeviceModified();
            return output;
        }

        private static Tensor Forward(int spatialDims, Tensor? result, Tensor input, Tensor filter, Tensor? bias,
            ConvDescriptor descriptor, ConvForwardAlgo algo)
        {
            // The registry matched on the input's storage; the rest must live on the same device.
            if (input.Allocator is not CudaAllocator allocator)
                throw new ArgumentException(
                    $"The input lives on {input.Storage.LocationDescription()}; the CUDA convolution needs a TensorSharp.Cuda.CudaAllocator.",
                    nameof(input));
            if (!ReferenceEquals(filter.Allocator, allocator))
                throw new ArgumentException(
                    $"Every tensor of a convolution must come from the input's allocator; the filter lives on {filter.Storage.LocationDescription()}.",
                    nameof(filter));
            if (result != null && !ReferenceEquals(result.Allocator, allocator))
                throw new ArgumentException(
                    $"Every tensor of a convolution must come from the input's allocator; the output lives on {result.Storage.LocationDescription()}.",
                    nameof(result));
            if (bias != null && !ReferenceEquals(bias.Allocator, allocator))
                throw new ArgumentException(
                    $"Every tensor of a convolution must come from the input's allocator; the bias lives on {bias.Storage.LocationDescription()}.",
                    nameof(bias));
            return ConvAlgorithms.Forward(allocator, spatialDims, result, input, filter, bias, descriptor, algo);
        }
    }
}

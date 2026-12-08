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
using System.Threading.Tasks;
using TensorSharp.Core;
using TensorSharp.Cpu;

namespace TensorSharp.Conv
{
    /// <summary>The CPU handlers of the spatial ops (maxpool2d, channel_affine, gap).</summary>
    [OpsClass]
    public sealed class CpuSpatialOps
    {
        [RegisterOpStorageType(SpatialOps.MaxPool2dOpName, typeof(CpuStorage))]
        public static Tensor MaxPool2d(Tensor result, Tensor input, int kernelH, int kernelW, int strideH, int strideW,
            int padH, int padW)
            => SpatialCpu.MaxPool2d(result, input, kernelH, kernelW, strideH, strideW, padH, padW);

        [RegisterOpStorageType(SpatialOps.ChannelAffineOpName, typeof(CpuStorage))]
        public static Tensor ChannelAffine(Tensor result, Tensor input, Tensor gammaBeta)
            => SpatialCpu.ChannelAffine(result, input, gammaBeta);

        [RegisterOpStorageType(SpatialOps.GlobalAvgPoolOpName, typeof(CpuStorage))]
        public static Tensor GlobalAvgPool(Tensor result, Tensor input)
            => SpatialCpu.GlobalAvgPool(result, input);
    }

    internal static unsafe class SpatialCpu
    {
        public static Tensor MaxPool2d(Tensor? result, Tensor input, int kernelH, int kernelW, int strideH, int strideW,
            int padH, int padW)
        {
            Validate(input.DimensionCount == 4, "MaxPool2d takes [N, C, H, W].", nameof(input));
            using Tensor contiguous = Ops.AsContiguous(input);
            int n = checked((int)contiguous.Sizes[0]), c = checked((int)contiguous.Sizes[1]);
            int ih = checked((int)contiguous.Sizes[2]), iw = checked((int)contiguous.Sizes[3]);
            int oh = (ih + 2 * padH - kernelH) / strideH + 1, ow = (iw + 2 * padW - kernelW) / strideW + 1;
            Validate(oh >= 1 && ow >= 1, $"The kernel leaves no output (input {ih}x{iw}, kernel {kernelH}x{kernelW}, stride {strideH}, pad {padH}).", nameof(input));
            Tensor output = TensorResultBuilder.GetWriteTarget(result, contiguous, true, n, c, oh, ow);
            Validate(output.ElementType == DType.Float32, "MaxPool2d is implemented for Float32.", nameof(input));

            float* x = (float*)((CpuStorage)contiguous.Storage).buffer + contiguous.StorageOffset;
            float* y = (float*)((CpuStorage)output.Storage).buffer + output.StorageOffset;
            long inPlane = (long)ih * iw;
            Parallel.For(0, (long)n * c * oh, slice =>
            {
                int oy = (int)(slice % oh);
                int nc = (int)(slice / oh);
                float* xb = x + (long)nc * inPlane;
                // slice = (nc * oh + oy): this row's output values sit at slice * ow .. + ow.
                float* yrow = y + slice * ow;
                for (int owi = 0; owi < ow; owi++)
                {
                    float acc = float.NegativeInfinity;
                    for (int t = 0; t < kernelH * kernelW; t++)
                    {
                        int ty = t / kernelW, tx = t - ty * kernelW;
                        int iy = oy * strideH + ty - padH, ix = owi * strideW + tx - padW;
                        if ((uint)iy < (uint)ih && (uint)ix < (uint)iw)
                            acc = MathF.Max(acc, xb[(long)iy * iw + ix]);
                    }
                    yrow[owi] = acc;
                }
            });
            return output;
        }

        public static Tensor ChannelAffine(Tensor? result, Tensor input, Tensor gammaBeta)
        {
            Validate(input.ElementType == DType.Float32 && gammaBeta.ElementType == DType.Float32,
                "ChannelAffine is implemented for Float32.", nameof(input));
            using Tensor contiguous = Ops.AsContiguous(input);
            using Tensor contiguousGammaBeta = Ops.AsContiguous(gammaBeta);
            int channels = checked((int)(contiguousGammaBeta.Sizes[0] / 2));
            Validate(contiguous.Sizes[1] == channels, $"The input has {contiguous.Sizes[1]} channels; gamma/beta describe {channels}.", nameof(input));
            Tensor output = TensorResultBuilder.GetWriteTarget(result, contiguous, true, contiguous.Sizes);
            float* x = (float*)((CpuStorage)contiguous.Storage).buffer + contiguous.StorageOffset;
            float* y = (float*)((CpuStorage)output.Storage).buffer + output.StorageOffset;
            float* g = (float*)((CpuStorage)contiguousGammaBeta.Storage).buffer + contiguousGammaBeta.StorageOffset;
            long plane = 1;
            for (int i = 2; i < contiguous.DimensionCount; i++)
                plane *= contiguous.Sizes[i];
            Parallel.For(0, (long)contiguous.Sizes[0] * channels, slice =>
            {
                int c = (int)(slice % channels);
                float gamma = g[c], beta = g[channels + c];
                float* xb = x + slice * plane, yb = y + slice * plane;
                for (long i = 0; i < plane; i++)
                    yb[i] = gamma * xb[i] + beta;
            });
            return output;
        }

        public static Tensor GlobalAvgPool(Tensor? result, Tensor input)
        {
            Validate(input.DimensionCount >= 2, "GlobalAvgPool reduces every dimension after the channel.", nameof(input));
            if (input.ElementType != DType.Float32)
                throw new NotSupportedException($"GlobalAvgPool is implemented for Float32; got {input.ElementType}.");
            using Tensor contiguous = Ops.AsContiguous(input);
            int n = checked((int)contiguous.Sizes[0]), channels = checked((int)contiguous.Sizes[1]);
            Tensor output = TensorResultBuilder.GetWriteTarget(result, contiguous, true, n, channels);
            float* x = (float*)((CpuStorage)contiguous.Storage).buffer + contiguous.StorageOffset;
            float* y = (float*)((CpuStorage)output.Storage).buffer + output.StorageOffset;
            long plane = 1;
            for (int i = 2; i < contiguous.DimensionCount; i++)
                plane *= contiguous.Sizes[i];
            Parallel.For(0, (long)n * channels, slice =>
            {
                float* xb = x + slice * plane;
                double sum = 0;
                for (long i = 0; i < plane; i++)
                    sum += xb[i];
                y[slice] = (float)(sum / plane);
            });
            return output;
        }

        private static void Validate(bool condition, string message, string parameter)
        {
            if (!condition)
                throw new ArgumentException(message, parameter);
        }
    }
}

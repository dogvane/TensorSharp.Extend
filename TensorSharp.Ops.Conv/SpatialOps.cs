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

namespace TensorSharp.Conv
{
    /// <summary>
    /// The ops a ConvNet needs around its convolutions, registered like <see cref="ConvOps"/>:
    /// torch's <c>MaxPool2d</c>, the per-channel affine a BatchNorm folds to in inference
    /// (<c>y[n,c,p] = gamma[c] * x[n,c,p] + beta[c]</c>) and AdaptiveAvgPool2d(1). Every entry
    /// point registers on first use and dispatches by storage type (CPU and CUDA).
    /// </summary>
    public static class SpatialOps
    {
        public const string MaxPool2dOpName = "maxpool2d";
        public const string ChannelAffineOpName = "channel_affine";
        public const string GlobalAvgPoolOpName = "gap";

        private static int registered;

        /// <summary>Register this pack's spatial ops (also done by <see cref="ConvOps.Register"/>).</summary>
        public static void Register()
        {
            if (System.Threading.Interlocked.Exchange(ref registered, 1) != 0)
                return;
            OpRegistry.RegisterAssembly(typeof(SpatialOps).Assembly);
        }

        /// <summary>
        /// torch's <c>MaxPool2d</c> over the last two dimensions of [N, C, H, W]: each output
        /// value is the largest in-range tap of a kernel x kernel window; padded taps count as
        /// -infinity (they never win). Output [N, C, (H + 2p - k)/s + 1, ...].
        /// </summary>
        public static Tensor MaxPool2d(Tensor input, int kernel, int stride = 1, int padding = 0)
            => MaxPool2d(null, input, kernel, kernel, stride, stride, padding, padding);

        /// <summary>MaxPool2d with its own kernel, stride and padding per axis (H, W).</summary>
        public static Tensor MaxPool2d(Tensor? result, Tensor input, int kernelH, int kernelW, int strideH, int strideW,
            int padH, int padW)
        {
            Register();
            if (kernelH <= 0 || kernelW <= 0)
                throw new ArgumentOutOfRangeException(nameof(kernelH), $"MaxPool2d kernel must be positive; got {kernelH}x{kernelW}.");
            if (strideH <= 0 || strideW <= 0)
                throw new ArgumentOutOfRangeException(nameof(strideH), $"MaxPool2d stride must be positive; got {strideH}x{strideW}.");
            if (padH < 0 || padW < 0)
                throw new ArgumentOutOfRangeException(nameof(padH), $"MaxPool2d padding must be non-negative; got {padH}x{padW}.");
            return (Tensor)OpRegistry.Invoke(MaxPool2dOpName, result, input, kernelH, kernelW, strideH, strideW, padH, padW)!;
        }

        /// <summary>
        /// A per-channel affine: <c>y[n,c,...] = gamma[c] * x[n,c,...] + beta[c]</c> — a BatchNorm
        /// in inference mode after folding (<c>gamma = w / sqrt(var + eps)</c>,
        /// <c>beta = b - mean * gamma</c>), but any per-channel scale and shift.
        /// </summary>
        public static Tensor ChannelAffine(Tensor input, Tensor gamma, Tensor beta)
        {
            Register();
            if (gamma.DimensionCount != 1 || beta.DimensionCount != 1 || gamma.Sizes[0] != beta.Sizes[0])
                throw new ArgumentException($"gamma and beta are one value per channel of the same length; got {gamma} and {beta}.");
            using Tensor packed = new Tensor(input.Allocator, DType.Float32, gamma.Sizes[0] + beta.Sizes[0]);
            Ops.Concat(packed, 0, gamma, beta);
            packed.EnsureDeviceCurrent();
            // Borrow packed for the invoke only; do not CopyRef — the handler does not take ownership.
            return ChannelAffinePacked(input, packed);
        }

        /// <summary>
        /// The affine of <see cref="ChannelAffine"/> with gamma and beta already packed as one
        /// [2C] vector (gamma first, beta second) — what a folded BatchNorm keeps around.
        /// </summary>
        public static Tensor ChannelAffinePacked(Tensor input, Tensor gammaBeta)
        {
            Register();
            if (gammaBeta.DimensionCount != 1 || gammaBeta.Sizes[0] % 2 != 0)
                throw new ArgumentException($"gamma/beta are packed as one [2C] vector; got {gammaBeta}.");
            return (Tensor)OpRegistry.Invoke(ChannelAffineOpName, null, input, gammaBeta)!;
        }

        /// <summary>AdaptiveAvgPool2d(1): the mean of each channel plane. [N, C, ...] to [N, C].</summary>
        public static Tensor GlobalAvgPool(Tensor? result, Tensor input)
        {
            Register();
            return (Tensor)OpRegistry.Invoke(GlobalAvgPoolOpName, result, input)!;
        }
    }
}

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
    /// Forward convolution as TensorSharp ops. The ops are registered from this assembly
    /// (<c>OpRegistry.RegisterAssembly</c>) under <see cref="Conv2dOpName"/> and
    /// <see cref="Conv3dOpName"/> with one handler per storage type, like TensorSharp's own
    /// ops: Float32 on the CPU (<see cref="CpuStorage"/>) and on CUDA
    /// (<c>TensorSharp.Cuda.CudaStorage</c>). Nothing in TensorSharp.Core or the CUDA backend
    /// names them; <see cref="Register"/> puts them in the registry.
    /// <para>
    /// The registered signature, for <c>OpRegistry.Invoke</c>:
    /// <c>Tensor conv2d(Tensor result, Tensor input, Tensor filter, Tensor bias, ConvDescriptor descriptor, ConvForwardAlgo algo)</c>
    /// with a null <c>result</c> (allocate) or <c>bias</c> (none). The entry points here call it.
    /// </para>
    /// </summary>
    public static class ConvOps
    {
        public const string Conv2dOpName = "conv2d";
        public const string Conv3dOpName = "conv3d";
        public const string AddChannelBiasOpName = "add_channel_bias";

        private static int registered;

        /// <summary>
        /// Register this assembly's ops in TensorSharp's op registry: the injection. Idempotent,
        /// and done by every entry point of this class on first use, so calling it is only
        /// needed to register ahead of the first call (or to call the ops through
        /// <c>OpRegistry.Invoke</c> yourself).
        /// </summary>
        public static void Register()
        {
            if (System.Threading.Interlocked.Exchange(ref registered, 1) != 0)
                return;
            OpRegistry.RegisterAssembly(typeof(ConvOps).Assembly);
        }

        /// <summary>True once <see cref="Register"/> ran.</summary>
        public static bool IsRegistered => System.Threading.Volatile.Read(ref registered) != 0;

        // ------------------------------------------------------------------ PyTorch-like entry points

        /// <summary>
        /// A 2-D cross-correlation (PyTorch's <c>conv2d</c>): <paramref name="input"/> [N, C, H, W],
        /// <paramref name="filter"/> [K, C/g, KH, KW], <paramref name="bias"/> [K] or null, output [N, K, OH, OW].
        /// Padded symmetrically, the same stride and dilation on both axes.
        /// </summary>
        public static Tensor Conv2d(Tensor input, Tensor filter, Tensor? bias = null, int stride = 1, int padding = 0,
            int dilation = 1, int groups = 1)
            => Conv2d(input, filter, bias,
                ConvDescriptor.Conv2d(padding, stride, dilation).WithGroupCount(groups), ConvForwardAlgo.Default);

        /// <summary>
        /// A 2-D cross-correlation with its own stride, padding and dilation per axis.
        /// </summary>
        public static Tensor Conv2d(Tensor input, Tensor filter, Tensor? bias, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups = 1)
            => Conv2d(input, filter, bias,
                ConvDescriptor.Conv2d(padH, padW, strideH, strideW, dilationH, dilationW).WithGroupCount(groups),
                ConvForwardAlgo.Default);

        /// <summary>
        /// A 3-D cross-correlation (PyTorch's <c>conv3d</c>): <paramref name="input"/> [N, C, D, H, W],
        /// <paramref name="filter"/> [K, C/g, KT, KH, KW], output [N, K, OT, OH, OW].
        /// </summary>
        public static Tensor Conv3d(Tensor input, Tensor filter, Tensor? bias = null, int stride = 1, int padding = 0,
            int dilation = 1, int groups = 1)
            => Conv3d(input, filter, bias,
                ConvDescriptor.Conv3d(padding, stride, dilation).WithGroupCount(groups), ConvForwardAlgo.Default);

        /// <summary>
        /// A 3-D cross-correlation with its own stride, padding and dilation per axis, (D, H, W).
        /// </summary>
        public static Tensor Conv3d(Tensor input, Tensor filter, Tensor? bias, int strideD, int strideH, int strideW,
            int padD, int padH, int padW, int dilationD, int dilationH, int dilationW, int groups = 1)
            => Conv3d(input, filter, bias,
                ConvDescriptor.Conv3d(padD, padH, padW, strideD, strideH, strideW, dilationD, dilationH, dilationW)
                    .WithGroupCount(groups),
                ConvForwardAlgo.Default);

        // ------------------------------------------------------------------ cuDNN-like entry points

        /// <summary>
        /// A 2-D convolution (cuDNN's <c>cudnnConvolutionForward</c>) under a full descriptor
        /// (mode, groups, asymmetric padding, math type) and algorithm, into a new tensor.
        /// </summary>
        public static Tensor Conv2d(Tensor input, Tensor filter, Tensor? bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo = ConvForwardAlgo.Default)
            => Conv2d(null, input, filter, bias, descriptor, algo);

        /// <summary>
        /// A 2-D convolution into <paramref name="result"/> when it is given (it must be contiguous
        /// with the output sizes), else into a new tensor.
        /// </summary>
        public static Tensor Conv2d(Tensor? result, Tensor input, Tensor filter, Tensor? bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo = ConvForwardAlgo.Default)
        {
            Register();
            return (Tensor)OpRegistry.Invoke(Conv2dOpName, result, input, filter, bias, descriptor, algo)!;
        }

        /// <summary>
        /// A 3-D convolution (cuDNN's <c>cudnnConvolutionForward</c> with an Nd descriptor) under a
        /// full descriptor and algorithm, into a new tensor.
        /// </summary>
        public static Tensor Conv3d(Tensor input, Tensor filter, Tensor? bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo = ConvForwardAlgo.Default)
            => Conv3d(null, input, filter, bias, descriptor, algo);

        /// <summary>
        /// A 3-D convolution into <paramref name="result"/> when it is given, else into a new tensor.
        /// </summary>
        public static Tensor Conv3d(Tensor? result, Tensor input, Tensor filter, Tensor? bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo = ConvForwardAlgo.Default)
        {
            Register();
            return (Tensor)OpRegistry.Invoke(Conv3dOpName, result, input, filter, bias, descriptor, algo)!;
        }

        /// <summary>
        /// Add one bias value per channel: y[n,c,...] = x[n,c,...] + b[c]. This is the
        /// epilogue the GEMM convolution uses for its bias; it is exposed because a plain
        /// broadcast Ops.Add of a [C] bias onto [N, C, ...] has no CUDA kernel and falls
        /// through to the element-by-element CPU path (what a classifier's logits + bias
        /// needs).
        /// </summary>
        public static Tensor AddChannelBias(Tensor input, Tensor bias)
        {
            Register();
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(bias);
            if (input.DimensionCount < 2 || bias.DimensionCount != 1 || bias.Sizes[0] != input.Sizes[1])
                throw new ArgumentException($"AddChannelBias takes [N, C, ...] and a bias [C]; got {input} and {bias}.");
            if (input.ElementType != DType.Float32 || bias.ElementType != DType.Float32)
                throw new NotSupportedException($"AddChannelBias is implemented for Float32; got {input.ElementType} and {bias.ElementType}.");
            return (Tensor)OpRegistry.Invoke(AddChannelBiasOpName, null, input, bias)!;
        }

        // ------------------------------------------------------------------ planning (cuDNN's algorithm queries)

        /// <summary>
        /// The algorithms this implementation can run for one convolution, best first: cuDNN's
        /// <c>cudnnGetConvolutionForwardAlgorithm_v7</c> (a heuristic; nothing is measured). Under
        /// <see cref="ConvAlgoPreference.PreferWorkspace"/> the first entry is what
        /// <see cref="ConvForwardAlgo.Default"/> runs. Under
        /// <see cref="ConvAlgoPreference.NoWorkspace"/> the first entry is the best zero-workspace
        /// algorithm: <see cref="ConvForwardAlgo.ImplicitGemm"/> (split_k=1, no scratch) preferred
        /// over <see cref="ConvForwardAlgo.Direct"/>; Gemm's im2col scratch stays unsupported.
        /// Default at runtime may still allocate workspace under PreferWorkspace.
        /// </summary>
        public static ConvAlgoPerf[] GetConvolutionForwardAlgorithm(Tensor input, Tensor filter, Tensor output,
            Tensor? bias, ConvDescriptor descriptor, ConvAlgoPreference preference = ConvAlgoPreference.PreferWorkspace)
        {
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(filter);
            ArgumentNullException.ThrowIfNull(output);
            ConvProblem problem = ConvProblem.From(descriptor, input.Sizes, filter.Sizes,
                RequireMatchingOutputDims(descriptor, input, filter, output));
            return ConvPlanning.GetForwardAlgorithms(input.Allocator, problem, descriptor.MathType, preference);
        }

        /// <summary>
        /// The scratch memory one algorithm allocates for one convolution, in bytes (cuDNN's
        /// <c>cudnnGetConvolutionForwardWorkspaceSize</c>). Unlike cuDNN the caller does not
        /// provide it: the op allocates it from the input's allocator for the duration of the call.
        /// </summary>
        public static long GetConvolutionForwardWorkspaceSize(Tensor input, Tensor filter, Tensor output,
            Tensor? bias, ConvDescriptor descriptor, ConvForwardAlgo algo)
        {
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(filter);
            ArgumentNullException.ThrowIfNull(output);
            ConvProblem problem = ConvProblem.From(descriptor, input.Sizes, filter.Sizes,
                RequireMatchingOutputDims(descriptor, input, filter, output));
            return ConvPlanning.GetForwardWorkspaceSize(input.Allocator, problem, algo, descriptor.MathType);
        }

        private static long[] RequireMatchingOutputDims(ConvDescriptor descriptor, Tensor input, Tensor filter, Tensor output)
        {
            long[] expected = descriptor.GetOutputDims(input.Sizes, filter.Sizes);
            if (output.DimensionCount != expected.Length)
                throw new ArgumentException($"The output has {output.DimensionCount} dimensions; the convolution produces "
                    + $"[{TensorDimensionHelpers.FormatDimensions(expected, ", ")}].", nameof(output));
            for (int i = 0; i < expected.Length; i++)
            {
                if (output.Sizes[i] != expected[i])
                    throw new ArgumentException($"The output sizes [{TensorDimensionHelpers.FormatDimensions(output.Sizes, ", ")}] "
                        + $"do not match the convolution's [{TensorDimensionHelpers.FormatDimensions(expected, ", ")}].", nameof(output));
            }
            return expected;
        }
    }
}

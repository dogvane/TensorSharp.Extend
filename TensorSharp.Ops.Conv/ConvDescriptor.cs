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
    /// A convolution's geometry and arithmetic: what cuDNN keeps in a
    /// <c>cudnnConvolutionDescriptor_t</c> (<c>cudnnSetConvolutionNdDescriptor</c>,
    /// <c>cudnnSetConvolutionGroupCount</c>, <c>cudnnSetConvolutionMathType</c>, and the
    /// graph API's post-paddings and padding mode).
    /// <para>
    /// Immutable: change one field with a <c>With*</c> method (returns a new descriptor). The
    /// per-dimension arrays (<see cref="Pad"/>, <see cref="Stride"/>, <see cref="Dilation"/>)
    /// are ordered like cuDNN's <c>padA</c>, <c>filterStrideA</c> and <c>dilationA</c>: slowest
    /// varying first, so (D, H, W) for a 3-D convolution and (H, W) for a 2-D one. Input is
    /// NCHW / NCDHW, the filter OIHW / OIDHW, the output NCHW / NCDHW, all row-major.
    /// </para>
    /// </summary>
    public sealed class ConvDescriptor
    {
        private readonly int[] pad;
        private readonly int[] postPad;
        private readonly int[] stride;
        private readonly int[] dilation;

        private ConvDescriptor(ReadOnlySpan<int> pad, ReadOnlySpan<int> postPad, ReadOnlySpan<int> stride,
            ReadOnlySpan<int> dilation, ConvMode mode, DType computeType = DType.Float32, int groupCount = 1,
            ConvMathType mathType = ConvMathType.Default, ConvPaddingMode paddingMode = ConvPaddingMode.Zero)
        {
            if (pad.Length < 2 || pad.Length > 3)
                throw new ArgumentException($"A convolution has 2 or 3 spatial dimensions, not {pad.Length}.", nameof(pad));
            if (postPad.Length != pad.Length || stride.Length != pad.Length || dilation.Length != pad.Length)
                throw new ArgumentException("pad, postPad, stride and dilation must have one entry per spatial dimension.");
            if (groupCount <= 0)
                throw new ArgumentOutOfRangeException(nameof(groupCount), "The group count must be positive.");
            SpatialDimCount = pad.Length;

            this.pad = pad.ToArray();
            this.postPad = postPad.ToArray();
            this.stride = stride.ToArray();
            this.dilation = dilation.ToArray();
            Mode = mode;
            ComputeType = computeType;
            GroupCount = groupCount;
            MathType = mathType;
            PaddingMode = paddingMode;

            for (int i = 0; i < SpatialDimCount; i++)
            {
                string dim = SpatialDimCount == 2 ? (i == 0 ? "height" : "width") : (i == 0 ? "depth" : i == 1 ? "height" : "width");
                if (this.pad[i] < 0 || this.postPad[i] < 0)
                    throw new ArgumentOutOfRangeException(nameof(pad), $"The padding of the {dim} is negative.");
                if (this.stride[i] <= 0)
                    throw new ArgumentOutOfRangeException(nameof(stride), $"The stride of the {dim} must be positive.");
                if (this.dilation[i] <= 0)
                    throw new ArgumentOutOfRangeException(nameof(dilation), $"The dilation of the {dim} must be positive.");
            }
        }

        /// <summary>The number of spatial dimensions: 2 or 3.</summary>
        public int SpatialDimCount { get; }

        /// <summary>Zero padding before the input, per spatial dimension, slowest first.</summary>
        public ReadOnlySpan<int> Pad => pad;

        /// <summary>Zero padding after the input, per spatial dimension, slowest first. Equal to
        /// <see cref="Pad"/> unless <see cref="WithPostPadding"/> said otherwise (cuDNN's legacy
        /// API pads symmetrically; its graph API takes the two sides apart).</summary>
        public ReadOnlySpan<int> PostPad => postPad;

        /// <summary>The filter stride, per spatial dimension, slowest first.</summary>
        public ReadOnlySpan<int> Stride => stride;

        /// <summary>The filter dilation, per spatial dimension, slowest first.</summary>
        public ReadOnlySpan<int> Dilation => dilation;

        /// <summary>Whether the filter is mirrored. Defaults to <see cref="ConvMode.CrossCorrelation"/>,
        /// the convolution of PyTorch and ONNX; cuDNN's own descriptor default is the mirrored
        /// <see cref="ConvMode.Convolution"/>.</summary>
        public ConvMode Mode { get; }

        /// <summary>The type the products and sums are accumulated in (cuDNN's computeType).
        /// Float32: the only type this implementation runs.</summary>
        public DType ComputeType { get; }

        /// <summary>The number of groups: the input channels and the output channels are split
        /// that many ways, and each output group sees one input group (cuDNN's group count).
        /// Depthwise convolution is <c>C</c> groups over <c>C</c> channels.</summary>
        public int GroupCount { get; }

        /// <summary>The arithmetic allowed (cuDNN's math type). It applies to the
        /// <see cref="ConvForwardAlgo.Gemm"/> algorithm, whose cuBLAS half-precision tensor-op
        /// path is <see cref="ConvMathType.TensorOpAllowConversion"/>; the implicit GEMM and the
        /// direct kernel always accumulate exactly in F32.</summary>
        public ConvMathType MathType { get; }

        /// <summary>What an out-of-range filter tap reads. <see cref="ConvPaddingMode.Zero"/> is
        /// the only mode this implementation has.</summary>
        public ConvPaddingMode PaddingMode { get; }

        /// <summary>A 2-D convolution (NCHW input, OIHW filter) with one stride, padding and dilation for both axes.</summary>
        public static ConvDescriptor Conv2d(int padding, int stride = 1, int dilation = 1, ConvMode mode = ConvMode.CrossCorrelation)
            => Conv2d(padding, padding, stride, stride, dilation, dilation, mode);

        /// <summary>A 2-D convolution (NCHW input, OIHW filter).</summary>
        public static ConvDescriptor Conv2d(int padH, int padW, int strideH, int strideW, int dilationH, int dilationW,
            ConvMode mode = ConvMode.CrossCorrelation)
            => new ConvDescriptor(new[] { padH, padW }, new[] { padH, padW }, new[] { strideH, strideW },
                new[] { dilationH, dilationW }, mode);

        /// <summary>A 3-D convolution (NCDHW input, OIDHW filter) with one stride, padding and dilation for every axis.</summary>
        public static ConvDescriptor Conv3d(int padding, int stride = 1, int dilation = 1, ConvMode mode = ConvMode.CrossCorrelation)
            => Conv3d(padding, padding, padding, stride, stride, stride, dilation, dilation, dilation, mode);

        /// <summary>A 3-D convolution (NCDHW input, OIDHW filter). The arrays are (D, H, W).</summary>
        public static ConvDescriptor Conv3d(int padD, int padH, int padW, int strideD, int strideH, int strideW,
            int dilationD, int dilationH, int dilationW, ConvMode mode = ConvMode.CrossCorrelation)
            => new ConvDescriptor(new[] { padD, padH, padW }, new[] { padD, padH, padW },
                new[] { strideD, strideH, strideW }, new[] { dilationD, dilationH, dilationW }, mode);

        /// <summary>
        /// A convolution of 2 or 3 spatial dimensions from cuDNN-ordered arrays (slowest first),
        /// padded symmetrically.
        /// </summary>
        public static ConvDescriptor Create(ReadOnlySpan<int> pad, ReadOnlySpan<int> stride, ReadOnlySpan<int> dilation,
            ConvMode mode = ConvMode.CrossCorrelation)
            => new ConvDescriptor(pad, pad, stride, dilation, mode);

        /// <summary>
        /// A descriptor of the same convolution padded differently on the two sides of the
        /// input (cuDNN's graph API: pre- and post-paddings). A causal 3-D convolution pads
        /// (2, 1, 1) before and (0, 0, 0) after. Returns a new descriptor; this one is unchanged.
        /// </summary>
        public ConvDescriptor WithPostPadding(ReadOnlySpan<int> postPadding)
        {
            if (postPadding.Length != SpatialDimCount)
                throw new ArgumentException($"postPadding needs {SpatialDimCount} entries, one per spatial dimension.", nameof(postPadding));
            int[] next = new int[SpatialDimCount];
            for (int i = 0; i < SpatialDimCount; i++)
            {
                if (postPadding[i] < 0)
                    throw new ArgumentOutOfRangeException(nameof(postPadding), "The post-padding is negative.");
                next[i] = postPadding[i];
            }
            return new ConvDescriptor(pad, next, stride, dilation, Mode, ComputeType, GroupCount, MathType, PaddingMode);
        }

        /// <summary>A descriptor of the same convolution with another group count. Returns a new descriptor; this one is unchanged.</summary>
        public ConvDescriptor WithGroupCount(int groupCount)
        {
            if (groupCount <= 0)
                throw new ArgumentOutOfRangeException(nameof(groupCount), "The group count must be positive.");
            return new ConvDescriptor(pad, postPad, stride, dilation, Mode, ComputeType, groupCount, MathType, PaddingMode);
        }

        /// <summary>A descriptor of the same convolution with another math type. Returns a new descriptor; this one is unchanged.</summary>
        public ConvDescriptor WithMathType(ConvMathType mathType)
            => new ConvDescriptor(pad, postPad, stride, dilation, Mode, ComputeType, GroupCount, mathType, PaddingMode);

        /// <summary>A descriptor of the same convolution with another filter mode. Returns a new descriptor; this one is unchanged.</summary>
        public ConvDescriptor WithMode(ConvMode mode)
            => new ConvDescriptor(pad, postPad, stride, dilation, mode, ComputeType, GroupCount, MathType, PaddingMode);

        /// <summary>A descriptor of the same convolution with another compute type. Returns a new descriptor; this one is unchanged.</summary>
        public ConvDescriptor WithComputeType(DType computeType)
            => new ConvDescriptor(pad, postPad, stride, dilation, Mode, computeType, GroupCount, MathType, PaddingMode);

        /// <summary>A descriptor of the same convolution with another padding mode. Returns a new descriptor; this one is unchanged.</summary>
        public ConvDescriptor WithPaddingMode(ConvPaddingMode paddingMode)
            => new ConvDescriptor(pad, postPad, stride, dilation, Mode, ComputeType, GroupCount, MathType, paddingMode);

        /// <summary>An independent descriptor of the same convolution.</summary>
        public ConvDescriptor Clone()
            => new ConvDescriptor(pad, postPad, stride, dilation, Mode, ComputeType, GroupCount, MathType, PaddingMode);

        /// <summary>
        /// The output sizes of the forward convolution of <paramref name="filterDims"/> over
        /// <paramref name="inputDims"/> (cuDNN's <c>cudnnGetConvolutionNdForwardOutputDim</c>):
        /// [N, K, ...spatial].
        /// </summary>
        public long[] GetOutputDims(ReadOnlySpan<long> inputDims, ReadOnlySpan<long> filterDims)
        {
            ValidateShapes(inputDims, filterDims);
            long[] output = new long[inputDims.Length];
            output[0] = inputDims[0];
            output[1] = filterDims[0];
            for (int i = 0; i < SpatialDimCount; i++)
            {
                long window = dilation[i] * (filterDims[i + 2] - 1) + 1;
                long padded = inputDims[i + 2] + pad[i] + postPad[i];
                output[i + 2] = (padded - window) / stride[i] + 1;
            }
            return output;
        }

        /// <summary>
        /// The checks cuDNN answers CUDNN_STATUS_BAD_PARAM to: the input and filter are
        /// [N, C, spatial] and [K, C/g, spatial] with the descriptor's rank, and every output
        /// size is positive. Throws <see cref="ArgumentException"/> otherwise.
        /// </summary>
        public void ValidateShapes(ReadOnlySpan<long> inputDims, ReadOnlySpan<long> filterDims)
        {
            if (GroupCount <= 0)
                throw new ArgumentException($"The group count is {GroupCount}; it must be positive.", nameof(GroupCount));
            if (inputDims.Length != SpatialDimCount + 2 || filterDims.Length != SpatialDimCount + 2)
                throw new ArgumentException($"A {SpatialDimCount}-D convolution takes [N, C, ...] input and [K, C/g, ...] filter, "
                    + $"i.e. {SpatialDimCount + 2} dimensions each; got [{TensorDimensionHelpers.FormatDimensions(inputDims, ", ")}] and "
                    + $"[{TensorDimensionHelpers.FormatDimensions(filterDims, ", ")}].");
            if (filterDims[1] <= 0 || inputDims[1] != filterDims[1] * GroupCount)
                throw new ArgumentException($"The filter has {filterDims[1]} input channel(s) per group and there are {GroupCount} group(s), "
                    + $"so the input needs {filterDims[1] * GroupCount} channels; it has {inputDims[1]}.", nameof(inputDims));
            if (filterDims[0] % GroupCount != 0)
                throw new ArgumentException($"The {filterDims[0]} output channels do not split into {GroupCount} group(s).", nameof(filterDims));
            if (ComputeType != DType.Float32)
                throw new NotSupportedException($"Convolution compute type {ComputeType} is not supported; it is Float32.");
            if (PaddingMode != ConvPaddingMode.Zero)
                throw new NotSupportedException($"Convolution padding mode {PaddingMode} is not supported; it is {ConvPaddingMode.Zero}.");

            for (int i = 0; i < SpatialDimCount; i++)
            {
                long window = dilation[i] * (filterDims[i + 2] - 1) + 1;
                long padded = inputDims[i + 2] + pad[i] + postPad[i];
                // Require a full window to fit: C# truncating division of a negative
                // (padded - window) can still yield a positive output size (e.g. 3 vs 4, stride 2).
                long output = padded < window ? 0 : (padded - window) / stride[i] + 1;
                if (filterDims[i + 2] <= 0 || inputDims[i + 2] <= 0 || padded < window || output <= 0)
                    throw new ArgumentException($"Spatial dimension {i}: a {filterDims[i + 2]}-wide filter (dilation {dilation[i]}) over "
                        + $"{inputDims[i + 2]} values padded by {pad[i]} and {postPad[i]} leaves no output.", nameof(inputDims));
            }
        }

        /// <summary>The op's spatial sizes as the kernels take them: three entries, slowest first, 1 past the rank.</summary>
        internal void FillSpatial(int[] input, int[] filter, int[] output, int[] padOut, int[] strideOut, int[] dilationOut,
            ReadOnlySpan<long> inputDims, ReadOnlySpan<long> filterDims, ReadOnlySpan<long> outputDims)
        {
            for (int i = 0; i < 3; i++)
            {
                input[i] = i < SpatialDimCount ? checked((int)inputDims[i + 2]) : 1;
                filter[i] = i < SpatialDimCount ? checked((int)filterDims[i + 2]) : 1;
                output[i] = i < SpatialDimCount ? checked((int)outputDims[i + 2]) : 1;
                padOut[i] = i < SpatialDimCount ? pad[i] : 0;
                strideOut[i] = i < SpatialDimCount ? stride[i] : 1;
                dilationOut[i] = i < SpatialDimCount ? dilation[i] : 1;
            }
        }

        public override string ToString()
        {
            string spatial = SpatialDimCount == 2 ? "2d" : "3d";
            return $"{spatial} pad=[{string.Join(", ", pad)}] stride=[{string.Join(", ", stride)}] dilation=[{string.Join(", ", dilation)}] "
                + $"groups={GroupCount} {Mode} {MathType}";
        }
    }
}

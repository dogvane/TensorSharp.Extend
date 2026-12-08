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

namespace TensorSharp.Conv
{
    /// <summary>
    /// The tensors of one forward convolution after the checks every backend shares (the
    /// ones cuDNN answers CUDNN_STATUS_BAD_PARAM to), made contiguous where the kernels need
    /// it: a strided input or filter is copied. <see cref="Input"/>, <see cref="Filter"/> and
    /// <see cref="Bias"/> are references this object releases; <see cref="Output"/> is the
    /// caller's (the <c>result</c> they passed, or a new tensor for them to own).
    /// </summary>
    internal sealed class ConvOperands : IDisposable
    {
        public Tensor Input { get; }
        public Tensor Filter { get; }
        public Tensor? Bias { get; }
        public Tensor Output { get; }
        public ConvProblem Problem { get; }

        private ConvOperands(Tensor input, Tensor filter, Tensor? bias, Tensor output, ConvProblem problem)
        {
            Input = input;
            Filter = filter;
            Bias = bias;
            Output = output;
            Problem = problem;
        }

        /// <param name="result">The output tensor to fill, or null to allocate one. When given it
        /// must be contiguous with the convolution's output sizes.</param>
        /// <param name="bias">Added per output channel: one value per output channel, or null.</param>
        public static ConvOperands Prepare(int spatialDims, Tensor? result, Tensor input, Tensor filter, Tensor? bias,
            ConvDescriptor descriptor)
        {
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(filter);
            if (descriptor.SpatialDimCount != spatialDims)
                throw new ArgumentException($"This is the {spatialDims}-D convolution op and the descriptor describes a "
                    + $"{descriptor.SpatialDimCount}-D one.", nameof(descriptor));
            if (input.DimensionCount != spatialDims + 2 || filter.DimensionCount != spatialDims + 2)
                throw new ArgumentException($"A {spatialDims}-D convolution takes an input [N, C, ...] and a filter [K, C/g, ...] of "
                    + $"{spatialDims + 2} dimensions each; got {input.DimensionCount} and {filter.DimensionCount}.", nameof(input));
            if (input.ElementType != DType.Float32 || filter.ElementType != DType.Float32)
                throw new NotSupportedException($"Convolution is implemented for Float32 input and filter; got {input.ElementType} and "
                    + $"{filter.ElementType}.");
            if (bias != null && (bias.ElementType != DType.Float32 || bias.DimensionCount != 1 || bias.Sizes[0] != filter.Sizes[0]))
                throw new ArgumentException($"The bias is one Float32 value per output channel ({filter.Sizes[0]} here); got "
                    + $"{bias} {bias.ElementType}.", nameof(bias));

            long[] outputDims = descriptor.GetOutputDims(input.Sizes, filter.Sizes);
            Tensor output = TensorResultBuilder.GetWriteTarget(result, input, true, outputDims);
            bool ownsOutput = result == null;
            try
            {
                if (output.ElementType != DType.Float32)
                    throw new NotSupportedException($"The output tensor is {output.ElementType}; convolution writes Float32.");

                Tensor contiguousInput = input.IsContiguous() ? input.CopyRef() : Ops.NewContiguous(input);
                Tensor contiguousFilter;
                try
                {
                    contiguousFilter = filter.IsContiguous() ? filter.CopyRef() : Ops.NewContiguous(filter);
                }
                catch
                {
                    contiguousInput.Dispose();
                    throw;
                }
                Tensor? contiguousBias = null;
                try
                {
                    contiguousBias = bias == null ? null : bias.IsContiguous() ? bias.CopyRef() : Ops.NewContiguous(bias);
                }
                catch
                {
                    contiguousInput.Dispose();
                    contiguousFilter.Dispose();
                    throw;
                }

                return new ConvOperands(contiguousInput, contiguousFilter, contiguousBias, output,
                    ConvProblem.From(descriptor, input.Sizes, filter.Sizes, outputDims));
            }
            catch
            {
                if (ownsOutput)
                    output.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            Input.Dispose();
            Filter.Dispose();
            Bias?.Dispose();
        }
    }
}

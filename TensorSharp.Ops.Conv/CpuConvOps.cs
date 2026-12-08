// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Threading.Tasks;
using System;
using TensorSharp.Core;
using TensorSharp.Cpu;

namespace TensorSharp.Conv
{
    /// <summary>
    /// The CPU handlers of the convolution ops (<see cref="CpuStorage"/>). One implementation
    /// runs whatever algorithm is named; the names exist so that the same code path can be
    /// asked for on both backends.
    /// </summary>
    [OpsClass]
    public sealed class CpuConvOps
    {
        [RegisterOpStorageType(ConvOps.Conv2dOpName, typeof(CpuStorage))]
        public static Tensor Conv2d(Tensor result, Tensor input, Tensor filter, Tensor bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo)
            => ConvCpu.Forward(2, result, input, filter, bias, descriptor, algo);

        [RegisterOpStorageType(ConvOps.Conv3dOpName, typeof(CpuStorage))]
        public static Tensor Conv3d(Tensor result, Tensor input, Tensor filter, Tensor bias, ConvDescriptor descriptor,
            ConvForwardAlgo algo)
            => ConvCpu.Forward(3, result, input, filter, bias, descriptor, algo);

        [RegisterOpStorageType(ConvOps.AddChannelBiasOpName, typeof(CpuStorage))]
        public static Tensor AddChannelBias(Tensor result, Tensor input, Tensor bias)
            => ConvCpu.AddChannelBias(result, input, bias);
    }

    internal static unsafe class ConvCpu
    {
        /// <summary>
        /// The forward convolution on the host, in double: every output value is the plain sum
        /// over its receptive field. Output channel planes run in parallel; it is the
        /// reference the CUDA kernels are checked against, not a performance path.
        /// </summary>
        public static Tensor Forward(int spatialDims, Tensor? result, Tensor input, Tensor filter, Tensor? bias,
            ConvDescriptor descriptor, ConvForwardAlgo algo)
        {
            using ConvOperands operands = ConvOperands.Prepare(spatialDims, result, input, filter, bias, descriptor);
            ConvProblem p = operands.Problem;
            ConvProblem.Resolve(algo, p.Cpg, p.Kg);

            float* x = (float*)((CpuStorage)operands.Input.Storage).buffer + operands.Input.StorageOffset;
            float* w = (float*)((CpuStorage)operands.Filter.Storage).buffer + operands.Filter.StorageOffset;
            float* y = (float*)((CpuStorage)operands.Output.Storage).buffer + operands.Output.StorageOffset;
            float* b = null;
            if (operands.Bias != null)
                b = (float*)((CpuStorage)operands.Bias.Storage).buffer + operands.Bias.StorageOffset;

            int spatial = p.Spatial;
            int[] inStride = new int[ConvProblem.MaxSpatial];
            int stride = 1;
            for (int i = spatial - 1; i >= 0; i--)
            {
                inStride[i] = stride;
                stride *= p.In[i];
            }
            // The coordinates of every tap, slowest first.
            int[] tapDigits = new int[p.Taps * spatial];
            for (int tap = 0; tap < p.Taps; tap++)
            {
                int rest = tap;
                for (int i = spatial - 1; i >= 0; i--)
                {
                    tapDigits[tap * spatial + i] = rest % p.Ker[i];
                    rest /= p.Ker[i];
                }
            }
            int[] pad = p.Pad, str = p.Str, dil = p.Dil, ker = p.Ker, inn = p.In, outn = p.Out;
            bool flip = p.Flip;
            int cpg = p.Cpg, kpg = p.Kpg, taps = p.Taps, groups = p.Groups;
            long inPlane = p.InPlane, outPlane = p.OutPlane;

            Parallel.For(0, (long)p.N * p.Cout, slice =>
            {
                int n = (int)(slice / p.Cout);
                int k = (int)(slice % p.Cout);
                int g = k / kpg;
                float* xb = x + ((long)n * p.Cin + (long)g * cpg) * inPlane;
                float* wb = w + (long)k * cpg * taps;
                float* yb = y + ((long)n * p.Cout + k) * outPlane;
                double biasValue = b != null ? b[k] : 0.0;
                int* coords = stackalloc int[ConvProblem.MaxSpatial];
                int* pos = stackalloc int[ConvProblem.MaxSpatial];

                for (long m = 0; m < outPlane; m++)
                {
                    long rest = m;
                    for (int i = spatial - 1; i >= 0; i--)
                    {
                        coords[i] = (int)(rest % outn[i]);
                        rest /= outn[i];
                    }
                    double acc = biasValue;
                    for (int c = 0; c < cpg; c++)
                    {
                        float* xc = xb + c * inPlane;
                        float* wc = wb + c * taps;
                        for (int tap = 0; tap < taps; tap++)
                        {
                            bool inside = true;
                            long offset = 0;
                            for (int i = 0; i < spatial; i++)
                            {
                                int digit = tapDigits[tap * spatial + i];
                                pos[i] = coords[i] * str[i] + (flip ? ker[i] - 1 - digit : digit) * dil[i] - pad[i];
                                inside &= (uint)pos[i] < (uint)inn[i];
                                offset += (long)pos[i] * inStride[i];
                            }
                            if (inside)
                                acc += (double)xc[offset] * wc[tap];
                        }
                    }
                    yb[m] = (float)acc;
                }
            });
            return operands.Output;
        }

        /// <summary>y[n,c,...] = x[n,c,...] + b[c], on the host.</summary>
        public static Tensor AddChannelBias(Tensor? result, Tensor input, Tensor bias)
        {
            if (input.ElementType != DType.Float32 || bias.ElementType != DType.Float32)
                throw new NotSupportedException($"AddChannelBias is implemented for Float32; got {input.ElementType} and {bias.ElementType}.");
            using Tensor contiguousInput = input.IsContiguous() ? input.CopyRef() : Ops.NewContiguous(input);
            using Tensor contiguousBias = bias.IsContiguous() ? bias.CopyRef() : Ops.NewContiguous(bias);
            Tensor output = TensorResultBuilder.GetWriteTarget(result, contiguousInput, true, contiguousInput.Sizes);
            float* x = (float*)((CpuStorage)contiguousInput.Storage).buffer + contiguousInput.StorageOffset;
            float* y = (float*)((CpuStorage)output.Storage).buffer + output.StorageOffset;
            float* b = (float*)((CpuStorage)contiguousBias.Storage).buffer + contiguousBias.StorageOffset;
            int channels = checked((int)contiguousInput.Sizes[1]);
            long plane = 1;
            for (int i = 2; i < contiguousInput.DimensionCount; i++)
                plane *= contiguousInput.Sizes[i];
            Parallel.For(0, (long)contiguousInput.Sizes[0] * channels, slice =>
            {
                float bc = b[slice % channels];
                float* xb = x + slice * plane, yb = y + slice * plane;
                for (long i = 0; i < plane; i++)
                    yb[i] = xb[i] + bc;
            });
            return output;
        }
    }
}

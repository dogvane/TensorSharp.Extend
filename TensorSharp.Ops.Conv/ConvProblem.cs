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
    /// One forward convolution resolved to the numbers the kernels take: sizes as ints,
    /// spatial arrays slowest first with three entries (1 past the rank of a 2-D convolution).
    /// </summary>
    internal sealed class ConvProblem
    {
        public const int MaxSpatial = 3;

        public int Spatial { get; private set; }
        public int N { get; private set; }
        public int Groups { get; private set; }
        public int Cin { get; private set; }
        public int Cout { get; private set; }
        /// <summary>Input channels of one group.</summary>
        public int Cpg { get; private set; }
        /// <summary>Output channels of one group.</summary>
        public int Kpg { get; private set; }
        /// <summary>Filter taps of one channel: the product of <see cref="Ker"/>.</summary>
        public int Taps { get; private set; }
        /// <summary>The GEMM-K of one (image, group): <see cref="Cpg"/> x <see cref="Taps"/>.</summary>
        public int Kg { get; private set; }
        public bool Flip { get; private set; }
        public long InPlane { get; private set; }
        public long OutPlane { get; private set; }
        public readonly int[] In = new int[MaxSpatial];
        public readonly int[] Ker = new int[MaxSpatial];
        public readonly int[] Out = new int[MaxSpatial];
        public readonly int[] Pad = new int[MaxSpatial];
        public readonly int[] Str = new int[MaxSpatial];
        public readonly int[] Dil = new int[MaxSpatial];

        public static ConvProblem From(ConvDescriptor descriptor, ReadOnlySpan<long> inputDims, ReadOnlySpan<long> filterDims,
            ReadOnlySpan<long> outputDims)
        {
            descriptor.ValidateShapes(inputDims, filterDims);
            ConvProblem p = new ConvProblem
            {
                Spatial = descriptor.SpatialDimCount,
                N = checked((int)inputDims[0]),
                Groups = descriptor.GroupCount,
                Cin = checked((int)inputDims[1]),
                Cout = checked((int)filterDims[0]),
                Flip = descriptor.Mode == ConvMode.Convolution,
            };
            descriptor.FillSpatial(p.In, p.Ker, p.Out, p.Pad, p.Str, p.Dil, inputDims, filterDims, outputDims);
            p.Cpg = p.Cin / p.Groups;
            p.Kpg = p.Cout / p.Groups;
            p.Taps = 1;
            p.InPlane = 1;
            p.OutPlane = 1;
            for (int i = 0; i < p.Spatial; i++)
            {
                p.Taps = checked(p.Taps * p.Ker[i]);
                p.InPlane = checked(p.InPlane * p.In[i]);
                p.OutPlane = checked(p.OutPlane * p.Out[i]);
            }
            p.Kg = checked(p.Cpg * p.Taps);
            return p;
        }

        /// <summary>
        /// The algorithm that runs this convolution: the one asked for, or the choice of
        /// <see cref="ConvForwardAlgo.Default"/>. Few input channels per group (the first
        /// layer, depthwise) take the direct kernel, where a GEMM tile would mostly multiply
        /// padding zeros or hold one live column; everything else the implicit GEMM.
        /// </summary>
        public static ConvForwardAlgo Resolve(ConvForwardAlgo requested, int cpg, int kg)
        {
            switch (requested)
            {
                case ConvForwardAlgo.Default:
                    return cpg == 1 || kg < 64 ? ConvForwardAlgo.Direct : ConvForwardAlgo.ImplicitGemm;
                case ConvForwardAlgo.ImplicitGemm:
                case ConvForwardAlgo.ImplicitPrecompGemm:
                    return ConvForwardAlgo.ImplicitGemm;
                case ConvForwardAlgo.Gemm:
                    return ConvForwardAlgo.Gemm;
                case ConvForwardAlgo.Direct:
                    return ConvForwardAlgo.Direct;
                default:
                    throw new NotSupportedException($"Convolution algorithm {requested} is not implemented here; the ones that are: "
                        + $"{ConvForwardAlgo.ImplicitGemm}, {ConvForwardAlgo.Gemm} and {ConvForwardAlgo.Direct}.");
            }
        }
    }
}

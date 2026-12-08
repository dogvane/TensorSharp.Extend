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
using System.Collections.Generic;
using TensorSharp.Cuda;
using TensorSharp.Conv.Cuda;

namespace TensorSharp.Conv
{
    /// <summary>
    /// The answers to the algorithm queries (<see cref="ConvOps.GetConvolutionForwardAlgorithm"/>,
    /// <see cref="ConvOps.GetConvolutionForwardWorkspaceSize"/>) for both backends, from the same
    /// decisions the ops launch by.
    /// </summary>
    internal static class ConvPlanning
    {
        private static readonly ConvForwardAlgo[] Implemented =
        {
            ConvForwardAlgo.ImplicitGemm, ConvForwardAlgo.Gemm, ConvForwardAlgo.Direct,
        };

        private static readonly ConvForwardAlgo[] Missing =
        {
            ConvForwardAlgo.Fft, ConvForwardAlgo.FftTiling, ConvForwardAlgo.Winograd, ConvForwardAlgo.WinogradNonfused,
        };

        public static ConvAlgoPerf[] GetForwardAlgorithms(IAllocator allocator, ConvProblem p, ConvMathType mathType,
            ConvAlgoPreference preference)
        {
            // PreferWorkspace: first entry = what ConvForwardAlgo.Default runs.
            // NoWorkspace: first entry = best zero-workspace pick. ImplicitGemm can always
            // run with split_k=1 and no scratch, so it is preferred over Direct (which is
            // much slower on high-channel maps). Default at runtime may still allocate
            // workspace under PreferWorkspace.
            ConvForwardAlgo runtimeDefault = ConvProblem.Resolve(ConvForwardAlgo.Default, p.Cpg, p.Kg);
            ConvForwardAlgo recommended = runtimeDefault;
            if (preference == ConvAlgoPreference.NoWorkspace
                && GetForwardWorkspaceSize(allocator, p, runtimeDefault, mathType) > 0)
            {
                recommended = FirstZeroWorkspace(allocator, p, mathType) ?? runtimeDefault;
            }

            List<ConvAlgoPerf> result = new List<ConvAlgoPerf>();
            Add(result, allocator, p, recommended, mathType, preference);
            foreach (ConvForwardAlgo algo in Implemented)
            {
                if (algo != recommended)
                    Add(result, allocator, p, algo, mathType, preference);
            }
            foreach (ConvForwardAlgo algo in Missing)
            {
                result.Add(new ConvAlgoPerf
                {
                    Algo = algo,
                    Supported = false,
                    NotSupportedReason = "not implemented",
                    WorkspaceBytes = 0,
                    Deterministic = true,
                    MathType = ConvMathType.Default,
                });
            }
            return result.ToArray();
        }

        private static ConvForwardAlgo? FirstZeroWorkspace(IAllocator allocator, ConvProblem p, ConvMathType mathType)
        {
            // ImplicitGemm with split_k=1 needs no scratch and is far faster than Direct on
            // wide convolutions; Direct and (rarely) Gemm follow.
            foreach (ConvForwardAlgo algo in new[] { ConvForwardAlgo.ImplicitGemm, ConvForwardAlgo.Direct, ConvForwardAlgo.Gemm })
            {
                if (ZeroWorkspaceBytes(allocator, p, algo, mathType) == 0)
                    return algo;
            }
            return null;
        }

        private static void Add(List<ConvAlgoPerf> result, IAllocator allocator, ConvProblem p, ConvForwardAlgo algo,
            ConvMathType mathType, ConvAlgoPreference preference)
        {
            long workspace = preference == ConvAlgoPreference.NoWorkspace
                ? ZeroWorkspaceBytes(allocator, p, algo, mathType)
                : GetForwardWorkspaceSize(allocator, p, algo, mathType);
            bool needsWorkspace = workspace > 0;
            result.Add(new ConvAlgoPerf
            {
                Algo = algo,
                Supported = preference == ConvAlgoPreference.PreferWorkspace || !needsWorkspace,
                NotSupportedReason = preference == ConvAlgoPreference.NoWorkspace && needsWorkspace ? "needs workspace" : null,
                WorkspaceBytes = workspace,
                Deterministic = true,
                MathType = algo == ConvForwardAlgo.Gemm
                    ? (mathType == ConvMathType.TensorOp ? ConvMathType.TensorOpAllowConversion : mathType)
                    : ConvMathType.Default,
            });
        }

        /// <summary>
        /// Workspace under <see cref="ConvAlgoPreference.NoWorkspace"/>: ImplicitGemm reports 0
        /// because split_k=1 always works without scratch; Gemm still needs its im2col buffer.
        /// </summary>
        private static long ZeroWorkspaceBytes(IAllocator allocator, ConvProblem p, ConvForwardAlgo requested, ConvMathType mathType)
        {
            switch (ConvProblem.Resolve(requested, p.Cpg, p.Kg))
            {
                case ConvForwardAlgo.ImplicitGemm:
                case ConvForwardAlgo.Direct:
                    return 0;
                default:
                    return GetForwardWorkspaceSize(allocator, p, requested, mathType);
            }
        }

        public static long GetForwardWorkspaceSize(IAllocator allocator, ConvProblem p, ConvForwardAlgo requested, ConvMathType mathType)
        {
            if (allocator is not CudaAllocator cuda)
                return 0; // the CPU has one implementation and no scratch
            switch (ConvProblem.Resolve(requested, p.Cpg, p.Kg))
            {
                case ConvForwardAlgo.Direct:
                    return 0;
                case ConvForwardAlgo.ImplicitGemm:
                    GemmGrid grid = CudaConvPlan.ChooseGemmGrid(cuda, p, forceSplit: 0);
                    return grid.Split > 1 ? (long)grid.Split * p.N * p.Cout * p.OutPlane * sizeof(float) : 0;
                case ConvForwardAlgo.Gemm:
                    long qw = p.Out[p.Spatial - 1];
                    long bandPixels = Math.Min(CudaConvPlan.Rows(p), CudaConvPlan.BandRows(p)) * qw;
                    return checked(p.Groups * bandPixels * p.Kg * sizeof(float));
                default:
                    return 0;
            }
        }
    }
}

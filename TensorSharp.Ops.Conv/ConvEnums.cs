// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
namespace TensorSharp.Conv
{
    /// <summary>
    /// How the filter meets the input: cuDNN's <c>cudnnConvolutionMode_t</c>.
    /// <see cref="CrossCorrelation"/> is what PyTorch's <c>conv2d</c> and most frameworks
    /// compute (the filter is not flipped); <see cref="Convolution"/> mirrors every tap of
    /// the filter first.
    /// </summary>
    public enum ConvMode
    {
        Convolution = 0,
        CrossCorrelation = 1,
    }

    /// <summary>
    /// The arithmetic a convolution may use: cuDNN's <c>cudnnMathType_t</c>. The values are
    /// cuDNN's.
    /// </summary>
    public enum ConvMathType
    {
        /// <summary>Every product and sum in the data type itself (F32 here): the default, and exact.</summary>
        Default = 0,
        /// <summary>Tensor cores on operands already in a tensor-core type.</summary>
        TensorOp = 1,
        /// <summary>Tensor cores even where that rounds F32 operands to F16 first: about 2x the
        /// throughput on Turing with an input precision of 11 significant bits.</summary>
        TensorOpAllowConversion = 2,
        /// <summary>FMA units only, no tensor cores.</summary>
        Fma = 3,
    }

    /// <summary>
    /// What stands outside the input where a filter tap reads past its edge: cuDNN's
    /// <c>cudnnPaddingMode_t</c> (its graph API). This implementation has <see cref="Zero"/>.
    /// </summary>
    public enum ConvPaddingMode
    {
        Zero = 0,
        NegativeInfinity = 1,
        EdgeValue = 2,
    }

    /// <summary>
    /// The algorithm of a forward convolution: cuDNN's <c>cudnnConvolutionFwdAlgo_t</c>
    /// (same values), plus <see cref="Default"/> for this implementation's own choice.
    /// </summary>
    public enum ConvForwardAlgo
    {
        /// <summary>Let the implementation pick by shape: its usual choice, and what the plain
        /// <c>Conv2d</c> / <c>Conv3d</c> entry points use.</summary>
        Default = -1,
        /// <summary>The GEMM of the convolution without an im2col matrix: tiles are gathered
        /// from the input into shared memory. F32 FMA, no workspace unless GEMM-K is split.</summary>
        ImplicitGemm = 0,
        /// <summary>Same as <see cref="ImplicitGemm"/>: this implementation needs no workspace
        /// for the gather indices.</summary>
        ImplicitPrecompGemm = 1,
        /// <summary>im2col into a workspace, then cuBLAS. Under <see cref="ConvMathType.TensorOpAllowConversion"/>
        /// the GEMM runs on tensor cores with F16 operands.</summary>
        Gemm = 2,
        /// <summary>One thread per output pixel and channel group, straight from the input. For few
        /// input channels per group, where a GEMM tile would mostly multiply padding zeros.</summary>
        Direct = 3,
        /// <summary>Not implemented.</summary>
        Fft = 4,
        /// <summary>Not implemented.</summary>
        FftTiling = 5,
        /// <summary>Not implemented.</summary>
        Winograd = 6,
        /// <summary>Not implemented.</summary>
        WinogradNonfused = 7,
        /// <summary>The number of cuDNN algorithms; not an algorithm.</summary>
        Count = 8,
    }

    /// <summary>
    /// cuDNN's <c>cudnnConvolutionFwdPreference_t</c>: whether an algorithm may use workspace.
    /// </summary>
    public enum ConvAlgoPreference
    {
        /// <summary>Only algorithms that need no workspace.</summary>
        NoWorkspace = 0,
        /// <summary>All algorithms, whatever workspace they need.</summary>
        PreferWorkspace = 1,
    }

    /// <summary>
    /// One algorithm's expected behaviour on one convolution: cuDNN's
    /// <c>cudnnConvolutionFwdAlgoPerf_t</c>.
    /// </summary>
    public sealed class ConvAlgoPerf
    {
        public required ConvForwardAlgo Algo { get; init; }
        /// <summary>False where cuDNN would answer CUDNN_STATUS_NOT_SUPPORTED: the algorithm
        /// cannot run this convolution here.</summary>
        public required bool Supported { get; init; }
        /// <summary>Why not, when <see cref="Supported"/> is false.</summary>
        public string? NotSupportedReason { get; init; }
        /// <summary>The workspace it needs, in bytes.</summary>
        public required long WorkspaceBytes { get; init; }
        /// <summary>False where the split of GEMM-K makes the sum order vary between runs.</summary>
        public required bool Deterministic { get; init; }
        /// <summary>The arithmetic it will use for this convolution under the descriptor's math type.</summary>
        public required ConvMathType MathType { get; init; }
    }
}

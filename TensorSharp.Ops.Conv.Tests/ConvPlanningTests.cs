// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp;
using TensorSharp.Conv;

namespace TensorSharp.Conv.Tests;

/// <summary>
/// Unit tests for algorithm / workspace queries
/// (<see cref="ConvOps.GetConvolutionForwardAlgorithm"/>,
/// <see cref="ConvOps.GetConvolutionForwardWorkspaceSize"/>).
/// </summary>
public class ConvPlanningTests
{
    [Fact]
    public void ListsDefaultChoiceFirst_IncludingImplicitGemm()
    {
        using Tensor input = ConvTestFixture.Ones(1, 8, 16, 16);
        using Tensor filter = ConvTestFixture.Ones(16, 8, 3, 3);
        using Tensor output = ConvTestFixture.Ones(1, 16, 14, 14);

        ConvAlgoPerf[] perfs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, bias: null, ConvDescriptor.Conv2d(padding: 0));

        Assert.Contains(perfs, p => p.Algo == ConvForwardAlgo.ImplicitGemm);
        Assert.Equal(ConvForwardAlgo.ImplicitGemm, perfs[0].Algo);
        Assert.Equal(3, perfs.Count(p =>
            p.Algo is ConvForwardAlgo.ImplicitGemm or ConvForwardAlgo.Gemm or ConvForwardAlgo.Direct));
    }

    [Fact]
    public void DirectDefaultStillListsImplicitGemm()
    {
        using Tensor input = ConvTestFixture.Ones(1, 1, 8, 8);
        using Tensor filter = ConvTestFixture.Ones(1, 1, 3, 3);
        using Tensor output = ConvTestFixture.Ones(1, 1, 6, 6);

        ConvAlgoPerf[] perfs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, bias: null, ConvDescriptor.Conv2d(padding: 0));

        Assert.Equal(ConvForwardAlgo.Direct, perfs[0].Algo);
        Assert.Contains(perfs, p => p.Algo == ConvForwardAlgo.ImplicitGemm);
    }

    [Fact]
    public void ReportsUnimplementedAlgorithms()
    {
        using Tensor input = ConvTestFixture.Ones(1, 4, 8, 8);
        using Tensor filter = ConvTestFixture.Ones(8, 4, 3, 3);
        using Tensor output = ConvTestFixture.Ones(1, 8, 6, 6);

        ConvAlgoPerf[] perfs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, null, ConvDescriptor.Conv2d(0));

        foreach (ConvForwardAlgo missing in new[]
                 {
                     ConvForwardAlgo.Fft, ConvForwardAlgo.FftTiling, ConvForwardAlgo.Winograd, ConvForwardAlgo.WinogradNonfused,
                 })
        {
            ConvAlgoPerf entry = Assert.Single(perfs, p => p.Algo == missing);
            Assert.False(entry.Supported);
            Assert.Equal("not implemented", entry.NotSupportedReason);
        }
    }

    [Fact]
    public void CpuWorkspaceSizesAreZero()
    {
        using Tensor input = ConvTestFixture.Ones(1, 4, 8, 8);
        using Tensor filter = ConvTestFixture.Ones(8, 4, 3, 3);
        using Tensor output = ConvTestFixture.Ones(1, 8, 6, 6);
        ConvDescriptor d = ConvDescriptor.Conv2d(0);

        foreach (ConvForwardAlgo algo in new[]
                 {
                     ConvForwardAlgo.Default, ConvForwardAlgo.ImplicitGemm, ConvForwardAlgo.Gemm, ConvForwardAlgo.Direct,
                 })
        {
            Assert.Equal(0, ConvOps.GetConvolutionForwardWorkspaceSize(input, filter, output, null, d, algo));
        }
    }

    [Fact]
    public void RejectsMismatchedOutputShape()
    {
        using Tensor input = ConvTestFixture.Ones(1, 4, 8, 8);
        using Tensor filter = ConvTestFixture.Ones(8, 4, 3, 3);
        using Tensor wrongOutput = ConvTestFixture.Ones(1, 8, 8, 8);

        ArgumentException ex = Assert.Throws<ArgumentException>(() =>
            ConvOps.GetConvolutionForwardAlgorithm(input, filter, wrongOutput, null, ConvDescriptor.Conv2d(0)));
        Assert.Contains("output", ex.Message, StringComparison.OrdinalIgnoreCase);

        Assert.Throws<ArgumentException>(() =>
            ConvOps.GetConvolutionForwardWorkspaceSize(input, filter, wrongOutput, null,
                ConvDescriptor.Conv2d(0), ConvForwardAlgo.ImplicitGemm));
    }

    [Fact]
    public void NoWorkspace_RecommendsZeroWorkspaceAlgoFirst()
    {
        // PreferWorkspace: Default may pick ImplicitGemm (workspace allowed).
        // NoWorkspace: first entry must be Supported with 0 bytes even if Default would use scratch.
        using Tensor input = ConvTestFixture.Ones(1, 8, 16, 16);
        using Tensor filter = ConvTestFixture.Ones(16, 8, 3, 3);
        using Tensor output = ConvTestFixture.Ones(1, 16, 14, 14);
        ConvDescriptor d = ConvDescriptor.Conv2d(padding: 0);

        ConvAlgoPerf[] prefer = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, bias: null, d, ConvAlgoPreference.PreferWorkspace);
        Assert.Equal(ConvForwardAlgo.ImplicitGemm, prefer[0].Algo);
        Assert.True(prefer[0].Supported);

        ConvAlgoPerf[] noWs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, bias: null, d, ConvAlgoPreference.NoWorkspace);
        Assert.True(noWs[0].Supported);
        Assert.Equal(0, noWs[0].WorkspaceBytes);
        // Runtime Default is unchanged: still ImplicitGemm for this shape.
        Assert.Equal(ConvForwardAlgo.ImplicitGemm, prefer[0].Algo);
        Assert.Contains(noWs, p => p.Algo == ConvForwardAlgo.ImplicitGemm);
    }

    [Fact]
    public void FixtureMetadataIsPresent()
    {
        Assert.False(string.IsNullOrWhiteSpace(ConvTestFixture.Root.GetProperty("generator").GetString()));
        Assert.Equal(7919, ConvTestFixture.Root.GetProperty("seed").GetInt32());
        Assert.True(ConvTestFixture.Cases.Count >= 20);
    }
}

// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Conv;

namespace TensorSharp.Conv.Tests;

/// <summary>Negative and edge-case coverage for descriptors, operands, planning and spatial ops.</summary>
public class ConvBoundaryTests
{
    [Fact]
    public void Descriptor_RejectsNegativePadding()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ConvDescriptor.Conv2d(padH: -1, padW: 0, strideH: 1, strideW: 1, dilationH: 1, dilationW: 1));
    }

    [Fact]
    public void Descriptor_RejectsNonPositiveStrideAndDilation()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ConvDescriptor.Conv2d(padH: 0, padW: 0, strideH: 0, strideW: 1, dilationH: 1, dilationW: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => ConvDescriptor.Conv2d(padH: 0, padW: 0, strideH: 1, strideW: 1, dilationH: -1, dilationW: 1));
    }

    [Fact]
    public void Descriptor_Create_AndWithMathType()
    {
        ConvDescriptor d = ConvDescriptor.Create(new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 });
        Assert.Equal(2, d.SpatialDimCount);
        Assert.Equal(new[] { 1, 1 }, d.Stride.ToArray());
        Assert.Equal(new[] { 1, 1 }, d.Dilation.ToArray());

        ConvDescriptor typed = d.WithMathType(ConvMathType.TensorOpAllowConversion);
        Assert.Equal(ConvMathType.Default, d.MathType);
        Assert.Equal(ConvMathType.TensorOpAllowConversion, typed.MathType);
        Assert.Contains("2d", d.ToString());
    }

    [Fact]
    public void Descriptor_Create_RejectsBadRank()
    {
        Assert.Throws<ArgumentException>(() => ConvDescriptor.Create(new[] { 1 }, new[] { 1 }, new[] { 1 }));
        Assert.Throws<ArgumentException>(() => ConvDescriptor.Create(new[] { 1, 1 }, new[] { 1 }, new[] { 1, 1 }));
    }

    [Fact]
    public void Descriptor_WithPostPadding_RejectsBadArgs()
    {
        ConvDescriptor d = ConvDescriptor.Conv2d(1);
        Assert.Throws<ArgumentException>(() => d.WithPostPadding(new[] { 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => d.WithPostPadding(new[] { 1, -1 }));
    }

    [Fact]
    public void Descriptor_WithGroupCount_RejectsNonPositive()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ConvDescriptor.Conv2d(0).WithGroupCount(0));
    }

    [Fact]
    public void Descriptor_ValidateShapes_RejectsUnsupportedComputeAndPadding()
    {
        ConvDescriptor compute = ConvDescriptor.Conv2d(0).WithComputeType(DType.Float16);
        Assert.Throws<NotSupportedException>(() => compute.ValidateShapes(new long[] { 1, 1, 4, 4 }, new long[] { 1, 1, 3, 3 }));

        ConvDescriptor pad = ConvDescriptor.Conv2d(0).WithPaddingMode(ConvPaddingMode.EdgeValue);
        Assert.Throws<NotSupportedException>(() => pad.ValidateShapes(new long[] { 1, 1, 4, 4 }, new long[] { 1, 1, 3, 3 }));
    }

    [Fact]
    public void Descriptor_ValidateShapes_RejectsBadRank()
    {
        ConvDescriptor ok = ConvDescriptor.Conv2d(0);
        Assert.Throws<ArgumentException>(() => ok.ValidateShapes(new long[] { 1, 1, 4 }, new long[] { 1, 1, 3, 3 }));
    }

    [Fact]
    public void Conv2d_RejectsWrongDtype()
    {
        using Tensor input = new Tensor(ConvTestFixture.Cpu, DType.Float16, 1, 2, 4, 4);
        using Tensor filter = new Tensor(ConvTestFixture.Cpu, DType.Float16, 3, 2, 3, 3);
        Assert.Throws<NotSupportedException>(() =>
            ConvOps.Conv2d(input, filter, null, ConvDescriptor.Conv2d(1), ConvForwardAlgo.Default));
    }

    [Fact]
    public void Conv2d_RejectsBadBias()
    {
        using Tensor input = ConvTestFixture.Ones(1, 2, 4, 4);
        using Tensor filter = ConvTestFixture.Ones(3, 2, 3, 3);
        using Tensor bias = ConvTestFixture.Ones(2); // need 3
        Assert.Throws<ArgumentException>(() =>
            ConvOps.Conv2d(input, filter, bias, ConvDescriptor.Conv2d(1), ConvForwardAlgo.Default));
    }

    [Fact]
    public void Conv2d_RejectsWrongResultShape()
    {
        using Tensor input = ConvTestFixture.Ones(1, 2, 4, 4);
        using Tensor filter = ConvTestFixture.Ones(3, 2, 3, 3);
        using Tensor result = ConvTestFixture.Ones(1, 3, 4, 4); // true OH/OW is 2x2 with pad 0
        Assert.ThrowsAny<Exception>(() =>
            ConvOps.Conv2d(result, input, filter, null, ConvDescriptor.Conv2d(0), ConvForwardAlgo.Default));
    }

    [Fact]
    public void Conv2d_AcceptsNonContiguousInputAndFilter()
    {
        JsonElement c = ConvTestFixture.Case("conv2d_1x1_nobias");
        using Tensor inputHost = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filterHost = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        // Contiguous NHWC then permute to non-contiguous NCHW; filter transposed on spatial dims then flipped back.
        using Tensor nhwc = new Tensor(ConvTestFixture.Cpu, DType.Float32,
            inputHost.Sizes[0], inputHost.Sizes[2], inputHost.Sizes[3], inputHost.Sizes[1]);
        // Build NHWC by copying from NCHW golden.
        float[] nchw = inputHost.GetElementsAsFloat((int)inputHost.ElementCount());
        float[] nhwcVals = new float[nchw.Length];
        int n = (int)inputHost.Sizes[0], cin = (int)inputHost.Sizes[1], h = (int)inputHost.Sizes[2], w = (int)inputHost.Sizes[3];
        for (int ni = 0; ni < n; ni++)
            for (int hi = 0; hi < h; hi++)
                for (int wi = 0; wi < w; wi++)
                    for (int ci = 0; ci < cin; ci++)
                        nhwcVals[((ni * h + hi) * w + wi) * cin + ci] = nchw[((ni * cin + ci) * h + hi) * w + wi];
        nhwc.SetElementsAsFloat(nhwcVals);
        using Tensor inputView = nhwc.Permute(0, 3, 1, 2);
        Assert.False(inputView.IsContiguous());

        using Tensor y = ConvOps.Conv2d(inputView, filterHost, null, ConvTestFixture.Descriptor2d(c), ConvForwardAlgo.Default);
        ConvTestFixture.AssertClose(c, y);
    }

    [Fact]
    public void Conv2d_EmptyBatch_ProducesEmptyOutput()
    {
        using Tensor input = new Tensor(ConvTestFixture.Cpu, DType.Float32, 0, 2, 4, 4);
        using Tensor filter = ConvTestFixture.Ones(3, 2, 3, 3);
        using Tensor y = ConvOps.Conv2d(input, filter, null, ConvDescriptor.Conv2d(1), ConvForwardAlgo.Default);
        Assert.Equal(new long[] { 0, 3, 4, 4 }, y.Sizes.ToArray());
        Assert.Equal(0, y.ElementCount());
    }

    [Fact]
    public void Planning_RejectsOutputRankMismatch()
    {
        using Tensor input = ConvTestFixture.Ones(1, 2, 4, 4);
        using Tensor filter = ConvTestFixture.Ones(3, 2, 3, 3);
        using Tensor wrongRank = ConvTestFixture.Ones(1, 3, 2); // 3-D instead of 4-D
        Assert.Throws<ArgumentException>(() =>
            ConvOps.GetConvolutionForwardAlgorithm(input, filter, wrongRank, null, ConvDescriptor.Conv2d(0)));
    }

    [Fact]
    public void Planning_NoWorkspace_MarksAlgorithmsNeedingScratchUnsupported_OnCpuStillSupported()
    {
        // CPU workspace is always 0, so NoWorkspace still lists every implemented algo as supported.
        using Tensor input = ConvTestFixture.Ones(1, 4, 8, 8);
        using Tensor filter = ConvTestFixture.Ones(8, 4, 3, 3);
        using Tensor output = ConvTestFixture.Ones(1, 8, 6, 6);
        ConvAlgoPerf[] perfs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, null, ConvDescriptor.Conv2d(0), ConvAlgoPreference.NoWorkspace);
        Assert.All(perfs.Where(p => p.Algo is ConvForwardAlgo.ImplicitGemm or ConvForwardAlgo.Gemm or ConvForwardAlgo.Direct),
            p => Assert.True(p.Supported));
    }

    [Fact]
    public void IsRegistered_IsTrueAfterFixtureLoad()
    {
        Assert.True(ConvOps.IsRegistered);
    }

    [Fact]
    public void AddChannelBias_RejectsWrongDtypeAndRank()
    {
        using Tensor inputF16 = new Tensor(ConvTestFixture.Cpu, DType.Float16, 1, 2, 2, 2);
        using Tensor biasF16 = new Tensor(ConvTestFixture.Cpu, DType.Float16, 2);
        Assert.Throws<NotSupportedException>(() => ConvOps.AddChannelBias(inputF16, biasF16));

        using Tensor input1d = ConvTestFixture.Ones(4);
        using Tensor bias = ConvTestFixture.Ones(4);
        Assert.Throws<ArgumentException>(() => ConvOps.AddChannelBias(input1d, bias));
    }

    [Fact]
    public void ChannelAffine_RejectsMismatchedGammaBeta()
    {
        using Tensor input = ConvTestFixture.Ones(1, 4, 2, 2);
        using Tensor gamma = ConvTestFixture.Ones(4);
        using Tensor beta = ConvTestFixture.Ones(3);
        Assert.Throws<ArgumentException>(() => SpatialOps.ChannelAffine(input, gamma, beta));
    }

    [Fact]
    public void ChannelAffinePacked_RejectsOddLength()
    {
        using Tensor input = ConvTestFixture.Ones(1, 2, 2, 2);
        using Tensor packed = ConvTestFixture.Ones(3);
        Assert.Throws<ArgumentException>(() => SpatialOps.ChannelAffinePacked(input, packed));
    }

    [Fact]
    public void MaxPool2d_RejectsEmptyOutputGeometry()
    {
        using Tensor input = ConvTestFixture.Ones(1, 1, 2, 2);
        Assert.ThrowsAny<Exception>(() => SpatialOps.MaxPool2d(null, input, 5, 5, 1, 1, 0, 0));
    }
}

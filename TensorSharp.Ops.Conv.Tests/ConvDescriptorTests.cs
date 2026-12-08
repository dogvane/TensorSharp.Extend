// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using TensorSharp.Conv;

namespace TensorSharp.Conv.Tests;

/// <summary>Unit tests for <see cref="ConvDescriptor"/> geometry and validation.</summary>
public class ConvDescriptorTests
{
    public static IEnumerable<object[]> Conv2dCases => ConvTestFixture.CaseNames("conv2d");
    public static IEnumerable<object[]> Conv3dCases => ConvTestFixture.CaseNames("conv3d");
    public static IEnumerable<object[]> PostPad2dCases => ConvTestFixture.CaseNames("conv2d", "post_padding");

    [Theory]
    [MemberData(nameof(Conv2dCases))]
    public void GetOutputDims_MatchesGolden2d(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        ConvDescriptor d = ConvTestFixture.Descriptor2d(c);
        long[] got = d.GetOutputDims(ConvTestFixture.Longs(c, "input_shape"), ConvTestFixture.Longs(c, "weight_shape"));
        Assert.Equal(ConvTestFixture.Longs(c, "output_shape"), got);
    }

    [Theory]
    [MemberData(nameof(Conv3dCases))]
    public void GetOutputDims_MatchesGolden3d(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        ConvDescriptor d = ConvTestFixture.Descriptor3d(c);
        long[] got = d.GetOutputDims(ConvTestFixture.Longs(c, "input_shape"), ConvTestFixture.Longs(c, "weight_shape"));
        Assert.Equal(ConvTestFixture.Longs(c, "output_shape"), got);
    }

    [Fact]
    public void WithPostPadding_ChangesOutputSize()
    {
        var symmetric = ConvDescriptor.Conv2d(padH: 1, padW: 1, strideH: 1, strideW: 1, dilationH: 1, dilationW: 1);
        long[] a = symmetric.GetOutputDims(new long[] { 1, 3, 5, 5 }, new long[] { 4, 3, 3, 3 });
        ConvDescriptor asymmetric = symmetric.WithPostPadding(new[] { 2, 1 });
        long[] b = asymmetric.GetOutputDims(new long[] { 1, 3, 5, 5 }, new long[] { 4, 3, 3, 3 });
        Assert.Equal(new long[] { 1, 4, 5, 5 }, a);
        Assert.Equal(new long[] { 1, 4, 6, 5 }, b);
        Assert.Equal(new[] { 1, 1 }, symmetric.PostPad.ToArray());
    }

    [Fact]
    public void WithMethods_AndClone_LeaveOriginalUnchanged()
    {
        ConvDescriptor a = ConvDescriptor.Conv2d(1).WithGroupCount(2);
        ConvDescriptor b = a.Clone().WithGroupCount(4).WithMode(ConvMode.Convolution);
        Assert.Equal(2, a.GroupCount);
        Assert.Equal(ConvMode.CrossCorrelation, a.Mode);
        Assert.Equal(4, b.GroupCount);
        Assert.Equal(ConvMode.Convolution, b.Mode);
        Assert.Equal(2, a.Clone().GroupCount);
    }

    [Fact]
    public void ValidateShapes_RejectsChannelMismatch()
    {
        ConvDescriptor d = ConvDescriptor.Conv2d(0).WithGroupCount(2);
        Assert.Throws<ArgumentException>(() => d.ValidateShapes(new long[] { 1, 5, 8, 8 }, new long[] { 4, 2, 3, 3 }));
    }

    [Fact]
    public void ValidateShapes_RejectsNonDivisibleOutputChannels()
    {
        ConvDescriptor d = ConvDescriptor.Conv2d(0).WithGroupCount(3);
        Assert.Throws<ArgumentException>(() => d.ValidateShapes(new long[] { 1, 3, 8, 8 }, new long[] { 4, 1, 3, 3 }));
    }

    [Fact]
    public void ValidateShapes_RejectsEmptyOutput()
    {
        ConvDescriptor d = ConvDescriptor.Conv2d(padH: 0, padW: 0, strideH: 1, strideW: 1, dilationH: 1, dilationW: 1);
        Assert.Throws<ArgumentException>(() => d.ValidateShapes(new long[] { 1, 1, 2, 2 }, new long[] { 1, 1, 3, 3 }));
    }

    [Theory]
    [MemberData(nameof(PostPad2dCases))]
    public void PostPaddingCases_UseAsymmetricDescriptor(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        int[] pad = ConvTestFixture.Ints(c, "padding");
        int[] post = ConvTestFixture.Ints(c, "post_padding");
        Assert.False(pad.SequenceEqual(post));
        ConvDescriptor d = ConvTestFixture.Descriptor2d(c);
        Assert.Equal(pad, d.Pad.ToArray());
        Assert.Equal(post, d.PostPad.ToArray());
    }
}

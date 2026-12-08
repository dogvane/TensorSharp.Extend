// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Conv;

namespace TensorSharp.Conv.Tests;

/// <summary>CPU unit tests for <see cref="ConvOps"/> Conv3d entry points.</summary>
public class Conv3dTests
{
    public static IEnumerable<object[]> DescriptorCases => ConvTestFixture.CaseNames("conv3d");
    public static IEnumerable<object[]> ScalarCases => ConvTestFixture.CaseNames("conv3d", "scalar_ok");
    public static IEnumerable<object[]> PerAxisCases => ConvTestFixture.CaseNames("conv3d", "per_axis");
    public static IEnumerable<object[]> IntoResultCases => ConvTestFixture.CaseNames("conv3d", "into_result");

    [Theory]
    [MemberData(nameof(DescriptorCases))]
    public void DescriptorOverload_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            using Tensor y = ConvOps.Conv3d(input, filter, bias, ConvTestFixture.Descriptor3d(c), ConvForwardAlgo.Default);
            ConvTestFixture.AssertClose(c, y);
            Assert.Equal(ConvTestFixture.Longs(c, "output_shape"), y.Sizes.ToArray());
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(ScalarCases))]
    public void ScalarPytorchLikeOverload_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        int[] stride = ConvTestFixture.Ints(c, "stride");
        int[] pad = ConvTestFixture.Ints(c, "padding");
        int[] dil = ConvTestFixture.Ints(c, "dilation");
        Assert.True(stride.Distinct().Count() == 1 && pad.Distinct().Count() == 1 && dil.Distinct().Count() == 1);
        Assert.Equal(pad, ConvTestFixture.Ints(c, "post_padding"));

        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            using Tensor y = ConvOps.Conv3d(input, filter, bias, stride[0], pad[0], dil[0], c.GetProperty("groups").GetInt32());
            ConvTestFixture.AssertClose(c, y);
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(PerAxisCases))]
    public void PerAxisOverload_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        Assert.Equal(ConvTestFixture.Ints(c, "padding"), ConvTestFixture.Ints(c, "post_padding"));
        int[] stride = ConvTestFixture.Ints(c, "stride");
        int[] pad = ConvTestFixture.Ints(c, "padding");
        int[] dil = ConvTestFixture.Ints(c, "dilation");

        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            using Tensor y = ConvOps.Conv3d(input, filter, bias,
                stride[0], stride[1], stride[2], pad[0], pad[1], pad[2], dil[0], dil[1], dil[2],
                c.GetProperty("groups").GetInt32());
            ConvTestFixture.AssertClose(c, y);
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(IntoResultCases))]
    public void WritesIntoProvidedResult(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        using Tensor result = new Tensor(ConvTestFixture.Cpu, DType.Float32, ConvTestFixture.Longs(c, "output_shape"));
        Ops.Fill(result, float.NaN);
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            Tensor y = ConvOps.Conv3d(result, input, filter, bias, ConvTestFixture.Descriptor3d(c), ConvForwardAlgo.Default);
            Assert.Same(result, y);
            ConvTestFixture.AssertClose(c, y);
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [Fact]
    public void RejectsDescriptorRankMismatch()
    {
        using Tensor input = ConvTestFixture.Ones(1, 2, 3, 4, 4);
        using Tensor filter = ConvTestFixture.Ones(3, 2, 2, 3, 3);
        Assert.ThrowsAny<System.Exception>(() =>
            ConvOps.Conv3d(input, filter, null, ConvDescriptor.Conv2d(0), ConvForwardAlgo.Default));
    }
}

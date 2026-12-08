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

/// <summary>CPU unit tests for <see cref="ConvOps"/> Conv2d entry points.</summary>
public class Conv2dTests
{
    public static IEnumerable<object[]> DescriptorCases => ConvTestFixture.CaseNames("conv2d");
    public static IEnumerable<object[]> ScalarCases => ConvTestFixture.CaseNames("conv2d", "scalar_ok");
    public static IEnumerable<object[]> PerAxisCases => ConvTestFixture.CaseNames("conv2d", "per_axis");
    public static IEnumerable<object[]> IntoResultCases => ConvTestFixture.CaseNames("conv2d", "into_result");
    public static IEnumerable<object[]> AlgoSweepCases => ConvTestFixture.CaseNames("conv2d", "algo_sweep");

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
            using Tensor y = ConvOps.Conv2d(input, filter, bias, ConvTestFixture.Descriptor2d(c), ConvForwardAlgo.Default);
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
        // Scalar overload needs equal H/W parameters.
        Assert.Equal(stride[0], stride[1]);
        Assert.Equal(pad[0], pad[1]);
        Assert.Equal(dil[0], dil[1]);
        Assert.Equal(pad, ConvTestFixture.Ints(c, "post_padding"));

        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            using Tensor y = ConvOps.Conv2d(input, filter, bias, stride[0], pad[0], dil[0], c.GetProperty("groups").GetInt32());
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
            using Tensor y = ConvOps.Conv2d(input, filter, bias, stride[0], stride[1], pad[0], pad[1], dil[0], dil[1],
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
        long[] outShape = ConvTestFixture.Longs(c, "output_shape");
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        using Tensor result = new Tensor(ConvTestFixture.Cpu, DType.Float32, outShape);
        Ops.Fill(result, float.NaN);
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            Tensor y = ConvOps.Conv2d(result, input, filter, bias, ConvTestFixture.Descriptor2d(c), ConvForwardAlgo.Default);
            Assert.Same(result, y);
            ConvTestFixture.AssertClose(c, y);
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(AlgoSweepCases))]
    public void NamedAlgorithmsAgree(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filter = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        Tensor? bias = c.TryGetProperty("bias", out _)
            ? ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"))
            : null;
        try
        {
            ConvDescriptor descriptor = ConvTestFixture.Descriptor2d(c);
            float[] expected = ConvTestFixture.Floats(c, "output");
            foreach (ConvForwardAlgo algo in new[]
                     {
                         ConvForwardAlgo.Default, ConvForwardAlgo.ImplicitGemm, ConvForwardAlgo.Gemm, ConvForwardAlgo.Direct,
                         ConvForwardAlgo.ImplicitPrecompGemm,
                     })
            {
                using Tensor y = ConvOps.Conv2d(input, filter, bias, descriptor, algo);
                ConvTestFixture.AssertClose(expected, y.GetElementsAsFloat((int)y.ElementCount()), $"{name}/{algo}");
            }
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [Fact]
    public void OneByOne_MatchesManual()
    {
        using Tensor input = new Tensor(ConvTestFixture.Cpu, DType.Float32, 1, 2, 2, 2);
        input.SetElementsAsFloat(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 });
        using Tensor filter = new Tensor(ConvTestFixture.Cpu, DType.Float32, 1, 2, 1, 1);
        filter.SetElementsAsFloat(new float[] { 10, 0.5f });
        using Tensor bias = new Tensor(ConvTestFixture.Cpu, DType.Float32, 1);
        bias.SetElementsAsFloat(new float[] { 1 });

        using Tensor y = ConvOps.Conv2d(input, filter, bias, stride: 1, padding: 0);
        float[] got = y.GetElementsAsFloat(4);
        Assert.Equal(1 * 10 + 5 * 0.5f + 1, got[0]);
        Assert.Equal(2 * 10 + 6 * 0.5f + 1, got[1]);
        Assert.Equal(3 * 10 + 7 * 0.5f + 1, got[2]);
        Assert.Equal(4 * 10 + 8 * 0.5f + 1, got[3]);
    }

    [Fact]
    public void RejectsDescriptorRankMismatch()
    {
        using Tensor input = ConvTestFixture.Ones(1, 2, 4, 4);
        using Tensor filter = ConvTestFixture.Ones(3, 2, 3, 3);
        Assert.ThrowsAny<System.Exception>(() =>
            ConvOps.Conv2d(input, filter, null, ConvDescriptor.Conv3d(0), ConvForwardAlgo.Default));
    }
}

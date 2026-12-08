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

/// <summary>CPU unit tests for <see cref="SpatialOps"/> (MaxPool2d, ChannelAffine, GAP).</summary>
public class SpatialOpsTests
{
    public static IEnumerable<object[]> MaxPoolCases => ConvTestFixture.CaseNames("maxpool2d");
    public static IEnumerable<object[]> MaxPoolScalarCases => ConvTestFixture.CaseNames("maxpool2d", "scalar_ok");
    public static IEnumerable<object[]> MaxPoolIntoResultCases => ConvTestFixture.CaseNames("maxpool2d", "into_result");
    public static IEnumerable<object[]> AffineCases => ConvTestFixture.CaseNames("channel_affine");
    public static IEnumerable<object[]> GapCases => ConvTestFixture.CaseNames("gap");

    [Theory]
    [MemberData(nameof(MaxPoolCases))]
    public void MaxPool2d_PerAxis_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        int[] kernel = ConvTestFixture.Ints(c, "kernel");
        int[] stride = ConvTestFixture.Ints(c, "stride");
        int[] pad = ConvTestFixture.Ints(c, "padding");
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor y = SpatialOps.MaxPool2d(null, input, kernel[0], kernel[1], stride[0], stride[1], pad[0], pad[1]);
        ConvTestFixture.AssertClose(c, y);
    }

    [Theory]
    [MemberData(nameof(MaxPoolScalarCases))]
    public void MaxPool2d_ScalarOverload_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        int[] kernel = ConvTestFixture.Ints(c, "kernel");
        int[] stride = ConvTestFixture.Ints(c, "stride");
        int[] pad = ConvTestFixture.Ints(c, "padding");
        Assert.Equal(kernel[0], kernel[1]);
        Assert.Equal(stride[0], stride[1]);
        Assert.Equal(pad[0], pad[1]);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor y = SpatialOps.MaxPool2d(input, kernel[0], stride[0], pad[0]);
        ConvTestFixture.AssertClose(c, y);
    }

    [Theory]
    [MemberData(nameof(MaxPoolIntoResultCases))]
    public void MaxPool2d_WritesIntoProvidedResult(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        int[] kernel = ConvTestFixture.Ints(c, "kernel");
        int[] stride = ConvTestFixture.Ints(c, "stride");
        int[] pad = ConvTestFixture.Ints(c, "padding");
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor result = new Tensor(ConvTestFixture.Cpu, DType.Float32, ConvTestFixture.Longs(c, "output_shape"));
        Ops.Fill(result, float.NaN);
        Tensor y = SpatialOps.MaxPool2d(result, input, kernel[0], kernel[1], stride[0], stride[1], pad[0], pad[1]);
        Assert.Same(result, y);
        ConvTestFixture.AssertClose(c, y);
    }

    [Theory]
    [MemberData(nameof(AffineCases))]
    public void ChannelAffine_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        long channels = ConvTestFixture.Longs(c, "input_shape")[1];
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor gamma = ConvTestFixture.TensorFrom(c, "gamma", new[] { channels });
        using Tensor beta = ConvTestFixture.TensorFrom(c, "beta", new[] { channels });
        using Tensor y = SpatialOps.ChannelAffine(input, gamma, beta);
        ConvTestFixture.AssertClose(c, y);
    }

    [Theory]
    [MemberData(nameof(AffineCases))]
    public void ChannelAffinePacked_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        long channels = ConvTestFixture.Longs(c, "input_shape")[1];
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        float[] gamma = ConvTestFixture.Floats(c, "gamma");
        float[] beta = ConvTestFixture.Floats(c, "beta");
        using Tensor packed = new Tensor(ConvTestFixture.Cpu, DType.Float32, channels * 2);
        packed.SetElementsAsFloat(gamma.Concat(beta).ToArray());
        using Tensor y = SpatialOps.ChannelAffinePacked(input, packed);
        ConvTestFixture.AssertClose(c, y);
        Assert.True(packed.IsOwnerExclusive());
    }

    [Fact]
    public void ChannelAffine_DoesNotLeakCallerTensors()
    {
        using Tensor input = ConvTestFixture.Ones(1, 3, 2, 2);
        using Tensor gamma = ConvTestFixture.Ones(3);
        using Tensor beta = new Tensor(ConvTestFixture.Cpu, DType.Float32, 3);
        beta.SetElementsAsFloat(new float[] { 0.5f, 0.5f, 0.5f });
        using Tensor output = SpatialOps.ChannelAffine(input, gamma, beta);
        Assert.All(output.GetElementsAsFloat((int)output.ElementCount()), v => Assert.Equal(1.5f, v));
        Assert.True(gamma.IsOwnerExclusive());
        Assert.True(beta.IsOwnerExclusive());
    }

    [Theory]
    [MemberData(nameof(GapCases))]
    public void GlobalAvgPool_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor y = SpatialOps.GlobalAvgPool(null, input);
        ConvTestFixture.AssertClose(c, y);
        Assert.Equal(ConvTestFixture.Longs(c, "output_shape"), y.Sizes.ToArray());
    }

    [Theory]
    [MemberData(nameof(GapCases))]
    public void GlobalAvgPool_WritesIntoProvidedResult(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor result = new Tensor(ConvTestFixture.Cpu, DType.Float32, ConvTestFixture.Longs(c, "output_shape"));
        Ops.Fill(result, float.NaN);
        Tensor y = SpatialOps.GlobalAvgPool(result, input);
        Assert.Same(result, y);
        ConvTestFixture.AssertClose(c, y);
    }

    [Fact]
    public void MaxPool2d_AcceptsNonContiguousInput()
    {
        using Tensor nhwc = new Tensor(ConvTestFixture.Cpu, DType.Float32, 1, 4, 4, 2);
        Ops.Fill(nhwc, 1f);
        using Tensor view = nhwc.Permute(0, 3, 1, 2);
        Assert.False(view.IsContiguous());
        using Tensor y = SpatialOps.MaxPool2d(null, view, 2, 2, 2, 2, 0, 0);
        Assert.Equal(new long[] { 1, 2, 2, 2 }, y.Sizes);
        Assert.All(y.GetElementsAsFloat((int)y.ElementCount()), v => Assert.Equal(1f, v));
    }
}

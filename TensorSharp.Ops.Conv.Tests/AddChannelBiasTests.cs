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

/// <summary>CPU unit tests for <see cref="ConvOps.AddChannelBias"/>.</summary>
public class AddChannelBiasTests
{
    public static IEnumerable<object[]> Cases => ConvTestFixture.CaseNames("add_channel_bias");

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using Tensor input = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor bias = ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"));
        using Tensor y = ConvOps.AddChannelBias(input, bias);
        ConvTestFixture.AssertClose(c, y);
    }

    [Fact]
    public void AcceptsNonContiguousInput()
    {
        using Tensor nhwc = new Tensor(ConvTestFixture.Cpu, DType.Float32, 1, 2, 2, 2);
        nhwc.SetElementsAsFloat(new float[] { 1, 10, 2, 20, 3, 30, 4, 40 });
        using Tensor nchwView = nhwc.Permute(0, 3, 1, 2);
        Assert.False(nchwView.IsContiguous());

        using Tensor bias = new Tensor(ConvTestFixture.Cpu, DType.Float32, 2);
        bias.SetElementsAsFloat(new float[] { 100, 200 });
        using Tensor y = ConvOps.AddChannelBias(nchwView, bias);
        Assert.Equal(new float[] { 101, 102, 103, 104, 210, 220, 230, 240 }, y.GetElementsAsFloat(8));
    }

    [Fact]
    public void RejectsChannelMismatch()
    {
        using Tensor input = ConvTestFixture.Ones(1, 4, 2, 2);
        using Tensor bias = ConvTestFixture.Ones(3);
        Assert.ThrowsAny<System.Exception>(() => ConvOps.AddChannelBias(input, bias));
    }
}

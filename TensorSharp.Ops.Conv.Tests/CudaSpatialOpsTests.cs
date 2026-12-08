// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Conv;
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Tests;

/// <summary>CUDA MaxPool2d / ChannelAffine / GAP / AddChannelBias against golden fixtures.</summary>
public class CudaSpatialOpsTests
{
    public static IEnumerable<object[]> MaxPoolCases => ConvTestFixture.CaseNames("maxpool2d");
    public static IEnumerable<object[]> AffineCases => ConvTestFixture.CaseNames("channel_affine");
    public static IEnumerable<object[]> GapCases => ConvTestFixture.CaseNames("gap");
    public static IEnumerable<object[]> BiasCases => ConvTestFixture.CaseNames("add_channel_bias");

    [CudaTheory]
    [MemberData(nameof(MaxPoolCases))]
    public void MaxPool2d_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        int[] kernel = ConvTestFixture.Ints(c, "kernel");
        int[] stride = ConvTestFixture.Ints(c, "stride");
        int[] pad = ConvTestFixture.Ints(c, "padding");
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor host = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, host);
        using Tensor y = SpatialOps.MaxPool2d(null, input, kernel[0], kernel[1], stride[0], stride[1], pad[0], pad[1]);
        CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), y.GetElementsAsFloat((int)y.ElementCount()), name);
    }

    [CudaTheory]
    [MemberData(nameof(AffineCases))]
    public void ChannelAffine_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        long channels = ConvTestFixture.Longs(c, "input_shape")[1];
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor host = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor gammaHost = ConvTestFixture.TensorFrom(c, "gamma", new[] { channels });
        using Tensor betaHost = ConvTestFixture.TensorFrom(c, "beta", new[] { channels });
        using Tensor input = CudaTestHelpers.Upload(gpu, host);
        using Tensor gamma = CudaTestHelpers.Upload(gpu, gammaHost);
        using Tensor beta = CudaTestHelpers.Upload(gpu, betaHost);
        using Tensor y = SpatialOps.ChannelAffine(input, gamma, beta);
        CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), y.GetElementsAsFloat((int)y.ElementCount()), name);
    }

    [CudaTheory]
    [MemberData(nameof(GapCases))]
    public void GlobalAvgPool_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor host = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, host);
        using Tensor y = SpatialOps.GlobalAvgPool(null, input);
        CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), y.GetElementsAsFloat((int)y.ElementCount()), name);
    }

    [CudaTheory]
    [MemberData(nameof(BiasCases))]
    public void AddChannelBias_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor host = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor biasHost = ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, host);
        using Tensor bias = CudaTestHelpers.Upload(gpu, biasHost);
        using Tensor y = ConvOps.AddChannelBias(input, bias);
        CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), y.GetElementsAsFloat((int)y.ElementCount()), name);
    }

    [CudaFact]
    public void MaxPool2d_AcceptsNonContiguousInput()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor nhwc = new Tensor(gpu, DType.Float32, 1, 4, 4, 2);
        Ops.Fill(nhwc, 1f);
        nhwc.EnsureDeviceCurrent();
        using Tensor view = nhwc.Permute(0, 3, 1, 2); // NCHW view of NHWC storage
        Assert.False(view.IsContiguous());
        using Tensor y = SpatialOps.MaxPool2d(null, view, 2, 2, 2, 2, 0, 0);
        Assert.Equal(new long[] { 1, 2, 2, 2 }, y.Sizes);
        float[] values = y.GetElementsAsFloat((int)y.ElementCount());
        Assert.All(values, v => Assert.Equal(1f, v));
    }

    [CudaFact]
    public void AddChannelBias_AcceptsNonContiguousInput()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor nhwc = new Tensor(gpu, DType.Float32, 1, 4, 4, 2);
        Ops.Fill(nhwc, 2f);
        nhwc.EnsureDeviceCurrent();
        using Tensor view = nhwc.Permute(0, 3, 1, 2);
        using Tensor bias = new Tensor(gpu, DType.Float32, 2);
        Ops.Fill(bias, 0.5f);
        bias.EnsureDeviceCurrent();
        Assert.False(view.IsContiguous());
        using Tensor y = ConvOps.AddChannelBias(view, bias);
        float[] values = y.GetElementsAsFloat((int)y.ElementCount());
        Assert.All(values, v => Assert.Equal(2.5f, v));
    }
}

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
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Tests;

/// <summary>CUDA forward path against the same golden fixtures as the CPU tests.</summary>
public class CudaConvTests
{
    public static IEnumerable<object[]> Conv2dCases => ConvTestFixture.CaseNames("conv2d");
    public static IEnumerable<object[]> Conv3dCases => ConvTestFixture.CaseNames("conv3d");
    public static IEnumerable<object[]> AlgoSweepCases => ConvTestFixture.CaseNames("conv2d", "algo_sweep");

    [CudaTheory]
    [MemberData(nameof(Conv2dCases))]
    public void Conv2d_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor inputHost = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filterHost = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, inputHost);
        using Tensor filter = CudaTestHelpers.Upload(gpu, filterHost);
        Tensor? bias = null;
        if (c.TryGetProperty("bias", out _))
        {
            using Tensor biasHost = ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"));
            bias = CudaTestHelpers.Upload(gpu, biasHost);
        }
        try
        {
            using Tensor y = ConvOps.Conv2d(input, filter, bias, ConvTestFixture.Descriptor2d(c), ConvForwardAlgo.Default);
            float[] got = y.GetElementsAsFloat((int)y.ElementCount());
            CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), got, name);
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [CudaTheory]
    [MemberData(nameof(Conv3dCases))]
    public void Conv3d_MatchesGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor inputHost = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filterHost = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, inputHost);
        using Tensor filter = CudaTestHelpers.Upload(gpu, filterHost);
        Tensor? bias = null;
        if (c.TryGetProperty("bias", out _))
        {
            using Tensor biasHost = ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"));
            bias = CudaTestHelpers.Upload(gpu, biasHost);
        }
        try
        {
            using Tensor y = ConvOps.Conv3d(input, filter, bias, ConvTestFixture.Descriptor3d(c), ConvForwardAlgo.Default);
            float[] got = y.GetElementsAsFloat((int)y.ElementCount());
            CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), got, name);
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [CudaTheory]
    [MemberData(nameof(AlgoSweepCases))]
    public void Conv2d_NamedAlgorithmsAgreeWithGolden(string name)
    {
        JsonElement c = ConvTestFixture.Case(name);
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor inputHost = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filterHost = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, inputHost);
        using Tensor filter = CudaTestHelpers.Upload(gpu, filterHost);
        Tensor? bias = null;
        if (c.TryGetProperty("bias", out _))
        {
            using Tensor biasHost = ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"));
            bias = CudaTestHelpers.Upload(gpu, biasHost);
        }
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
                CudaTestHelpers.AssertClose(expected, y.GetElementsAsFloat((int)y.ElementCount()), $"{name}/{algo}");
            }
        }
        finally
        {
            bias?.Dispose();
        }
    }

    [CudaFact]
    public void Conv2d_WritesIntoProvidedResult()
    {
        JsonElement c = ConvTestFixture.Case("conv2d_3x3_pad1");
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor inputHost = ConvTestFixture.TensorFrom(c, "input", ConvTestFixture.Longs(c, "input_shape"));
        using Tensor filterHost = ConvTestFixture.TensorFrom(c, "weight", ConvTestFixture.Longs(c, "weight_shape"));
        using Tensor biasHost = ConvTestFixture.TensorFrom(c, "bias", ConvTestFixture.Longs(c, "bias_shape"));
        using Tensor input = CudaTestHelpers.Upload(gpu, inputHost);
        using Tensor filter = CudaTestHelpers.Upload(gpu, filterHost);
        using Tensor bias = CudaTestHelpers.Upload(gpu, biasHost);
        using Tensor result = new Tensor(gpu, DType.Float32, ConvTestFixture.Longs(c, "output_shape"));
        Ops.Fill(result, float.NaN);
        result.EnsureDeviceCurrent();

        Tensor y = ConvOps.Conv2d(result, input, filter, bias, ConvTestFixture.Descriptor2d(c), ConvForwardAlgo.Default);
        Assert.Same(result, y);
        CudaTestHelpers.AssertClose(ConvTestFixture.Floats(c, "output"), y.GetElementsAsFloat((int)y.ElementCount()), c.GetProperty("name").GetString()!);
    }

    [CudaFact]
    public void Conv2d_RejectsMixedAllocators()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using CudaAllocator otherGpu = new CudaAllocator();
        using Tensor input = new Tensor(gpu, DType.Float32, 1, 2, 4, 4);
        using Tensor filter = new Tensor(otherGpu, DType.Float32, 3, 2, 3, 3);
        Ops.Fill(input, 1f);
        Ops.Fill(filter, 1f);
        input.EnsureDeviceCurrent();
        filter.EnsureDeviceCurrent();
        Assert.Throws<ArgumentException>(() =>
            ConvOps.Conv2d(input, filter, null, ConvDescriptor.Conv2d(1), ConvForwardAlgo.Default));
    }

    [CudaFact]
    public void Planning_GemmNeedsWorkspace_NoWorkspaceMarksUnsupported()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor input = new Tensor(gpu, DType.Float32, 1, 4, 8, 8);
        using Tensor filter = new Tensor(gpu, DType.Float32, 8, 4, 3, 3);
        using Tensor output = new Tensor(gpu, DType.Float32, 1, 8, 6, 6);
        Ops.Fill(input, 1f);
        Ops.Fill(filter, 1f);
        input.EnsureDeviceCurrent();
        filter.EnsureDeviceCurrent();

        long gemmBytes = ConvOps.GetConvolutionForwardWorkspaceSize(
            input, filter, output, null, ConvDescriptor.Conv2d(0), ConvForwardAlgo.Gemm);
        Assert.True(gemmBytes > 0);

        ConvAlgoPerf[] perfs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, null, ConvDescriptor.Conv2d(0), ConvAlgoPreference.NoWorkspace);
        ConvAlgoPerf gemm = Assert.Single(perfs, p => p.Algo == ConvForwardAlgo.Gemm);
        Assert.False(gemm.Supported);
        Assert.Equal("needs workspace", gemm.NotSupportedReason);
    }

    [CudaFact]
    public void Interop_ReportsKernelBuildAndSmCount()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor t = new Tensor(gpu, DType.Float32, 4);
        Ops.Fill(t, 0f);
        t.EnsureDeviceCurrent();
        Assert.True(ConvInterop.SmCount(t) > 0);
        Assert.False(string.IsNullOrWhiteSpace(ConvInterop.KernelBuild));
        Assert.NotEqual(System.IntPtr.Zero, ConvInterop.DevicePointer(t));
        ConvInterop.Synchronize(t);
    }
}

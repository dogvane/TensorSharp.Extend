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
using TensorSharp.Conv.Cuda;
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Tests;

/// <summary>
/// CUDA shapes that exercise tile / split / 3-D / kc8 paths the golden fixtures miss.
/// Correctness is checked against the CPU reference implementation.
/// </summary>
public class CudaKernelCoverageTests
{
    [CudaFact]
    public void ChooseGemmGrid_FallbackUsesSplitK_WhenTilesRejected()
    {
        // kpg=16 and m=16 reject every heuristic tile (bn/bm > 2*dim); fallback must still
        // pick split-K so a lone 64x64 block is not left with thousands of serial k-tiles.
        using CudaAllocator gpu = new CudaAllocator();
        ConvDescriptor d = ConvDescriptor.Conv2d(padding: 1);
        long[] input = { 1, 1024, 4, 4 };
        long[] filter = { 16, 1024, 3, 3 };
        long[] output = d.GetOutputDims(input, filter);
        ConvProblem p = ConvProblem.From(d, input, filter, output);
        Assert.True(p.Kpg < 32);
        Assert.True(p.OutPlane < 32);

        GemmGrid grid = CudaConvPlan.ChooseGemmGrid(gpu, p, forceSplit: 0);
        Assert.True(grid.Split > 1, $"fallback split was {grid.Split}; expected split-K parallelism.");
        Assert.Equal(64, grid.Bm);
        Assert.Equal(64, grid.Bn);
    }

    [CudaFact]
    public void ChooseGemmGrid_LargeMapHasParallelism()
    {
        // Main cost model (not the tiny-map fallback): enough blocks×split to occupy the GPU.
        using CudaAllocator gpu = new CudaAllocator();
        ConvDescriptor d = ConvDescriptor.Conv2d(padding: 1);
        long[] input = { 1, 64, 32, 32 };
        long[] filter = { 128, 64, 3, 3 };
        long[] output = d.GetOutputDims(input, filter);
        ConvProblem p = ConvProblem.From(d, input, filter, output);
        GemmGrid grid = CudaConvPlan.ChooseGemmGrid(gpu, p, forceSplit: 0);
        long blocks = (long)grid.BlocksM * grid.BlocksN * grid.Split;
        Assert.True(blocks >= 4, $"large map under-parallelized: {grid.Bm}x{grid.Bn} split={grid.Split} blocks={blocks}");
    }

    [CudaFact]
    public void NoWorkspace_PrefersImplicitGemmOverDirect_WhenDefaultNeedsScratch()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor input = new Tensor(gpu, DType.Float32, 1, 256, 28, 28);
        using Tensor filter = new Tensor(gpu, DType.Float32, 256, 256, 3, 3);
        using Tensor output = new Tensor(gpu, DType.Float32, 1, 256, 28, 28);
        Ops.Fill(input, 1f);
        Ops.Fill(filter, 1f);
        input.EnsureDeviceCurrent();
        filter.EnsureDeviceCurrent();
        ConvDescriptor d = ConvDescriptor.Conv2d(padding: 1);

        long igemmPrefer = ConvOps.GetConvolutionForwardWorkspaceSize(
            input, filter, output, null, d, ConvForwardAlgo.ImplicitGemm);
        // This shape's PreferWorkspace plan uses split-K on typical GPUs; if not, the
        // recommendation test below is still valid as long as first Supported is zero-ws.
        ConvAlgoPerf[] noWs = ConvOps.GetConvolutionForwardAlgorithm(
            input, filter, output, null, d, ConvAlgoPreference.NoWorkspace);
        Assert.True(noWs[0].Supported);
        Assert.Equal(0, noWs[0].WorkspaceBytes);
        Assert.Equal(ConvForwardAlgo.ImplicitGemm, noWs[0].Algo);
        Assert.NotEqual(ConvForwardAlgo.Direct, noWs[0].Algo);
        _ = igemmPrefer; // documented: PreferWorkspace may be > 0 while NoWorkspace advertises 0
    }

    [CudaFact]
    public void ImplicitGemm_Large2d_MatchesCpu()
    {
        CompareCudaToCpu(
            inputSizes: new long[] { 1, 32, 16, 16 },
            filterSizes: new long[] { 64, 32, 3, 3 },
            descriptor: ConvDescriptor.Conv2d(padding: 1),
            algo: ConvForwardAlgo.ImplicitGemm,
            seed: 11);
    }

    [CudaFact]
    public void ImplicitGemm_3d_MatchesCpu()
    {
        CompareCudaToCpu(
            inputSizes: new long[] { 1, 8, 4, 8, 8 },
            filterSizes: new long[] { 64, 8, 3, 3, 3 },
            descriptor: ConvDescriptor.Conv3d(padding: 1),
            algo: ConvForwardAlgo.ImplicitGemm,
            seed: 17);
    }

    [CudaFact]
    public void Direct_Kc8_MatchesCpu()
    {
        // kpg=8 picks kc8; kg=1*9 < 64 so Default is Direct.
        CompareCudaToCpu(
            inputSizes: new long[] { 1, 1, 8, 8 },
            filterSizes: new long[] { 8, 1, 3, 3 },
            descriptor: ConvDescriptor.Conv2d(padding: 1),
            algo: ConvForwardAlgo.Direct,
            seed: 23);
    }

    [CudaFact]
    public void ImplicitGemm_AcceptsMisalignedContiguousResult()
    {
        using CudaAllocator gpu = new CudaAllocator();
        const int n = 1, cin = 8, cout = 16, h = 8, w = 8;
        using Tensor input = Fill(gpu, n, cin, h, w, 0.01f);
        using Tensor filter = Fill(gpu, cout, cin, 3, 3, 0.02f);
        ConvDescriptor d = ConvDescriptor.Conv2d(padding: 1);
        long[] outDims = d.GetOutputDims(input.Sizes, filter.Sizes);
        long outElems = outDims.Aggregate(1L, (a, b) => a * b);

        using Tensor baseStorage = new Tensor(gpu, DType.Float32, outElems + 1);
        Ops.Fill(baseStorage, float.NaN);
        baseStorage.EnsureDeviceCurrent();
        using Tensor result = baseStorage.Narrow(0, 1, outElems).View(outDims);
        Assert.Equal(1, result.StorageOffset);
        Assert.True(result.IsContiguous());

        Tensor y = ConvOps.Conv2d(result, input, filter, null, d, ConvForwardAlgo.ImplicitGemm);
        Assert.Same(result, y);
        ConvInterop.Synchronize(y);

        using Tensor cpuIn = Download(input);
        using Tensor cpuW = Download(filter);
        using Tensor cpuY = ConvOps.Conv2d(cpuIn, cpuW, null, d, ConvForwardAlgo.ImplicitGemm);
        CudaTestHelpers.AssertClose(
            cpuY.GetElementsAsFloat((int)cpuY.ElementCount()),
            y.GetElementsAsFloat((int)y.ElementCount()),
            "misaligned-igemm");
    }

    private static void CompareCudaToCpu(long[] inputSizes, long[] filterSizes, ConvDescriptor descriptor,
        ConvForwardAlgo algo, int seed)
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor hostIn = Random(ConvTestFixture.Cpu, inputSizes, seed);
        using Tensor hostW = Random(ConvTestFixture.Cpu, filterSizes, seed + 1);
        using Tensor cpuY = inputSizes.Length == 4
            ? ConvOps.Conv2d(hostIn, hostW, null, descriptor, ConvForwardAlgo.Direct)
            : ConvOps.Conv3d(hostIn, hostW, null, descriptor, ConvForwardAlgo.Direct);

        using Tensor gpuIn = CudaTestHelpers.Upload(gpu, hostIn);
        using Tensor gpuW = CudaTestHelpers.Upload(gpu, hostW);
        using Tensor gpuY = inputSizes.Length == 4
            ? ConvOps.Conv2d(gpuIn, gpuW, null, descriptor, algo)
            : ConvOps.Conv3d(gpuIn, gpuW, null, descriptor, algo);

        CudaTestHelpers.AssertClose(
            cpuY.GetElementsAsFloat((int)cpuY.ElementCount()),
            gpuY.GetElementsAsFloat((int)gpuY.ElementCount()),
            $"{algo}/{string.Join("x", inputSizes)}");
    }

    private static Tensor Random(IAllocator allocator, long[] sizes, int seed)
    {
        Tensor t = new Tensor(allocator, DType.Float32, sizes);
        var rng = new Random(seed);
        float[] values = new float[t.ElementCount()];
        for (int i = 0; i < values.Length; i++)
            values[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        t.SetElementsAsFloat(values);
        return t;
    }

    private static Tensor Fill(CudaAllocator gpu, long d0, long d1, long d2, long d3, float value)
    {
        Tensor t = new Tensor(gpu, DType.Float32, d0, d1, d2, d3);
        Ops.Fill(t, value);
        t.EnsureDeviceCurrent();
        return t;
    }

    private static Tensor Download(Tensor device)
    {
        float[] values = device.GetElementsAsFloat((int)device.ElementCount());
        Tensor host = new Tensor(ConvTestFixture.Cpu, DType.Float32, device.Sizes.ToArray());
        host.SetElementsAsFloat(values);
        return host;
    }
}

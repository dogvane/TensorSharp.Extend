// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp;
using TensorSharp.Conv;
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Tests;

/// <summary>
/// Regressions for the pre-commit review findings (SpatialOps validation, comparator NaN
/// blindness, empty CUDA launches, GetOutputDims truncation).
/// </summary>
public class ConvReviewRegressionTests
{
    [Fact]
    public void AssertClose_FailsWhenActualIsNaNButExpectedIsFinite()
    {
        Exception ex = Assert.ThrowsAny<Exception>(() =>
            ConvTestFixture.AssertClose(new float[] { 1f, 2f, 3f, 4f }, new float[] { 1f, float.NaN, 3f, 4f }, "nan-actual"));
        Assert.Contains("NaN", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AssertClose_FailsWhenExpectedIsNaNButActualIsFinite()
    {
        Assert.ThrowsAny<Exception>(() =>
            ConvTestFixture.AssertClose(new float[] { 1f, float.NaN }, new float[] { 1f, 2f }, "nan-expected"));
    }

    [Fact]
    public void AssertClose_AcceptsMatchingNaNs()
    {
        ConvTestFixture.AssertClose(new float[] { 1f, float.NaN }, new float[] { 1f, float.NaN }, "nan-both");
    }

    [Fact]
    public void GlobalAvgPool_RejectsNonFloat32()
    {
        using Tensor input = new Tensor(ConvTestFixture.Cpu, DType.Float16, 1, 2, 2, 2);
        Assert.Throws<NotSupportedException>(() => SpatialOps.GlobalAvgPool(null, input));
    }

    [Fact]
    public void MaxPool2d_RejectsNonPositiveKernelStrideAndNegativePadding()
    {
        using Tensor input = ConvTestFixture.Ones(1, 1, 4, 4);
        Assert.Throws<ArgumentOutOfRangeException>(() => SpatialOps.MaxPool2d(null, input, 0, 2, 1, 1, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpatialOps.MaxPool2d(null, input, -2, 2, 1, 1, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpatialOps.MaxPool2d(null, input, 2, 2, 0, 1, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpatialOps.MaxPool2d(null, input, 2, 2, 1, 1, -1, 0));
    }

    [Fact]
    public void GetOutputDims_RejectsWhenWindowDoesNotFitEvenIfTruncationYieldsPositive()
    {
        // 3x3 input, 4x4 kernel, stride 2: (3-4)/2+1 truncates to 1, but no full window fits.
        ConvDescriptor d = ConvDescriptor.Conv2d(padH: 0, padW: 0, strideH: 2, strideW: 2, dilationH: 1, dilationW: 1);
        Assert.Throws<ArgumentException>(() =>
            d.ValidateShapes(new long[] { 1, 1, 3, 3 }, new long[] { 1, 1, 4, 4 }));
    }

    [CudaFact]
    public void Conv2d_EmptyBatch_ProducesEmptyOutput_OnCuda()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor input = new Tensor(gpu, DType.Float32, 0, 2, 4, 4);
        using Tensor filter = new Tensor(gpu, DType.Float32, 3, 2, 3, 3);
        Ops.Fill(filter, 1f);
        filter.EnsureDeviceCurrent();
        using Tensor y = ConvOps.Conv2d(input, filter, null, ConvDescriptor.Conv2d(1), ConvForwardAlgo.Default);
        Assert.Equal(new long[] { 0, 3, 4, 4 }, y.Sizes);
        Assert.Equal(0, y.ElementCount());
    }

    [CudaFact]
    public void SpatialOps_EmptyBatch_ProducesEmptyOutput_OnCuda()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor input = new Tensor(gpu, DType.Float32, 0, 2, 4, 4);
        using Tensor gap = SpatialOps.GlobalAvgPool(null, input);
        Assert.Equal(new long[] { 0, 2 }, gap.Sizes);
        Assert.Equal(0, gap.ElementCount());

        using Tensor pooled = SpatialOps.MaxPool2d(null, input, 2, 2, 2, 2, 0, 0);
        Assert.Equal(new long[] { 0, 2, 2, 2 }, pooled.Sizes);
        Assert.Equal(0, pooled.ElementCount());
    }

    [CudaFact]
    public void GlobalAvgPool_RejectsRankAbove5_OnCuda()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor input = new Tensor(gpu, DType.Float32, 1, 2, 2, 2, 2, 2);
        Ops.Fill(input, 1f);
        input.EnsureDeviceCurrent();
        Assert.Throws<NotSupportedException>(() => SpatialOps.GlobalAvgPool(null, input));
    }

    [CudaFact]
    public void MaxPool2d_RejectsRankOtherThan4_OnCuda()
    {
        using CudaAllocator gpu = new CudaAllocator();
        using Tensor input5 = new Tensor(gpu, DType.Float32, 1, 2, 2, 2, 2);
        Ops.Fill(input5, 1f);
        input5.EnsureDeviceCurrent();
        Assert.Throws<NotSupportedException>(() => SpatialOps.MaxPool2d(null, input5, 2, 2, 1, 1, 0, 0));
    }
}

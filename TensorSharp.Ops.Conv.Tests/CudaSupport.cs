// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp;
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Tests;

/// <summary>
/// Whether a <see cref="CudaAllocator"/> can be constructed (driver + CUDA 13 cuBLAS).
/// <see cref="CudaDevice.IsAvailable"/> alone is not enough: a CUDA 12 host still loads
/// nvcuda but fails in <c>cublasCreate</c> looking for cublas64_13.
/// </summary>
internal static class CudaTestGate
{
    private static readonly Lazy<(bool Ok, string? Skip)> Probe = new(RunProbe);

    public static string? SkipReason => Probe.Value.Ok ? null : Probe.Value.Skip;

    private static (bool Ok, string? Skip) RunProbe()
    {
        if (!CudaDevice.IsAvailable())
            return (false, CudaDevice.UnavailableReason ?? "CUDA is not available.");
        try
        {
            using CudaAllocator allocator = new CudaAllocator();
            return (true, null);
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException
                                       or TypeInitializationException)
        {
            return (false, $"CUDA allocator unavailable: {ex.GetBaseException().Message}");
        }
    }
}

/// <summary>xUnit Fact that skips when CUDA (including CUDA 13 cuBLAS) cannot run.</summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class CudaFactAttribute : FactAttribute
{
    public CudaFactAttribute()
    {
        if (CudaTestGate.SkipReason is string skip)
            Skip = skip;
    }
}

/// <summary>xUnit Theory that skips when CUDA (including CUDA 13 cuBLAS) cannot run.</summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class CudaTheoryAttribute : TheoryAttribute
{
    public CudaTheoryAttribute()
    {
        if (CudaTestGate.SkipReason is string skip)
            Skip = skip;
    }
}

internal static class CudaTestHelpers
{
    /// <summary>F32 CUDA vs golden: allow a slightly wider absolute window than the CPU path.</summary>
    public const float AbsTol = 2e-5f;
    public const float RelTol = 2e-5f;

    public static Tensor Upload(CudaAllocator gpu, Tensor host)
    {
        Tensor device = new Tensor(gpu, host.ElementType, host.Sizes);
        device.SetElementsAsFloat(host.GetElementsAsFloat((int)host.ElementCount()));
        device.EnsureDeviceCurrent();
        return device;
    }

    public static void AssertClose(float[] expected, float[] actual, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            bool expectedNan = float.IsNaN(expected[i]);
            bool actualNan = float.IsNaN(actual[i]);
            if (expectedNan || actualNan)
            {
                if (expectedNan != actualNan)
                    Assert.Fail($"{name}[{i}]: got {actual[i]}, expected {expected[i]} (NaN mismatch).");
                continue;
            }

            double diff = Math.Abs((double)actual[i] - expected[i]);
            double scale = Math.Max(1e-6, Math.Abs((double)expected[i]));
            double rel = diff / scale;
            if (diff > AbsTol && rel > RelTol)
                Assert.Fail($"{name}[{i}]: got {actual[i]}, expected {expected[i]} (abs {diff:g}, rel {rel:g}).");
        }
    }
}

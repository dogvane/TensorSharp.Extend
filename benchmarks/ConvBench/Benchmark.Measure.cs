// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using TensorSharp;
using TensorSharp.Conv;
using TensorSharp.Cpu;
using TensorSharp.Cuda;

namespace ConvBench;

internal sealed partial class Benchmark
{
    private string Describe(ShapeResult result)
    {
        StringBuilder sb = new StringBuilder();
        sb.Append('[').Append(result.Index).Append("] ").Append(result.Shape);
        foreach (RunResult run in result.Runs)
        {
            sb.Append(" | ").Append(run.Implementation).Append(' ');
            if (run.Failure != null)
            {
                sb.Append("not run: ").Append(run.Failure);
                continue;
            }
            sb.Append(run.MedianMs.ToString("0.000", CultureInfo.InvariantCulture)).Append("ms");
            if (run.Implementation == "ours:auto" || run.Implementation.StartsWith("cudnn", StringComparison.Ordinal))
                sb.Append(" (").Append(run.Detail).Append(") err ").Append(run.MaxAbsError.ToString("0.0E0", CultureInfo.InvariantCulture));
            if (!run.Passed)
                sb.Append(" WRONG");
        }
        RunResult? ours = result.Runs.FirstOrDefault(r => r.Implementation == "ours:auto" && r.Failure == null);
        RunResult? cudnn = result.Runs.FirstOrDefault(r => r.Implementation == "cudnn:default" && r.Failure == null);
        if (ours != null && cudnn != null && cudnn.MedianMs > 0)
            sb.Append(" | ours/cuDNN ").Append((ours.MedianMs / cudnn.MedianMs).ToString("0.00", CultureInfo.InvariantCulture)).Append('x');
        return sb.ToString();
    }

    /// <summary>One implementation set up for a shape: what to run, and what it measured.</summary>
    private sealed class Implementation
    {
        public required string Name { get; init; }
        public required string Detail { get; init; }
        public required Action Run { get; init; }
        /// <summary>Operands rounded to F16: checked against a looser tolerance.</summary>
        public bool Half { get; init; }
        /// <summary>What the run needs until the shape is done measuring.</summary>
        public Tensor? Workspace { get; init; }
        public Cudnn.Plan? Plan { get; init; }
        public string? Failure { get; set; }
        public List<double> Samples { get; } = new List<double>();
        public double MaxAbsError { get; private set; }
        public double MaxRelError { get; private set; }
        public bool Passed { get; private set; } = true;

        public void Check(float[] got, float[] reference, double referenceScale)
        {
            double maxAbs = 0;
            for (int i = 0; i < got.Length; i++)
                maxAbs = Math.Max(maxAbs, Math.Abs((double)got[i] - reference[i]));
            MaxAbsError = maxAbs;
            MaxRelError = maxAbs / Math.Max(1e-6, referenceScale);
            Passed = MaxRelError <= (Half ? HalfRelativeTolerance : ExactRelativeTolerance);
        }

        public RunResult Result(double multiplyAdds)
        {
            double median = 0;
            if (Samples.Count > 0)
            {
                double[] sorted = Samples.Order().ToArray();
                median = (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
            }
            return new RunResult
            {
                Implementation = Name,
                Detail = Detail,
                MedianMs = median,
                TeraMultiplyAddsPerSecond = median > 0 ? multiplyAdds / (median / 1000) / 1e12 : 0,
                MaxAbsError = MaxAbsError,
                MaxRelError = MaxRelError,
                Passed = Passed,
                Failure = Failure,
            };
        }
    }

    private ShapeResult Measure(ConvCase shape, int index, CudaAllocator gpu, CpuAllocator cpu, Cudnn.Handle? cudnn)
    {
        long[] xDims = shape.InputDims, wDims = shape.FilterDims, yDims = shape.OutputDims;
        int xCount = checked((int)Product(xDims)), wCount = checked((int)Product(wDims)), yCount = checked((int)Product(yDims));
        Random rng = new Random(7919 * index + 1);
        float[] x = Normal(rng, xCount), w = Normal(rng, wCount);

        using Tensor gx = HostFilled(gpu, x, xDims);
        using Tensor gw = HostFilled(gpu, w, wDims);
        using Tensor gy = new Tensor(gpu, DType.Float32, yDims);
        ConvInterop.EnsureDeviceCurrent(gx);
        ConvInterop.EnsureDeviceCurrent(gw);

        // The reference: the CPU handler of the same op, which accumulates in double.
        float[] reference;
        using (Tensor cx = HostFilled(cpu, x, xDims))
        using (Tensor cw = HostFilled(cpu, w, wDims))
        using (Tensor cy = new Tensor(cpu, DType.Float32, yDims))
        {
            OpRegistry.Invoke(shape.Rank == 3 ? ConvOps.Conv3dOpName : ConvOps.Conv2dOpName, cy, cx, cw, null,
                shape.Descriptor(), ConvForwardAlgo.Default);
            reference = cy.GetElementsAsFloat(yCount);
        }
        double referenceScale = reference.Max(v => Math.Abs((double)v));

        List<Implementation> implementations = new List<Implementation>();
        AddPackImplementations(implementations, shape, gx, gw, gy);
        if (cudnn != null)
            AddCudnnImplementations(implementations, shape, cudnn, gx, gw, gy);

        // Warm up by time, not by count: a GPU coming out of idle (after the CPU reference) runs
        // at a fraction of its clocks. Then time the implementations round-robin, so a clock or
        // power drift over the shape lands on all of them alike.
        for (int i = 0; i < implementations.Count; i++)
        {
            Implementation implementation = implementations[i];
            if (implementation.Failure != null)
                continue;
            try
            {
                ConvInterop.EnsureDeviceCurrent(gy);
                Stopwatch busy = Stopwatch.StartNew();
                for (int run = 0; run < options.Warmup || busy.ElapsedMilliseconds < options.WarmupMilliseconds; run++)
                    implementation.Run();
                ConvInterop.Synchronize(gy);
            }
            catch (Exception ex) when (IsFailure(ex))
            {
                implementation.Failure = ex.Message;
            }
        }

        IntPtr stream = ConvInterop.Stream(gy);
        using ConvInterop.GpuTimer timer = new ConvInterop.GpuTimer(stream);
        for (int iteration = 0; iteration < options.Iterations; iteration++)
        {
            foreach (Implementation implementation in implementations.Where(i => i.Failure == null))
            {
                try
                {
                    timer.Start();
                    implementation.Run();
                    implementation.Samples.Add(timer.Stop());
                }
                catch (Exception ex) when (IsFailure(ex))
                {
                    implementation.Failure = ex.Message;
                    implementation.Samples.Clear();
                }
            }
        }

        // Each implementation once more on its own, read back and checked against the reference.
        foreach (Implementation implementation in implementations.Where(i => i.Failure == null))
        {
            try
            {
                implementation.Run();
                ConvInterop.Synchronize(gy);
                ConvInterop.MarkDeviceModified(gy);
                implementation.Check(gy.GetElementsAsFloat(yCount), reference, referenceScale);
            }
            catch (Exception ex) when (IsFailure(ex))
            {
                implementation.Failure = ex.Message;
            }
        }

        foreach (Implementation implementation in implementations)
            implementation.Workspace?.Dispose();

        return new ShapeResult
        {
            Group = shape.Group,
            Index = index,
            Shape = shape.ToString(),
            Batch = shape.N,
            InChannels = shape.C,
            OutChannels = shape.K,
            Rank = shape.Rank,
            InputDims = xDims,
            Kernel = shape.Kernel.Select(v => (long)v).ToArray(),
            Stride = shape.Stride.Select(v => (long)v).ToArray(),
            Padding = shape.Pad.Select(v => (long)v).ToArray(),
            Dilation = shape.Dilation.Select(v => (long)v).ToArray(),
            Groups = shape.Groups,
            MultiplyAdds = shape.MultiplyAdds,
            Runs = implementations.Select(i => i.Result(shape.MultiplyAdds)).ToList(),
        };
    }

    private void AddPackImplementations(List<Implementation> implementations, ConvCase shape, Tensor gx, Tensor gw, Tensor gy)
    {
        ConvDescriptor descriptor = shape.Descriptor();
        string opName = shape.Rank == 3 ? ConvOps.Conv3dOpName : ConvOps.Conv2dOpName;
        foreach (string name in Order.Where(options.Algorithms.Contains))
        {
            ConvForwardAlgo algo = name switch
            {
                "auto" => ConvForwardAlgo.Default,
                "igemm" => ConvForwardAlgo.ImplicitGemm,
                "direct" => ConvForwardAlgo.Direct,
                _ => ConvForwardAlgo.Gemm,
            };
            bool half = name == "gemm-half";
            ConvDescriptor planned = half ? descriptor.WithMathType(ConvMathType.TensorOpAllowConversion) : descriptor;
            implementations.Add(new Implementation
            {
                Name = "ours:" + name,
                Detail = DetailOf(shape, name),
                Half = half,
                Run = () => OpRegistry.Invoke(opName, gy, gx, gw, null, planned, algo),
            });
        }
    }

    private void AddCudnnImplementations(List<Implementation> implementations, ConvCase shape, Cudnn.Handle cudnn, Tensor gx,
        Tensor gw, Tensor gy)
    {
        cudnn.SetStream(ConvInterop.Stream(gy));
        IntPtr xp = ConvInterop.DevicePointer(gx), wp = ConvInterop.DevicePointer(gw), yp = ConvInterop.DevicePointer(gy);
        foreach (bool half in new[] { false, true })
        {
            string name = half ? "cudnn:half" : "cudnn:default";
            try
            {
                Cudnn.Plan plan = new Cudnn.Plan(cudnn.Pointer, Ints(shape.InputDims), Ints(shape.FilterDims), Ints(shape.OutputDims),
                    shape.Pad, shape.Stride, shape.Dilation, shape.Groups, shape.Flip,
                    half ? (int)ConvMathType.TensorOpAllowConversion : (int)ConvMathType.Default);
                Cudnn.AlgoPerf[] ranking = options.CudnnFind ? plan.Find(xp, wp, yp) : plan.Heuristics();
                Cudnn.AlgoPerf best = ranking.FirstOrDefault(r => r.Status == Cudnn.StatusSuccess && r.Memory <= MaxCudnnWorkspaceBytes);
                if (best.Status != Cudnn.StatusSuccess)
                {
                    implementations.Add(new Implementation
                    {
                        Name = name, Detail = "-", Half = half, Run = () => { },
                        Failure = "cuDNN has no algorithm for this convolution"
                            + (ranking.Length > 0 ? $" ({Cudnn.ErrorString(ranking[0].Status)})" : "") + ".",
                    });
                    continue;
                }
                ulong bytes = plan.WorkspaceSize(best.Algo);
                Tensor workspace = new Tensor(gy.Allocator, DType.Float32, checked((long)((bytes + 3) / 4)));
                IntPtr workspacePointer = bytes == 0 ? IntPtr.Zero : ConvInterop.DevicePointer(workspace);
                implementations.Add(new Implementation
                {
                    Name = name, Detail = Cudnn.AlgoName(best.Algo), Half = half, Workspace = workspace, Plan = plan,
                    Run = () => plan.Run(xp, wp, yp, best.Algo, workspacePointer, bytes),
                });
            }
            catch (Exception ex) when (IsFailure(ex))
            {
                implementations.Add(new Implementation { Name = name, Detail = "-", Half = half, Run = () => { }, Failure = ex.Message });
            }
        }
    }

    private static bool IsFailure(Exception ex)
        => ex is InvalidOperationException or OverflowException or ArgumentException or NotSupportedException or ApplicationException;

    private static RunResult NotRun(string implementation, string why)
        => new RunResult { Implementation = implementation, Detail = "-", MedianMs = 0, Passed = true, Failure = why };

    private static string DetailOf(ConvCase shape, string name)
        => name switch
        {
            "auto" => shape.C / shape.Groups == 1 || (shape.C / shape.Groups) * shape.Taps < 64 ? "direct" : "implicit GEMM",
            "igemm" => "implicit GEMM",
            "direct" => "direct",
            "gemm" => "im2col + cuBLAS (F32)",
            _ => "im2col + cuBLAS (F16 tensor op)",
        };
}

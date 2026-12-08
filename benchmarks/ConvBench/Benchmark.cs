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

/// <summary>
/// The run itself: for every shape, a double-precision CPU reference, then each of the pack's
/// algorithms and cuDNN's convolution measured on the same buffers.
/// </summary>
internal sealed partial class Benchmark
{
    /// <summary>F32 accumulation against the double reference: the largest error relative to the largest value.</summary>
    private const double ExactRelativeTolerance = 1e-4;
    /// <summary>Operands rounded to F16 (tensor cores): 11 significant bits.</summary>
    private const double HalfRelativeTolerance = 2e-2;
    private const ulong MaxCudnnWorkspaceBytes = 2UL << 30;

    private static readonly string[] Order = { "auto", "igemm", "direct", "gemm", "gemm-half" };

    private readonly Options options;

    public Benchmark(Options options)
    {
        this.options = options;
    }

    public int Run()
    {
        using CudaAllocator gpu = new CudaAllocator(options.DeviceId);
        string gpuName = CudaDevice.GetDevice(options.DeviceId).ToString();
        Console.WriteLine(gpuName);
        Console.WriteLine("kernels: " + ConvInterop.KernelBuild);

        bool useCudnn = !options.NoCudnn && Cudnn.TryLoad(options.CudnnDirectory);
        uint cudnnVersion = useCudnn ? Cudnn.Version : 0;
        string cudnnSelection = options.CudnnFind ? "measured best" : "heuristic";
        Console.WriteLine(useCudnn ? $"cuDNN {Version(cudnnVersion)}, algorithm: {cudnnSelection}"
            : $"cuDNN: not used ({Cudnn.LoadFailure ?? "--no-cudnn"})");

        // The injection: this assembly's ops join TensorSharp's registry, and nothing else changes.
        ConvOps.Register();
        Console.WriteLine($"ops registered: \"{ConvOps.Conv2dOpName}\", \"{ConvOps.Conv3dOpName}\", reached through OpRegistry.Invoke");

        CpuAllocator cpu = new CpuAllocator(BlasEnum.DotNet);
        using Cudnn.Handle? cudnn = useCudnn ? new Cudnn.Handle() : null;
        List<ConvCase> shapes = SelectedShapes();
        Console.WriteLine($"{shapes.Count} shapes; {options.Iterations} timings per measurement (the median is reported); "
            + $"pack algorithms: {string.Join(", ", Order.Where(options.Algorithms.Contains))}");
        Console.WriteLine();

        List<ShapeResult> results = new List<ShapeResult>();
        int failures = 0;
        int index = 0;
        foreach (ConvCase shape in shapes)
        {
            ShapeResult result;
            try
            {
                result = Measure(shape, index++, gpu, cpu, cudnn);
            }
            catch (Exception ex)
            {
                // One impossible shape does not end the sweep: it is reported and skipped.
                Console.WriteLine($"[{index}] {shape}: not measurable: {ex.Message}");
                result = new ShapeResult
                {
                    Group = shape.Group, Index = index++, Shape = shape.ToString(), Batch = shape.N,
                    InChannels = shape.C, OutChannels = shape.K, Rank = shape.Rank, InputDims = shape.InputDims,
                    Kernel = shape.Kernel.Select(v => (long)v).ToArray(), Stride = shape.Stride.Select(v => (long)v).ToArray(),
                    Padding = shape.Pad.Select(v => (long)v).ToArray(), Dilation = shape.Dilation.Select(v => (long)v).ToArray(),
                    Groups = shape.Groups, MultiplyAdds = shape.MultiplyAdds,
                    Runs = new List<RunResult> { NotRun("all", ex.Message) },
                };
            }
            results.Add(result);
            failures += result.Runs.Count(r => !r.Passed && r.Failure == null);
            Console.WriteLine(Describe(result));
        }

        Console.WriteLine();
        Console.WriteLine(failures == 0
            ? $"verification: every implementation within tolerance of the CPU reference ({results.Count} shapes)."
            : $"verification: {failures} implementation(s) outside tolerance of the CPU reference.");

        Report.Write(OutputDirectory(), new BenchEnvironment(gpuName, ConvInterop.KernelBuild, cudnnVersion, options.Iterations, cudnnSelection),
            results, failures);
        return failures == 0 ? 0 : 1;
    }

    private List<ConvCase> SelectedShapes()
        => Shapes.All().Where(s => options.ShapeFilters.Count == 0 || options.ShapeFilters.Any(f =>
            s.Group.Equals(f, StringComparison.OrdinalIgnoreCase) || s.ToString().Contains(f, StringComparison.OrdinalIgnoreCase))).ToList();

    private static Tensor HostFilled(IAllocator allocator, float[] values, long[] sizes)
    {
        Tensor tensor = new Tensor(allocator, DType.Float32, sizes);
        tensor.SetElementsAsFloat(values);
        return tensor;
    }

    private static float[] Normal(Random rng, int count)
    {
        // The sum of four uniforms: mean 0, unit variance.
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
            values[i] = rng.NextSingle() + rng.NextSingle() + rng.NextSingle() + rng.NextSingle() - 2f;
        return values;
    }

    private static long Product(long[] values) => values.Aggregate(1L, (a, b) => a * b);

    private static int[] Ints(long[] values) => values.Select(v => checked((int)v)).ToArray();

    private static string Version(uint version)
        => $"{version / 10000}.{(version / 100) % 100}.{version % 100}";

    private string OutputDirectory()
    {
        if (!string.IsNullOrWhiteSpace(options.OutputDirectory))
            return options.OutputDirectory;
        for (DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "TensorSharp.slnx")))
                return Path.Combine(dir.FullName, "artifacts", "convbench");
        }
        return Path.Combine(AppContext.BaseDirectory, "results");
    }
}

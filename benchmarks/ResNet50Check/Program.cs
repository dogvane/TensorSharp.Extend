// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
// ResNet50Check: run TensorSharp's ResNet-50 beside the PyTorch reference dump and compare
// every layer. The reference comes from scripts/dump_resnet50_reference.py (raw float32 .bin
// per tensor plus manifests), under artifacts/resnet50 by default.
//
//   ResNet50Check [--dir DIR] [--cpu] [--algo auto|igemm|gemm|direct] [--tolerance T]
using System.Globalization;
using System.Text;
using System.Text.Json;
using TensorSharp;
using TensorSharp.Conv;
using TensorSharp.ConvNet;
using TensorSharp.Cpu;
using TensorSharp.Cuda;

internal static class Program
{
    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        string? dir = null, algoName = "auto", benchBatches = null;
        bool cpu = false;
        double tolerance = 3e-3;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--dir": dir = args[++i]; break;
                case "--cpu": cpu = true; break;
                case "--algo": algoName = args[++i]; break;
                case "--tolerance": tolerance = double.Parse(args[++i], CultureInfo.InvariantCulture); break;
                case "--bench": benchBatches = args[++i]; break;
                default: Console.Error.WriteLine($"Unknown argument '{args[i]}'"); return 2;
            }
        }

        dir ??= FindDefaultDir();
        if (dir == null)
        {
            Console.Error.WriteLine("No reference directory. Pass --dir (the output of dump_resnet50_reference.py: weights/, input.bin, activations/, logits.json).");
            return 2;
        }

        ConvForwardAlgo algo = algoName switch
        {
            "auto" => ConvForwardAlgo.Default,
            "igemm" => ConvForwardAlgo.ImplicitGemm,
            "gemm" => ConvForwardAlgo.Gemm,
            "direct" => ConvForwardAlgo.Direct,
            _ => throw new ArgumentException($"Unknown algorithm '{algoName}'."),
        };

        IAllocator allocator = cpu ? new CpuAllocator(BlasEnum.DotNet) : new CudaAllocator();
        if (!cpu)
            Console.WriteLine(CudaDevice.GetDevice(0).ToString());

        Dictionary<string, Tensor> state = LoadState(allocator, Path.Combine(dir, "weights", "manifest.json"));
        Console.WriteLine($"weights loaded: {state.Count}");

        Tensor input = LoadTensor(allocator, Path.Combine(dir, "input.bin"), new[] { 1L, 3L, 224L, 224L });
        Console.WriteLine("input [1, 3, 224, 224] loaded");

        using ResNet50 model = new ResNet50(state, algo);

        // --bench 1,8,32: forward-pass latency on this backend (skip the parity run).
        if (benchBatches != null)
        {
            if (!cpu)
                Console.WriteLine(CudaDevice.GetDevice(0).ToString());
            return BenchmarkForward(model, allocator, benchBatches, algoName);
        }

        Dictionary<string, Tensor> captured = new Dictionary<string, Tensor>();
        Tensor logits = model.Forward(input, (name, tensor) => captured.Add(name, tensor.CopyRef()));
        Console.WriteLine($"forward done, {captured.Count} layers captured");

        // The layer-by-layer comparison.
        // The manifests are written by the Python dump with lower-case keys; match them loosely.
        static JsonSerializerOptions Loose() => new JsonSerializerOptions { PropertyNameCaseInsensitive = true };

        var activations = JsonSerializer.Deserialize<List<ManifestEntry>>(File.ReadAllText(Path.Combine(dir, "activations", "manifest.json")), Loose())!;
        Console.WriteLine();
        Console.WriteLine($"{"layer",-28} {"shape",-24} {"max|d|",10} {"ref max",10} {"rel",10}  verdict");
        int failures = 0;
        foreach (ManifestEntry entry in activations)
        {
            if (!captured.TryGetValue(entry.Name, out Tensor? ours))
            {
                Console.WriteLine($"{entry.Name,-28} {"(not captured)",-24}");
                ++failures;
                continue;
            }
            float[] reference = ReadFloats(Path.Combine(dir, "activations", entry.File));
            float[] got = ours.GetElementsAsFloat((int)ours.ElementCount());
            double maxAbs = 0, refMax = 0;
            long count = Math.Min(got.Length, reference.Length);
            for (long i = 0; i < count; i++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs((double)got[i] - reference[i]));
                refMax = Math.Max(refMax, Math.Abs((double)reference[i]));
            }
            double rel = maxAbs / Math.Max(1e-9, refMax);
            bool ok = maxAbs <= Math.Max(tolerance * Math.Max(1.0, refMax), 1e-4);
            failures += ok ? 0 : 1;
            Console.WriteLine($"{entry.Name,-28} {Shape(entry.Shape),-24} {maxAbs,10:0.00E0} {refMax,10:0.00E0} {rel,10:0.00E0}  {(ok ? "ok" : "OUT OF TOLERANCE")}");
        }

        // The logits, and what the reference predicts.
        var logitsDoc = JsonSerializer.Deserialize<JsonElement>(File.ReadAllText(Path.Combine(dir, "logits.json")));
        float[] referenceLogits = logitsDoc.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        float[] oursLogits = logits.GetElementsAsFloat((int)logits.ElementCount());
        double maxAbsLogits = 0, refMaxLogits = 0;
        for (int i = 0; i < referenceLogits.Length; i++)
        {
            maxAbsLogits = Math.Max(maxAbsLogits, Math.Abs(oursLogits[i] - referenceLogits[i]));
            refMaxLogits = Math.Max(refMaxLogits, Math.Abs(referenceLogits[i]));
        }
        int[] oursTop5 = Enumerable.Range(0, oursLogits.Length).OrderByDescending(i => oursLogits[i]).Take(5).ToArray();
        var referenceTop5 = logitsDoc.GetProperty("top5").EnumerateArray().Select(e => e.GetProperty("class").GetInt32()).ToArray();
        Console.WriteLine();
        Console.WriteLine($"logits: max|d| {maxAbsLogits:0.00E0} (ref max {refMaxLogits:0.00E0}, rel {maxAbsLogits / Math.Max(1e-9, refMaxLogits):0.00E0})");
        Console.WriteLine($"top5 ours:    {string.Join(", ", oursTop5)}");
        Console.WriteLine($"top5 pytorch: {string.Join(", ", referenceTop5)}");
        bool logitsOk = oursTop5.SequenceEqual(referenceTop5) && maxAbsLogits <= Math.Max(tolerance * Math.Max(1.0, refMaxLogits), 1e-4);
        Console.WriteLine();

        string summary = failures == 0 && logitsOk
            ? $"PARITY OK: {activations.Count} layers and the logits within tolerance."
            : $"PARITY FAILED: {failures} layer(s) outside tolerance{(logitsOk ? "" : "; logits outside tolerance")}.";
        Console.WriteLine(summary);
        return failures == 0 && logitsOk ? 0 : 1;
    }

    private sealed class ManifestEntry
    {
        public string Name { get; set; } = "";
        public long[] Shape { get; set; } = Array.Empty<long>();
        public string File { get; set; } = "";
    }

    /// <summary>
    /// Forward-pass latency of the model on this backend: per batch size, busy-warm the GPU
    /// (its clocks come up over the first hundreds of milliseconds of load), then the median
    /// GPU time of <paramref name="iterations"/> forwards. Random input; weights fixed.
    /// </summary>
    private static int BenchmarkForward(ResNet50 model, IAllocator allocator, string batchesArg, string algoName)
    {
        int[] batches = batchesArg.Split(',').Select(int.Parse).ToArray();
        const int Iterations = 30;
        Console.WriteLine($"forward-pass benchmark: batches {string.Join(", ", batches)}, {Iterations} timings each (median), algo {algoName}");
        Console.WriteLine($"{"batch",-8} {"median ms",10} {"images/s",10}");
        foreach (int batch in batches)
        {
            Tensor input = new Tensor(allocator, DType.Float32, batch, 3, 224, 224);
            float[] host = new float[batch * 3 * 224 * 224];
            Random rng = new Random(1234 + batch);
            for (int i = 0; i < host.Length; i++)
                host[i] = rng.NextSingle() - 0.5f;
            input.SetElementsAsFloat(host);
            input.EnsureDeviceCurrent();

            void Forward()
            {
                using Tensor output = model.Forward(input);
            }

            // The stream the model's work runs on (from any CUDA tensor of this allocator).
            IntPtr stream = IntPtr.Zero;
            if (allocator is CudaAllocator)
                stream = ConvInterop.Stream(input);

            System.Diagnostics.Stopwatch busy = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < 3 || busy.ElapsedMilliseconds < 800; i++)
                Forward();
            if (stream != IntPtr.Zero)
                ConvInterop.Synchronize(input);

            double[] samples = new double[Iterations];
            if (stream != IntPtr.Zero)
            {
                using ConvInterop.GpuTimer timer = new ConvInterop.GpuTimer(stream);
                for (int i = 0; i < Iterations; i++)
                {
                    timer.Start();
                    Forward();
                    samples[i] = timer.Stop();
                }
            }
            else
            {
                for (int i = 0; i < Iterations; i++)
                {
                    System.Diagnostics.Stopwatch wall = System.Diagnostics.Stopwatch.StartNew();
                    Forward();
                    samples[i] = wall.Elapsed.TotalMilliseconds;
                }
            }
            Array.Sort(samples);
            double median = (samples[(Iterations - 1) / 2] + samples[Iterations / 2]) / 2;
            Console.WriteLine($"{batch,-8} {median,10:0.00} {batch * 1000.0 / median,10:0.0}");
        }
        return 0;
    }

    private static string? FindDefaultDir()
    {
        for (DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "artifacts", "resnet50");
            if (File.Exists(Path.Combine(candidate, "input.bin")))
                return candidate;
        }
        return null;
    }

    private static Dictionary<string, Tensor> LoadState(IAllocator allocator, string manifestPath)
    {
        Dictionary<string, Tensor> state = new Dictionary<string, Tensor>();
        var entries = JsonSerializer.Deserialize<List<ManifestEntry>>(File.ReadAllText(manifestPath), new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        foreach (ManifestEntry entry in entries)
            state.Add(entry.Name, LoadTensor(allocator, Path.Combine(Path.GetDirectoryName(manifestPath)!, entry.File), entry.Shape));
        return state;
    }

    private static Tensor LoadTensor(IAllocator allocator, string path, long[] shape)
    {
        float[] values = ReadFloats(path);
        long elements = shape.Aggregate(1L, (a, b) => a * b);
        if (values.LongLength != elements)
            throw new InvalidDataException($"{path}: {values.LongLength} values, the manifest says {elements} ({string.Join("x", shape)}).");
        Tensor tensor = new Tensor(allocator, DType.Float32, shape);
        tensor.SetElementsAsFloat(values);
        tensor.EnsureDeviceCurrent();
        return tensor;
    }

    private static float[] ReadFloats(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, values.Length * sizeof(float));
        return values;
    }

    private static string Shape(long[] shape) => string.Join("x", shape);
}

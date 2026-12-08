// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Globalization;
using System.Text;
using TensorSharp.Conv;
using TensorSharp.Cpu;
using TensorSharp.Cuda;

namespace ConvBench;

internal sealed class Options
{
    public bool Verify { get; set; } = true;
    public bool Bench { get; set; } = true;
    /// <summary>Comma-separated substrings; a shape runs when its description contains any of them.</summary>
    public List<string> ShapeFilters { get; } = new();
    public int Iterations { get; set; } = 30;
    public int Warmup { get; set; } = 5;
    /// <summary>Every implementation first runs until the GPU has been busy this long: a GPU
    /// coming out of idle (after the CPU reference, say) runs at a fraction of its clocks.</summary>
    public int WarmupMilliseconds { get; set; } = 400;
    public string? CudnnDirectory { get; set; }
    public bool NoCudnn { get; set; }
    /// <summary>Take cuDNN's measured-best algorithm (cudnnFindConvolutionForwardAlgorithm) instead of its heuristic's first.</summary>
    public bool CudnnFind { get; set; }
    public HashSet<string> Algorithms { get; } = new(StringComparer.OrdinalIgnoreCase) { "auto", "igemm", "direct", "gemm", "gemm-half" };
    public string? OutputDirectory { get; set; }
    public int DeviceId { get; set; }

    public static Options Parse(string[] args)
    {
        Options options = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            string? Next()
            {
                if (i + 1 >= args.Length)
                    throw new ArgumentException($"{arg} needs a value.");
                return args[++i];
            }
            switch (arg)
            {
                case "--verify-only": options.Bench = false; break;
                case "--bench-only": options.Verify = false; break;
                case "--shapes": options.ShapeFilters.AddRange(Next()!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)); break;
                case "--iters": options.Iterations = int.Parse(Next()!, CultureInfo.InvariantCulture); break;
                case "--warmup": options.Warmup = int.Parse(Next()!, CultureInfo.InvariantCulture); break;
                case "--warmup-ms": options.WarmupMilliseconds = int.Parse(Next()!, CultureInfo.InvariantCulture); break;
                case "--cudnn-dir": options.CudnnDirectory = Next(); break;
                case "--no-cudnn": options.NoCudnn = true; break;
                case "--cudnn-find": options.CudnnFind = true; break;
                case "--algorithms": options.Algorithms.Clear(); options.Algorithms.UnionWith(Next()!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)); break;
                case "--out": options.OutputDirectory = Next(); break;
                case "--device": options.DeviceId = int.Parse(Next()!, CultureInfo.InvariantCulture); break;
                case "-h": case "--help": Console.WriteLine(Help); Environment.Exit(0); break;
                default: throw new ArgumentException($"Unknown argument '{arg}'.\n{Help}");
            }
        }
        return options;
    }

    private const string Help = """
        ConvBench: TensorSharp.Ops.Conv's convolution ops against cuDNN.

          --verify-only            correctness only (every algorithm against a double CPU reference)
          --bench-only             timing only
          --shapes a,b             only the shapes whose description contains a, b, ... (or a group name:
                                   yolox, batch, resolution, channels, kernel, stride-padding, groups,
                                   first-layer, vae, odd, 3d)
          --algorithms a,b         of auto, igemm, direct, gemm, gemm-half (the GEMM algorithm with
                                   CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION)
          --iters N                timings per measurement, median taken (30)
          --warmup-ms N           busy time before each measurement, for the GPU's clocks (400)
          --cudnn-dir DIR          folder holding cudnn64_9.dll (default: ExternalProjects/cudnn/bin/x64)
          --no-cudnn               the pack alone
          --cudnn-find             cuDNN's measured-best algorithm instead of its heuristic's first
          --out DIR                report folder (default: artifacts/convbench under the repository root)
          --device N               CUDA device (0)
        """;
}

internal static class Program
{
    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        Options options;
        try
        {
            options = Options.Parse(args);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine(ex.Message);
            return 2;
        }
        try
        {
            return new Benchmark(options).Run();
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine(ex);
            return 3;
        }
    }
}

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
using System.Text.Json;

namespace ConvBench;

/// <summary>One measured implementation of one convolution.</summary>
internal sealed class RunResult
{
    public required string Implementation { get; init; }
    /// <summary>What ran: the algorithm the dispatcher chose, a named algorithm, or cuDNN's algorithm.</summary>
    public required string Detail { get; init; }
    public required double MedianMs { get; init; }
    public double TeraMultiplyAddsPerSecond { get; init; }
    /// <summary>The largest absolute difference from the double-precision CPU reference.</summary>
    public double MaxAbsError { get; init; }
    /// <summary>That difference relative to the largest reference value.</summary>
    public double MaxRelError { get; init; }
    public required bool Passed { get; init; }
    /// <summary>Why it did not run, when it did not.</summary>
    public string? Failure { get; init; }
}

internal sealed class ShapeResult
{
    public required string Group { get; init; }
    public required int Index { get; init; }
    public required string Shape { get; init; }
    public required int Batch { get; init; }
    public required int InChannels { get; init; }
    public required int OutChannels { get; init; }
    public required int Rank { get; init; }
    public required long[] InputDims { get; init; }
    public required long[] Kernel { get; init; }
    public required long[] Stride { get; init; }
    public required long[] Padding { get; init; }
    public required long[] Dilation { get; init; }
    public required int Groups { get; init; }
    public required double MultiplyAdds { get; init; }
    public required List<RunResult> Runs { get; init; }
}

/// <summary>
/// The report of one run: a JSON record of every measurement, and a Markdown summary of
/// what a reader wants first (the default algorithm against cuDNN, shape by shape).
/// </summary>
internal static class Report
{
    public static void Write(string directory, BenchEnvironment environment, List<ShapeResult> results, int verificationFailures)
    {
        Directory.CreateDirectory(directory);
        string stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        string json = Path.Combine(directory, $"convbench_{stamp}.json");
        string markdown = Path.Combine(directory, $"convbench_{stamp}.md");
        File.WriteAllText(json, JsonSerializer.Serialize(new Document { Environment = environment, VerificationFailures = verificationFailures, Shapes = results },
            new JsonSerializerOptions { WriteIndented = true, IncludeFields = true }));
        File.WriteAllText(markdown, Markdown(environment, results, verificationFailures), new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(directory, "latest.md"), Markdown(environment, results, verificationFailures), new UTF8Encoding(false));
        File.Copy(json, Path.Combine(directory, "latest.json"), true);
        Console.WriteLine($"report: {markdown}");
        Console.WriteLine($"        {json}");
    }

    private sealed class Document
    {
        public BenchEnvironment? Environment { get; init; }
        public int VerificationFailures { get; init; }
        public List<ShapeResult>? Shapes { get; init; }
    }

    private static string Markdown(BenchEnvironment environment, List<ShapeResult> results, int verificationFailures)
    {
        static string Ms(RunResult? r) => r == null ? "-" : r.MedianMs.ToString("0.000", CultureInfo.InvariantCulture);
        static string Err(RunResult? r) => r == null ? "-" : r.MaxAbsError.ToString("0.0E0", CultureInfo.InvariantCulture);
        StringBuilder sb = new();
        sb.AppendLine("# TensorSharp.Ops.Conv against cuDNN");
        sb.AppendLine();
        sb.AppendLine($"- GPU: {environment.Gpu}");
        sb.AppendLine($"- Kernels: {environment.Kernels}");
        sb.AppendLine($"- cuDNN: {(environment.CudnnVersion == 0 ? "not loaded" : $"{environment.CudnnVersion / 10000}.{(environment.CudnnVersion / 100) % 100}.{environment.CudnnVersion % 100}")}");
        sb.AppendLine($"- Iterations per timing (median): {environment.Iterations}; cuDNN algorithm choice: {environment.CudnnSelection}");
        sb.AppendLine($"- Verification failures: {verificationFailures}");
        sb.AppendLine();
        sb.AppendLine("Every figure is the median GPU time of one forward convolution into a preallocated output, no bias.");
        sb.AppendLine("\"ours\" is the default dispatch; the fastest of the pack's three algorithms is listed beside it.");
        sb.AppendLine("\"err\" is the largest absolute difference from the double-precision CPU reference.");
        sb.AppendLine();
        sb.AppendLine("| # | shape | GMAC/s | ours (ms) | fastest (ms) | cuDNN (ms) | fastest / cuDNN | cuDNN algo | cuDNN half (ms) | err ours | err cuDNN |");
        sb.AppendLine("| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |");
        int index = 0;
        foreach (ShapeResult shape in results)
        {
            RunResult? ours = shape.Runs.FirstOrDefault(r => r.Implementation == "ours:auto" && r.Failure == null);
            RunResult? fastest = shape.Runs.Where(r => r.Implementation.StartsWith("ours:") && r.Failure == null && r.MedianMs > 0)
                .MinBy(r => r.MedianMs);
            RunResult? cudnn = shape.Runs.FirstOrDefault(r => r.Implementation == "cudnn:default" && r.Failure == null);
            RunResult? cudnnHalf = shape.Runs.FirstOrDefault(r => r.Implementation == "cudnn:half" && r.Failure == null);
            string ratio = fastest != null && cudnn != null && cudnn.MedianMs > 0
                ? (fastest.MedianMs / cudnn.MedianMs).ToString("0.00", CultureInfo.InvariantCulture)
                : "-";
            sb.AppendLine($"| {index++} | {shape.Shape} | {(shape.MultiplyAdds / 1e9).ToString("0.00", CultureInfo.InvariantCulture)} | {Ms(ours)} | {Ms(fastest)} | {Ms(cudnn)} | {ratio} | {cudnn?.Detail ?? "-"} | {Ms(cudnnHalf)} | {Err(ours)} | {Err(cudnn)} |");
        }

        List<(ShapeResult shape, RunResult? ours, RunResult? cudnn)> rows = results
            .Select(s => (s, ours: s.Runs.FirstOrDefault(r => r.Implementation == "ours:auto" && r.Failure == null),
                cudnn: s.Runs.FirstOrDefault(r => r.Implementation == "cudnn:default" && r.Failure == null)))
            .Where(t => t.ours != null && t.cudnn != null && t.cudnn.MedianMs > 0).ToList();
        if (rows.Count > 0)
        {
            // The geometric mean of per-shape ratios: a speedup on one shape cancels a slowdown of the same factor on another.
            double logSum = rows.Sum(t => Math.Log(t.ours!.MedianMs / t.cudnn!.MedianMs));
            double computeLogSum = rows.Where(t => t.shape.MultiplyAdds >= 1e9).Sum(t => Math.Log(t.ours!.MedianMs / t.cudnn!.MedianMs));
            int computeCount = rows.Count(t => t.shape.MultiplyAdds >= 1e9);
            sb.AppendLine();
            sb.AppendLine("Geometric mean of ours / cuDNN over the shapes above: "
                + $"{Math.Exp(logSum / rows.Count).ToString("0.00", CultureInfo.InvariantCulture)}x "
                + $"({(Math.Exp(logSum / rows.Count) <= 1 ? "faster than" : "slower than")} cuDNN)");
            if (computeCount > 0)
                sb.AppendLine($"On the compute-bound shapes (1 GMAC/s of work or more, {computeCount} of them): "
                    + $"{Math.Exp(computeLogSum / computeCount).ToString("0.00", CultureInfo.InvariantCulture)}x");
            int faster = rows.Count(t => t.ours!.MedianMs <= t.cudnn!.MedianMs);
            sb.AppendLine($"Ours at least as fast as cuDNN on {faster} of {rows.Count} shapes.");
        }
        return sb.ToString();
    }
}

/// <summary>What a report was measured on.</summary>
internal sealed record BenchEnvironment(string Gpu, string Kernels, uint CudnnVersion, int Iterations, string CudnnSelection);

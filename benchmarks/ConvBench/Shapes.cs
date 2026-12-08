// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using TensorSharp.Conv;

namespace ConvBench;

/// <summary>
/// One convolution to verify and time. The spatial arrays are slowest varying first, as
/// <see cref="ConvDescriptor"/> takes them.
/// </summary>
internal sealed class ConvCase
{
    public required string Group { get; init; }
    public required int N { get; init; }
    public required int C { get; init; }
    public required int K { get; init; }
    public required int[] Spatial { get; init; }
    public required int[] Kernel { get; init; }
    public required int[] Pad { get; init; }
    public required int[] Stride { get; init; }
    public required int[] Dilation { get; init; }
    public int Groups { get; init; } = 1;
    public bool Flip { get; init; }

    public int Rank => Spatial.Length;
    public int Taps => Kernel.Aggregate(1, (a, b) => a * b);

    public long[] InputDims => Dims(N, C, Spatial);
    public long[] FilterDims => Dims(K, C / Groups, Kernel);

    public long[] OutputDims
    {
        get
        {
            long[] output = new long[Rank + 2];
            output[0] = N;
            output[1] = K;
            for (int i = 0; i < Rank; i++)
                output[i + 2] = (Spatial[i] + 2 * Pad[i] - Dilation[i] * (Kernel[i] - 1) - 1) / Stride[i] + 1;
            return output;
        }
    }

    /// <summary>Multiply-adds of the whole convolution: what the TFLOP/s figures count (2 per).</summary>
    public double MultiplyAdds
    {
        get
        {
            double outputs = N * K;
            long[] output = OutputDims;
            for (int i = 0; i < Rank; i++)
                outputs *= output[i + 2];
            return outputs * (C / Groups) * Taps;
        }
    }

    private long[] Dims(long outer, long channels, int[] spatial)
    {
        long[] dims = new long[Rank + 2];
        dims[0] = outer;
        dims[1] = channels;
        for (int i = 0; i < Rank; i++)
            dims[i + 2] = spatial[i];
        return dims;
    }

    public ConvDescriptor Descriptor()
        => ConvDescriptor.Create(Pad, Stride, Dilation, Flip ? ConvMode.Convolution : ConvMode.CrossCorrelation)
            .WithGroupCount(Groups);

    public override string ToString()
    {
        string spatial = string.Join("x", Spatial);
        string kernel = string.Join("x", Kernel);
        string groups = Groups == C ? $" depthwise({Groups})" : Groups > 1 ? $" g{Groups}" : "";
        string stride = Stride.All(s => s == 1) ? "" : $" s{string.Join(",", Stride)}";
        string dilation = Dilation.All(d => d == 1) ? "" : $" dil{string.Join(",", Dilation)}";
        return $"N{N} C{C} {spatial} K{K} {kernel} p{string.Join(",", Pad)}{stride}{dilation}{groups}{(Flip ? " flip" : "")}";
    }
}

internal static class Shapes
{
    public static ConvCase C2(string group, int n, int c, int k, int h, int w, int kh, int kw, int ph = 0, int pw = 0,
        int sh = 1, int sw = 1, int dh = 1, int dw = 1, int groups = 1, bool flip = false)
        => new ConvCase
        {
            Group = group, N = n, C = c, K = k, Spatial = new[] { h, w }, Kernel = new[] { kh, kw }, Pad = new[] { ph, pw },
            Stride = new[] { sh, sw }, Dilation = new[] { dh, dw }, Groups = groups, Flip = flip,
        };

    public static ConvCase C3(string group, int n, int c, int k, int d, int h, int w, int kt, int kh, int kw, int pt = 0,
        int ph = 0, int pw = 0, int st = 1, int sh = 1, int sw = 1, int dt = 1, int dh = 1, int dw = 1, int groups = 1)
        => new ConvCase
        {
            Group = group, N = n, C = c, K = k, Spatial = new[] { d, h, w }, Kernel = new[] { kt, kh, kw },
            Pad = new[] { pt, ph, pw }, Stride = new[] { st, sh, sw }, Dilation = new[] { dt, dh, dw }, Groups = groups,
        };

    /// <summary>
    /// The sweep: one group per parameter that moves. YOLOX-L's sixteen conv shapes (batch 1)
    /// are the base layer set; every other group changes one thing about one of those layers.
    /// </summary>
    public static List<ConvCase> All()
    {
        List<ConvCase> shapes = new();

        // YOLOX-L's conv shapes, in network order (the stem down to the head).
        string y = "yolox";
        shapes.Add(C2(y, 1, 12, 64, 320, 320, 3, 3, 1, 1));
        shapes.Add(C2(y, 1, 64, 128, 320, 320, 3, 3, 1, 1, 2, 2));
        shapes.Add(C2(y, 1, 128, 64, 160, 160, 1, 1));
        shapes.Add(C2(y, 1, 64, 64, 160, 160, 3, 3, 1, 1));
        shapes.Add(C2(y, 1, 128, 128, 160, 160, 1, 1));
        shapes.Add(C2(y, 1, 128, 256, 160, 160, 3, 3, 1, 1, 2, 2));
        shapes.Add(C2(y, 1, 256, 128, 80, 80, 1, 1));
        shapes.Add(C2(y, 1, 128, 128, 80, 80, 3, 3, 1, 1));
        shapes.Add(C2(y, 1, 256, 256, 80, 80, 3, 3, 1, 1));
        shapes.Add(C2(y, 1, 256, 512, 80, 80, 3, 3, 1, 1, 2, 2));
        shapes.Add(C2(y, 1, 512, 256, 40, 40, 1, 1));
        shapes.Add(C2(y, 1, 256, 256, 40, 40, 3, 3, 1, 1));
        shapes.Add(C2(y, 1, 512, 512, 40, 40, 3, 3, 1, 1));
        shapes.Add(C2(y, 1, 512, 1024, 40, 40, 3, 3, 1, 1, 2, 2));
        shapes.Add(C2(y, 1, 1024, 512, 20, 20, 1, 1));
        shapes.Add(C2(y, 1, 512, 512, 20, 20, 3, 3, 1, 1));

        // Batch: the same 3x3 layer at 80x80 and at 20x20.
        foreach (int n in new[] { 2, 4, 8 })
        {
            shapes.Add(C2("batch", n, 128, 128, 80, 80, 3, 3, 1, 1));
            shapes.Add(C2("batch", n, 512, 512, 20, 20, 3, 3, 1, 1));
        }

        // Resolution: a 64 -> 128, 3x3 stride-2 layer.
        foreach (int size in new[] { 64, 128, 256, 512, 640 })
            shapes.Add(C2("resolution", 1, 64, 128, size, size, 3, 3, 1, 1, 2, 2));

        // Channels: 3x3 and 1x1 over 32x32.
        foreach (int channels in new[] { 32, 64, 128, 256, 512, 1024 })
        {
            shapes.Add(C2("channels", 1, channels, channels, 32, 32, 3, 3, 1, 1));
            shapes.Add(C2("channels", 1, channels, channels, 32, 32, 1, 1));
        }

        // Kernel: 256 channels over 64x64.
        foreach ((int kh, int kw) in new[] { (1, 1), (3, 3), (5, 5), (7, 7), (9, 9), (1, 7), (7, 1), (3, 1) })
            shapes.Add(C2("kernel", 1, 256, 256, 64, 64, kh, kw, kh / 2, kw / 2));
        shapes.Add(C2("kernel", 1, 256, 256, 64, 64, 3, 3, 2, 2, 1, 1, 2, 2));
        shapes.Add(C2("kernel", 1, 64, 64, 64, 64, 5, 5, 4, 4, 1, 1, 2, 2));

        // Stride and padding: 256 channels over 64x64.
        foreach ((int s, int p) in new[] { (1, 0), (1, 2), (2, 0), (2, 1), (3, 1), (4, 0) })
            shapes.Add(C2("stride-padding", 1, 256, 256, 64, 64, 3, 3, p, p, s, s));

        // Groups: a 256 -> 256 layer, and depthwise.
        foreach (int groups in new[] { 2, 4, 8, 32 })
            shapes.Add(C2("groups", 1, 256, 256, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, groups));
        shapes.Add(C2("groups", 1, 256, 256, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 256));
        shapes.Add(C2("groups", 1, 256, 256, 64, 64, 5, 5, 2, 2, 1, 1, 1, 1, 256));
        shapes.Add(C2("groups", 1, 64, 64, 320, 320, 3, 3, 1, 1, 1, 1, 1, 1, 64));

        // The first layers of classification and detection backbones.
        shapes.Add(C2("first-layer", 1, 3, 64, 224, 224, 7, 7, 3, 3, 2, 2));
        shapes.Add(C2("first-layer", 1, 3, 64, 640, 640, 3, 3, 1, 1, 2, 2));
        shapes.Add(C2("first-layer", 1, 64, 64, 640, 640, 3, 3, 1, 1));

        // VAE-like: many channels, small maps; one large-map layer.
        shapes.Add(C2("vae", 1, 512, 512, 32, 32, 3, 3, 1, 1));
        shapes.Add(C2("vae", 1, 512, 512, 16, 16, 3, 3, 1, 1));
        shapes.Add(C2("vae", 1, 512, 512, 64, 64, 3, 3, 1, 1));
        shapes.Add(C2("vae", 1, 128, 128, 320, 320, 3, 3, 1, 1));
        shapes.Add(C2("vae", 1, 256, 256, 7, 7, 3, 3, 1, 1));

        // torchvision ResNet-50 @ 224x224 batch 1: every distinct conv configuration,
        // in network order (stem; layer1 56x56; layer2 28x28; layer3 14x14; layer4 7x7).
        // Bottleneck: 1x1 reduce, 3x3 (s2 only in each stage's first block), 1x1 expand,
        // plus the 1x1-stride-2 downsample branch of each stage's first block.
        shapes.Add(C2("resnet50", 1, 3, 64, 224, 224, 7, 7, 3, 3, 2, 2));                  // stem
        shapes.Add(C2("resnet50", 1, 64, 64, 56, 56, 1, 1));                              // l1 conv1/conv2
        shapes.Add(C2("resnet50", 1, 64, 64, 56, 56, 3, 3, 1, 1));                        // l1 conv2
        shapes.Add(C2("resnet50", 1, 64, 256, 56, 56, 1, 1));                             // l1 conv3 + downsample
        shapes.Add(C2("resnet50", 1, 256, 64, 56, 56, 1, 1));                             // l2+ conv1
        shapes.Add(C2("resnet50", 1, 128, 128, 28, 28, 3, 3, 1, 1));                      // l2+ conv2
        shapes.Add(C2("resnet50", 1, 128, 512, 28, 28, 1, 1));                            // l2 conv3 + downsample
        shapes.Add(C2("resnet50", 1, 256, 128, 28, 28, 3, 3, 1, 1, 2, 2));                // l2 first conv2 (s2)
        shapes.Add(C2("resnet50", 1, 256, 512, 56, 56, 1, 1, 0, 0, 2, 2));               // l2 downsample (1x1 s2)
        shapes.Add(C2("resnet50", 1, 512, 128, 28, 28, 1, 1));                            // l2 b2-4 conv1
        shapes.Add(C2("resnet50", 1, 512, 256, 28, 28, 1, 1));                            // l3 conv1 (from 512)
        shapes.Add(C2("resnet50", 1, 512, 1024, 14, 14, 1, 1));                           // l3 conv3
        shapes.Add(C2("resnet50", 1, 256, 256, 14, 14, 3, 3, 1, 1, 2, 2));                // l3 first conv2 (s2)
        shapes.Add(C2("resnet50", 1, 256, 256, 14, 14, 3, 3, 1, 1));                      // l3+ conv2
        shapes.Add(C2("resnet50", 1, 1024, 256, 14, 14, 1, 1));                           // l3+ conv1
        shapes.Add(C2("resnet50", 1, 256, 1024, 14, 14, 1, 1));                           // l3 conv3
        shapes.Add(C2("resnet50", 1, 512, 1024, 28, 28, 1, 1, 0, 0, 2, 2));               // l3 downsample (1x1 s2)
        shapes.Add(C2("resnet50", 1, 1024, 512, 14, 14, 1, 1));                           // l4 conv1 (from 1024)
        shapes.Add(C2("resnet50", 1, 512, 512, 7, 7, 3, 3, 1, 1));                        // l4+ conv2
        shapes.Add(C2("resnet50", 1, 512, 2048, 7, 7, 1, 1));                             // l4 conv3 + downsample
        shapes.Add(C2("resnet50", 1, 512, 512, 14, 14, 3, 3, 1, 1, 2, 2));                // l4 conv2 (s2)
        shapes.Add(C2("resnet50", 1, 1024, 2048, 14, 14, 1, 1, 0, 0, 2, 2));              // l4 downsample (1x1 s2)
        shapes.Add(C2("resnet50", 1, 2048, 512, 7, 7, 1, 1));                             // l4+ conv1 (from 2048)

        // Large maps: several full waves of blocks.
        shapes.Add(C2("odd", 1, 256, 256, 128, 128, 3, 3, 1, 1));
        shapes.Add(C2("odd", 1, 512, 512, 128, 128, 3, 3, 1, 1));
        shapes.Add(C2("odd", 1, 1024, 1024, 32, 32, 3, 3, 1, 1));

        // Non-square maps and kernels, odd sizes.
        shapes.Add(C2("odd", 1, 64, 64, 200, 14, 3, 3, 1, 1));
        shapes.Add(C2("odd", 1, 128, 128, 127, 129, 3, 3, 1, 1));
        shapes.Add(C2("odd", 1, 64, 64, 33, 47, 3, 3, 1, 1, 2, 2));
        shapes.Add(C2("odd", 1, 27, 54, 11, 11, 3, 3, 0, 0, 3, 3));

        // 3-D: video VAE-like layers.
        shapes.Add(C3("3d", 1, 16, 32, 8, 32, 32, 3, 3, 3, 1, 1, 1));
        shapes.Add(C3("3d", 1, 128, 256, 4, 24, 24, 1, 3, 3, 0, 1, 1));
        shapes.Add(C3("3d", 1, 128, 512, 2, 32, 32, 3, 3, 3, 1, 1, 1, 2, 2, 2));
        shapes.Add(C3("3d", 1, 512, 512, 4, 16, 16, 3, 3, 3, 1, 1, 1));
        shapes.Add(C3("3d", 1, 96, 96, 16, 32, 32, 1, 3, 3, 0, 1, 1));
        shapes.Add(C3("3d", 1, 512, 512, 4, 32, 32, 3, 3, 3, 1, 1, 1));
        shapes.Add(C3("3d", 1, 96, 96, 16, 32, 32, 3, 3, 3, 1, 1, 1));
        shapes.Add(C3("3d", 1, 512, 512, 4, 16, 16, 1, 1, 1));
        shapes.Add(C3("3d", 1, 128, 128, 2, 32, 32, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 32));
        shapes.Add(C3("3d", 2, 64, 128, 7, 19, 21, 1, 3, 3, 0, 2, 2, 1, 2, 1, 1, 1, 2, 4));

        return shapes;
    }
}

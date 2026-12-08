// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using TensorSharp.Conv;

namespace TensorSharp.ConvNet
{
    /// <summary>
    /// torchvision's ResNet-50 on TensorSharp's conv ops. Layer names match the state dict
    /// (<c>conv1</c>, <c>bn1</c>, <c>layer1.0.conv1</c>, ..., <c>fc</c>), and <see cref="Forward"/>
    /// optionally captures every layer's output under those names, which is what the parity
    /// check against the PyTorch reference compares.
    /// <para>
    /// Every BatchNorm is folded at load time to the per-channel affine it computes in
    /// inference (<c>gamma = w / sqrt(var + eps)</c>, <c>beta = b - mean * gamma</c>,
    /// eps 1e-5 like torchvision), and the convolutions keep bias=False, exactly as the
    /// reference model is built. The default algorithm of the conv ops runs here; pass
    /// <see cref="ForwardOptions"/> to name one per layer.
    /// </para>
    /// </summary>
    public sealed class ResNet50 : IDisposable
    {
        public const int Classes = 1000;

        private static readonly int[] LayerBlocks = { 3, 4, 6, 3 };
        private static readonly int[] Planes = { 64, 128, 256, 512 };
        private static readonly int[] LayerSpatialStride = { 1, 2, 2, 2 };
        private static readonly int[] LayerInputChannels = { 64, 256, 512, 1024 };

        private readonly IReadOnlyDictionary<string, Tensor> state;
        private readonly Dictionary<string, Tensor> folded = new Dictionary<string, Tensor>();
        private readonly ConvForwardAlgo algo;

        /// <param name="state">The model's tensors under torchvision names. Everything stays on
        /// one allocator; the reference implementation is Float32 NCHW.</param>
        /// <param name="algo">The conv algorithm every layer runs, <see cref="ConvForwardAlgo.Default"/> to
        /// let the ops pick by shape.</param>
        public ResNet50(IReadOnlyDictionary<string, Tensor> state, ConvForwardAlgo algo = ConvForwardAlgo.Default)
        {
            this.state = state ?? throw new ArgumentNullException(nameof(state));
            this.algo = algo;

            foreach (string name in LayerNames())
            {
                if (!state.ContainsKey(name + ".weight"))
                    throw new KeyNotFoundException($"The state dict has no '{name}.weight'.");
                if (IsBatchNorm(name))
                {
                    foreach (string suffix in new[] { ".bias", ".running_mean", ".running_var" })
                    {
                        if (!state.ContainsKey(name + suffix))
                            throw new KeyNotFoundException($"The state dict has no '{name}{suffix}'.");
                    }
                }
            }
            foreach (string required in new[] { "conv1.weight", "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var", "fc.weight", "fc.bias" })
            {
                if (!state.ContainsKey(required))
                    throw new KeyNotFoundException($"The state dict has no '{required}'.");
            }
        }

        /// <summary>The names of every convolution and BatchNorm, torchvision-style.</summary>
        public static IEnumerable<string> LayerNames()
        {
            yield return "conv1";
            yield return "bn1";
            for (int layer = 0; layer < LayerBlocks.Length; layer++)
            {
                for (int block = 0; block < LayerBlocks[layer]; block++)
                {
                    string name = $"layer{layer + 1}.{block}";
                    yield return $"{name}.conv1";
                    yield return $"{name}.bn1";
                    yield return $"{name}.conv2";
                    yield return $"{name}.bn2";
                    yield return $"{name}.conv3";
                    yield return $"{name}.bn3";
                    if (block == 0)
                    {
                        yield return $"{name}.downsample.0";
                        yield return $"{name}.downsample.1";
                    }
                }
            }
        }

        /// <summary>True for the BatchNorm layers (their state holds weight, bias, running_mean, running_var).</summary>
        private static bool IsBatchNorm(string name)
            => name == "bn1" || name.EndsWith(".bn1") || name.EndsWith(".bn2") || name.EndsWith(".bn3") || name.EndsWith("downsample.1");

        /// <summary>
        /// The forward pass of inference mode. <paramref name="capture"/>, when given, receives
        /// every layer's output under torchvision-ish names (the same names the PyTorch parity
        /// dump uses). The caller owns the captured tensors and the result.
        /// <para>
        /// Every intermediate is disposed as soon as its consumer has run: a forward allocates
        /// ~60 activation tensors, and leaving them to the GC balloons the device pool and
        /// trips full collections mid-run (the difference between ~5 ms and ~30 ms a forward).
        /// Captured tensors are <see cref="Tensor.CopyRef"/> copies, so disposing the original
        /// does not disturb them.
        /// </para>
        /// </summary>
        public Tensor Forward(Tensor input, Action<string, Tensor>? capture = null)
        {
            ArgumentNullException.ThrowIfNull(input);
            ConvOps.Register();
            SpatialOps.Register();

            // One step: run f, hand the output to capture, then release the input's wrapper.
            Tensor Step(Tensor prev, Func<Tensor, Tensor> f, string? captureName)
            {
                Tensor next = f(prev);
                if (captureName != null)
                    capture?.Invoke(captureName, next);
                if (!ReferenceEquals(prev, next))
                    prev.Dispose();
                return next;
            }

            Tensor x = Conv("conv1", input, kernel: 7, stride: 2, padding: 3); // the caller's input stays alive
            capture?.Invoke("conv1", x);
            x = Step(x, t => BatchNorm("bn1", t), "bn1");
            x = Step(x, t => Ops.Relu(null, t), "relu");
            x = Step(x, t => SpatialOps.MaxPool2d(t, kernel: 3, stride: 2, padding: 1), "maxpool");

            for (int layer = 0; layer < LayerBlocks.Length; layer++)
            {
                for (int block = 0; block < LayerBlocks[layer]; block++)
                {
                    string name = $"layer{layer + 1}.{block}";
                    bool first = block == 0;
                    int spatialStride = first ? LayerSpatialStride[layer] : 1;

                    // The block input x stays alive until the residual sum has consumed it:
                    // both the main chain and the downsample branch read it.
                    Tensor y = Conv($"{name}.conv1", x, kernel: 1, stride: 1, padding: 0);
                    capture?.Invoke($"{name}.conv1", y);
                    y = Step(y, t => BatchNorm($"{name}.bn1", t), $"{name}.bn1");
                    y = Step(y, t => Ops.Relu(null, t), $"{name}.relu1");
                    y = Step(y, t => Conv($"{name}.conv2", t, kernel: 3, stride: spatialStride, padding: 1), $"{name}.conv2");
                    y = Step(y, t => BatchNorm($"{name}.bn2", t), $"{name}.bn2");
                    y = Step(y, t => Ops.Relu(null, t), $"{name}.relu2");
                    y = Step(y, t => Conv($"{name}.conv3", t, kernel: 1, stride: 1, padding: 0), $"{name}.conv3");
                    y = Step(y, t => BatchNorm($"{name}.bn3", t), $"{name}.bn3");

                    Tensor identity;
                    if (first)
                    {
                        identity = Conv($"{name}.downsample.0", x, kernel: 1, stride: spatialStride, padding: 0);
                        capture?.Invoke($"{name}.downsample.0", identity);
                        identity = Step(identity, t => BatchNorm($"{name}.downsample.1", t), $"{name}.downsample.1");
                    }
                    else
                    {
                        identity = x.CopyRef();
                    }

                    Tensor sum = Ops.Add(null, y, identity);
                    capture?.Invoke($"{name}.add", sum);
                    y.Dispose();
                    identity.Dispose();
                    x.Dispose();
                    x = Step(sum, t => Ops.Relu(null, t), $"{name}.relu3");
                }
            }

            Tensor pooled = Step(x, t => SpatialOps.GlobalAvgPool(null, t), "avgpool");
            Tensor logits = Step(pooled, t => FullyConnected("fc", t), "fc");
            return logits;
        }

        private Tensor Conv(string name, Tensor input, int kernel, int stride, int padding)
        {
            Tensor filter = state[name + ".weight"];
            return ConvOps.Conv2d(null, input, filter, null, ConvDescriptor.Conv2d(padding, stride, 1), algo);
        }

        private Tensor BatchNorm(string name, Tensor input)
        {
            if (!folded.TryGetValue(name, out Tensor? gammaBeta))
            {
                gammaBeta = FoldBatchNorm(name);
                folded.Add(name, gammaBeta);
            }
            return SpatialOps.ChannelAffinePacked(input, gammaBeta);
        }

        /// <summary>
        /// gamma = w / sqrt(var + eps), beta = b - mean * gamma, as one [2C] vector
        /// (gamma first, beta second). Computed on the host from the four weight vectors and
        /// uploaded once per layer: the elementwise ops this would need on the device (log,
        /// exp, broadcast add) mostly lack CUDA kernels here and would fold through
        /// element-by-element host round trips — and the fold runs once per layer anyway.
        /// </summary>
        private Tensor FoldBatchNorm(string name)
        {
            const float eps = 1e-5f;
            int channels = channelsOf(name);
            float[] gamma = state[name + ".weight"].GetElementsAsFloat(channels);
            float[] beta = state[name + ".bias"].GetElementsAsFloat(channels);
            float[] mean = state[name + ".running_mean"].GetElementsAsFloat(channels);
            float[] variance = state[name + ".running_var"].GetElementsAsFloat(channels);

            float[] packed = new float[2 * channels];
            for (int c = 0; c < channels; c++)
            {
                float gammaHat = gamma[c] / (MathF.Sqrt(variance[c] + eps));
                packed[c] = gammaHat;
                packed[channels + c] = beta[c] - mean[c] * gammaHat;
            }

            Tensor result = new Tensor(state[name + ".weight"].Allocator, DType.Float32, 2L * channels);
            result.SetElementsAsFloat(packed);
            result.EnsureDeviceCurrent();
            return result;
        }

        private int channelsOf(string name)
            => checked((int)state[name + ".weight"].Sizes[0]);

        private Tensor FullyConnected(string name, Tensor input)
        {
            // logits = x [N, 2048] @ W^T [2048, 1000] + b [1000]. beta = 0, so Addmm never
            // reads the src operand; the per-channel bias is a separate broadcast add
            // (addt with a [C] bias would fall through to the element-by-element CPU path).
            Tensor weight = state[name + ".weight"];
            Tensor bias = state[name + ".bias"];
            using Tensor weightT = weight.Transpose();
            using Tensor contiguous = Ops.NewContiguous(weightT);
            using Tensor zero = new Tensor(input.Allocator, DType.Float32, input.Sizes[0], contiguous.Sizes[1]);
            Ops.Fill(zero, 0f);
            zero.EnsureDeviceCurrent();
            Tensor mm = Ops.Addmm(null, 0f, zero, 1f, input, contiguous);
            Tensor logits = ConvOps.AddChannelBias(mm, bias);
            mm.Dispose();
            return logits;
        }

        public void Dispose()
        {
            foreach (Tensor tensor in folded.Values)
                tensor.Dispose();
            folded.Clear();
        }
    }
}

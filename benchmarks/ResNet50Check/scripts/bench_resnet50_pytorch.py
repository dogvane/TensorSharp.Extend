# BenchResNet50PyTorch: forward-pass latency of torchvision's ResNet-50 on this GPU, to put
# TensorSharp's ResNet50 numbers beside. The model is rebuilt from the state dict with plain
# functional calls (the same construction dump_resnet50_reference.py uses), moved to CUDA.
# Timing mirrors ConvBench's methodology: busy-warm the GPU first (its clocks come up over
# the first hundreds of milliseconds of load), then the median GPU time over many forwards.
#
# Usage (a venv with torch):
#   python bench_resnet50_pytorch.py <resnet50.pth> [--batches 1,8,32] [--iters 30] [--cudnn-benchmark]
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F


def build_model(state):
    eps = 1e-5
    layers = []

    def conv(t, name, stride, padding):
        return F.conv2d(t, state[name + ".weight"], None, stride=stride, padding=padding)

    def bn(t, name):
        return F.batch_norm(t, state[name + ".running_mean"], state[name + ".running_var"],
                            state[name + ".weight"], state[name + ".bias"], False, 0.0, eps)

    def block(t, name, stride):
        identity = t
        y = F.relu(bn(conv(t, f"{name}.conv1", 1, 0), f"{name}.bn1"))
        y = F.relu(bn(conv(y, f"{name}.conv2", stride, 1), f"{name}.bn2"))
        y = bn(conv(y, f"{name}.conv3", 1, 0), f"{name}.bn3")
        if stride != 1 or t.shape[1] != y.shape[1]:
            identity = bn(conv(t, f"{name}.downsample.0", stride, 0), f"{name}.downsample.1")
        return F.relu(y + identity)

    def forward(x):
        t = F.relu(bn(conv(x, "conv1", 2, 3), "bn1"))
        t = F.max_pool2d(t, 3, stride=2, padding=1)
        strides = {"layer1": 1, "layer2": 2, "layer3": 2, "layer4": 2}
        for layer, count in {"layer1": 3, "layer2": 4, "layer3": 6, "layer4": 3}.items():
            for block_i in range(count):
                t = block(t, f"{layer}.{block_i}", strides[layer] if block_i == 0 else 1)
        t = F.adaptive_avg_pool2d(t, 1).flatten(1)
        return F.linear(t, state["fc.weight"], state["fc.bias"])

    return forward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--batches", default="1,8,32")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--cudnn-benchmark", action="store_true",
                        help="let cuDNN autotune per shape (torch.backends.cudnn.benchmark = True)")
    args = parser.parse_args()

    print(f"torch {torch.__version__}, device cuda:0 -> {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    print(f"cudnn.benchmark = {torch.backends.cudnn.benchmark}")

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = {k: v.cuda() for k, v in state.items() if not k.endswith("num_batches_tracked")}
    forward = build_model(state)

    print(f"{'batch':<8} {'median ms':>10} {'images/s':>10}")
    for batch in [int(b) for b in args.batches.split(",")]:
        x = torch.from_numpy(
            np.random.default_rng(1234 + batch).standard_normal((batch, 3, 224, 224), dtype=np.float32)
        ).cuda()

        # Busy-warm by wall clock: the GPU's clocks come up over the first hundreds of
        # milliseconds of load; every eighth round syncs so the clock reading is fresh.
        import time
        warm_start = time.perf_counter()
        runs = 0
        while time.perf_counter() - warm_start < 0.8 or runs < 3:
            forward(x)
            runs += 1
            if runs % 8 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(args.iters):
            start.record()
            forward(x)
            stop.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(stop))
        samples.sort()
        median = (samples[(len(samples) - 1) // 2] + samples[len(samples) // 2]) / 2
        print(f"{batch:<8} {median:>10.2f} {batch * 1000.0 / median:>10.1f}")


if __name__ == "__main__":
    main()

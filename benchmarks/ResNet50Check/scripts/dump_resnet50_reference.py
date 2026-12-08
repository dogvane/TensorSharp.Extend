# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#
# TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
# DumpResNet50Reference: run torchvision's ResNet-50 on a fixed input and write everything
# the C# parity check compares against:
#   weights/     one raw float32 .bin per state-dict tensor, + manifest.json (name, shape)
#   input.bin    the [1, 3, 224, 224] float32 input, + input.json (shape)
#   activations/ one raw float32 .bin per layer output, + manifest.json (name, shape)
#   logits.json  the logits, their top-5 classes and the reference library versions
# The forward pass re-derives torchvision's ResNet-50 from the state dict with plain
# functional calls (conv2d / batch_norm / relu / max_pool2d / linear), so torchvision the
# package is not needed -- only torch, and the semantics are exactly torchvision's
# (BatchNorm eval mode, eps 1e-5, cross-correlation convolutions, NCHW).
#
# Usage (a venv with torch):
#   python dump_resnet50_reference.py <resnet50.pth> <outDir>
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F


def dump_tensor(out_dir, name, array):
    path = os.path.join(out_dir, name.replace("/", "_") + ".bin")
    array.astype(np.float32).tofile(path)
    return {"name": name, "shape": list(array.shape), "file": os.path.basename(path), "dtype": "float32"}


def main():
    weights_path, out_dir = sys.argv[1], sys.argv[2]
    weights_dir = os.path.join(out_dir, "weights")
    acts_dir = os.path.join(out_dir, "activations")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(acts_dir, exist_ok=True)

    print(f"torch {torch.__version__}")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    print(f"state dict: {len(state)} tensors")

    weight_manifest = []
    for name, tensor in state.items():
        if name.endswith("num_batches_tracked"):
            continue
        weight_manifest.append(dump_tensor(weights_dir, name, tensor.detach().cpu().contiguous().numpy()))
    with open(os.path.join(weights_dir, "manifest.json"), "w") as f:
        json.dump(weight_manifest, f, indent=1)
    print(f"weights dumped: {len(weight_manifest)}")

    # The fixed input, the same array the C# check loads.
    rng = np.random.default_rng(7919)
    x = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
    dump_tensor(out_dir, "input", x)
    print("input dumped")

    tx = torch.from_numpy(x)
    eps = 1e-5
    activations = []

    def conv(t, name, stride, padding):
        out = F.conv2d(t, state[name + ".weight"], None, stride=stride, padding=padding)
        activations.append((name, out))
        return out

    def bn(t, name):
        out = F.batch_norm(t, state[name + ".running_mean"], state[name + ".running_var"],
                           state[name + ".weight"], state[name + ".bias"], False, 0.0, eps)
        activations.append((name, out))
        return out

    def add(a, b, name):
        out = a + b
        activations.append((name, out))
        return out

    def relu(t, name):
        out = F.relu(t)
        activations.append((name, out))
        return out

    t = conv(tx, "conv1", 2, 3)
    t = bn(t, "bn1")
    t = relu(t, "relu")
    t = F.max_pool2d(t, 3, stride=2, padding=1)
    activations.append(("maxpool", t))

    blocks = {"layer1": 3, "layer2": 4, "layer3": 6, "layer4": 3}
    strides = {"layer1": 1, "layer2": 2, "layer3": 2, "layer4": 2}
    for layer, count in blocks.items():
        for block in range(count):
            name = f"{layer}.{block}"
            identity = t
            stride = strides[layer] if block == 0 else 1
            y = relu(bn(conv(t, f"{name}.conv1", 1, 0), f"{name}.bn1"), f"{name}.relu1")
            y = relu(bn(conv(y, f"{name}.conv2", stride, 1), f"{name}.bn2"), f"{name}.relu2")
            y = bn(conv(y, f"{name}.conv3", 1, 0), f"{name}.bn3")
            if block == 0:
                # conv() and bn() record the outputs under the state-dict names themselves.
                identity = conv(t, f"{name}.downsample.0", stride, 0)
                identity = bn(identity, f"{name}.downsample.1")
            t = relu(add(y, identity, f"{name}.add"), f"{name}.relu3")

    pooled = F.adaptive_avg_pool2d(t, 1).flatten(1)
    activations.append(("avgpool", pooled))
    logits = F.linear(pooled, state["fc.weight"], state["fc.bias"])
    activations.append(("fc", logits))

    act_manifest = [dump_tensor(acts_dir, name, tensor.detach().cpu().contiguous().numpy()) for name, tensor in activations]
    with open(os.path.join(acts_dir, "manifest.json"), "w") as f:
        json.dump(act_manifest, f, indent=1)
    print(f"activations dumped: {len(act_manifest)}")

    values = logits.detach().cpu().numpy()[0]
    top5 = np.argsort(values)[::-1][:5]
    with open(os.path.join(out_dir, "logits.json"), "w") as f:
        json.dump({
            "logits": [float(v) for v in values],
            "top5": [{"class": int(c), "logit": float(values[c])} for c in top5],
            "torch": torch.__version__,
        }, f, indent=1)
    print("top5:", [(int(c), round(float(values[c]), 3)) for c in top5])


if __name__ == "__main__":
    main()

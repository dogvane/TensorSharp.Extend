#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""Generate checked-in golden tensors for TensorSharp.Ops.Conv.Tests.

torch.nn.functional is only the oracle used to build Fixtures/ops-conv-reference.json;
the C# unit tests treat those numbers as expected outputs, not as a PyTorch binding.

    eng/.venv-ops-conv/Scripts/python eng/ops-conv-reference.py \\
        TensorSharp.Ops.Conv.Tests/Fixtures/ops-conv-reference.json
"""
from __future__ import annotations

import json
import platform
import sys
from typing import Any

import torch
import torch.nn.functional as F

SEED = 7919


def flat(t: torch.Tensor) -> list[float]:
    return [float(v) for v in t.detach().cpu().contiguous().reshape(-1).tolist()]


def randn(shape: tuple[int, ...], rng: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=rng, dtype=torch.float32)


def conv2d_case(
    name: str,
    rng: torch.Generator,
    *,
    n: int,
    c: int,
    k: int,
    h: int,
    w: int,
    kh: int,
    kw: int,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    post_padding: tuple[int, int] | None = None,
    dilation: tuple[int, int] = (1, 1),
    groups: int = 1,
    bias: bool = True,
    flip_weight: bool = False,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    x = randn((n, c, h, w), rng)
    weight = randn((k, c // groups, kh, kw), rng)
    b = randn((k,), rng) if bias else None
    w_run = torch.flip(weight, dims=(-2, -1)).contiguous() if flip_weight else weight
    post = post_padding if post_padding is not None else padding
    # F.pad NCHW: (W_left, W_right, H_top, H_bottom); descriptor Pad=pre, PostPad=post.
    x_run = x
    conv_padding = padding
    if post != padding:
        pl, pr = padding[1], post[1]
        pt, pb = padding[0], post[0]
        x_run = F.pad(x, (pl, pr, pt, pb))
        conv_padding = (0, 0)
    y = F.conv2d(x_run, w_run, b, stride=stride, padding=conv_padding, dilation=dilation, groups=groups)
    case: dict[str, Any] = {
        "name": name,
        "op": "conv2d",
        "mode": "convolution" if flip_weight else "cross_correlation",
        "tags": tags or [],
        "input_shape": list(x.shape),
        "weight_shape": list(weight.shape),
        "output_shape": list(y.shape),
        "stride": list(stride),
        "padding": list(padding),
        "post_padding": list(post),
        "dilation": list(dilation),
        "groups": groups,
        "input": flat(x),
        "weight": flat(weight),
        "output": flat(y),
    }
    if b is not None:
        case["bias_shape"] = list(b.shape)
        case["bias"] = flat(b)
    return case


def conv3d_case(
    name: str,
    rng: torch.Generator,
    *,
    n: int,
    c: int,
    k: int,
    d: int,
    h: int,
    w: int,
    kd: int,
    kh: int,
    kw: int,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int] = (0, 0, 0),
    post_padding: tuple[int, int, int] | None = None,
    dilation: tuple[int, int, int] = (1, 1, 1),
    groups: int = 1,
    bias: bool = True,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    x = randn((n, c, d, h, w), rng)
    weight = randn((k, c // groups, kd, kh, kw), rng)
    b = randn((k,), rng) if bias else None
    post = post_padding if post_padding is not None else padding
    x_run = x
    conv_padding = padding
    if post != padding:
        # F.pad NCDHW: (W_l,W_r, H_t,H_b, D_front,D_back)
        x_run = F.pad(
            x,
            (padding[2], post[2], padding[1], post[1], padding[0], post[0]),
        )
        conv_padding = (0, 0, 0)
    y = F.conv3d(x_run, weight, b, stride=stride, padding=conv_padding, dilation=dilation, groups=groups)
    case: dict[str, Any] = {
        "name": name,
        "op": "conv3d",
        "mode": "cross_correlation",
        "tags": tags or [],
        "input_shape": list(x.shape),
        "weight_shape": list(weight.shape),
        "output_shape": list(y.shape),
        "stride": list(stride),
        "padding": list(padding),
        "post_padding": list(post),
        "dilation": list(dilation),
        "groups": groups,
        "input": flat(x),
        "weight": flat(weight),
        "output": flat(y),
    }
    if b is not None:
        case["bias_shape"] = list(b.shape)
        case["bias"] = flat(b)
    return case


def maxpool2d_case(
    name: str,
    rng: torch.Generator,
    *,
    n: int,
    c: int,
    h: int,
    w: int,
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    tags: list[str] | None = None,
) -> dict[str, Any]:
    x = randn((n, c, h, w), rng)
    y = F.max_pool2d(x, kernel_size=kernel, stride=stride, padding=padding)
    return {
        "name": name,
        "op": "maxpool2d",
        "tags": tags or [],
        "input_shape": list(x.shape),
        "output_shape": list(y.shape),
        "kernel": list(kernel),
        "stride": list(stride),
        "padding": list(padding),
        "input": flat(x),
        "output": flat(y),
    }


def channel_affine_case(
    name: str, rng: torch.Generator, *, n: int, c: int, h: int, w: int, tags: list[str] | None = None
) -> dict[str, Any]:
    x = randn((n, c, h, w), rng)
    gamma = randn((c,), rng)
    beta = randn((c,), rng)
    y = gamma.view(1, c, 1, 1) * x + beta.view(1, c, 1, 1)
    return {
        "name": name,
        "op": "channel_affine",
        "tags": tags or [],
        "input_shape": list(x.shape),
        "output_shape": list(y.shape),
        "input": flat(x),
        "gamma": flat(gamma),
        "beta": flat(beta),
        "output": flat(y),
    }


def gap_case(
    name: str, rng: torch.Generator, *, n: int, c: int, h: int, w: int, tags: list[str] | None = None
) -> dict[str, Any]:
    x = randn((n, c, h, w), rng)
    y = F.adaptive_avg_pool2d(x, 1).flatten(1)
    return {
        "name": name,
        "op": "gap",
        "tags": tags or [],
        "input_shape": list(x.shape),
        "output_shape": list(y.shape),
        "input": flat(x),
        "output": flat(y),
    }


def add_channel_bias_case(
    name: str, rng: torch.Generator, *, n: int, c: int, h: int, w: int, tags: list[str] | None = None
) -> dict[str, Any]:
    x = randn((n, c, h, w), rng)
    bias = randn((c,), rng)
    y = x + bias.view(1, c, 1, 1)
    return {
        "name": name,
        "op": "add_channel_bias",
        "tags": tags or [],
        "input_shape": list(x.shape),
        "bias_shape": list(bias.shape),
        "output_shape": list(y.shape),
        "input": flat(x),
        "bias": flat(bias),
        "output": flat(y),
    }


def build_cases() -> list[dict[str, Any]]:
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    return [
        # --- Conv2d geometry ---
        conv2d_case(
            "conv2d_3x3_pad1",
            rng,
            n=2,
            c=4,
            k=6,
            h=8,
            w=8,
            kh=3,
            kw=3,
            padding=(1, 1),
            tags=["scalar_ok", "descriptor", "into_result", "algo_sweep"],
        ),
        conv2d_case(
            "conv2d_stride2",
            rng,
            n=1,
            c=3,
            k=5,
            h=9,
            w=11,
            kh=3,
            kw=3,
            stride=(2, 2),
            padding=(1, 1),
            tags=["per_axis", "descriptor"],
        ),
        conv2d_case(
            "conv2d_dilated",
            rng,
            n=1,
            c=4,
            k=4,
            h=10,
            w=10,
            kh=3,
            kw=3,
            dilation=(2, 2),
            padding=(2, 2),
            tags=["per_axis", "descriptor"],
        ),
        conv2d_case(
            "conv2d_uneven_stride_pad",
            rng,
            n=1,
            c=4,
            k=6,
            h=8,
            w=10,
            kh=3,
            kw=5,
            stride=(1, 2),
            padding=(1, 2),
            dilation=(1, 1),
            tags=["per_axis", "descriptor"],
        ),
        conv2d_case(
            "conv2d_groups2",
            rng,
            n=1,
            c=8,
            k=8,
            h=7,
            w=7,
            kh=3,
            kw=3,
            padding=(1, 1),
            groups=2,
            tags=["scalar_ok", "descriptor"],
        ),
        conv2d_case(
            "conv2d_depthwise",
            rng,
            n=1,
            c=6,
            k=6,
            h=8,
            w=8,
            kh=3,
            kw=3,
            padding=(1, 1),
            groups=6,
            tags=["scalar_ok", "descriptor", "algo_sweep"],
        ),
        conv2d_case(
            "conv2d_1x1_nobias",
            rng,
            n=2,
            c=5,
            k=7,
            h=4,
            w=4,
            kh=1,
            kw=1,
            bias=False,
            tags=["scalar_ok", "descriptor", "into_result"],
        ),
        conv2d_case(
            "conv2d_asymmetric_kernel",
            rng,
            n=1,
            c=3,
            k=4,
            h=6,
            w=8,
            kh=1,
            kw=3,
            padding=(0, 1),
            tags=["per_axis", "descriptor"],
        ),
        conv2d_case(
            "conv2d_flipped_convolution",
            rng,
            n=1,
            c=3,
            k=4,
            h=6,
            w=6,
            kh=3,
            kw=3,
            padding=(1, 1),
            flip_weight=True,
            tags=["descriptor"],
        ),
        conv2d_case(
            "conv2d_asymmetric_post_pad",
            rng,
            n=1,
            c=3,
            k=4,
            h=5,
            w=5,
            kh=3,
            kw=3,
            padding=(1, 0),
            post_padding=(2, 1),
            tags=["descriptor", "post_padding"],
        ),
        conv2d_case(
            "conv2d_batch4",
            rng,
            n=4,
            c=2,
            k=3,
            h=5,
            w=5,
            kh=3,
            kw=3,
            padding=(1, 1),
            tags=["scalar_ok", "descriptor"],
        ),
        # --- Conv3d ---
        conv3d_case(
            "conv3d_basic",
            rng,
            n=1,
            c=2,
            k=3,
            d=4,
            h=5,
            w=6,
            kd=2,
            kh=3,
            kw=3,
            padding=(0, 1, 1),
            tags=["per_axis", "descriptor", "into_result"],
        ),
        conv3d_case(
            "conv3d_uniform_scalar",
            rng,
            n=1,
            c=2,
            k=3,
            d=4,
            h=4,
            w=4,
            kd=3,
            kh=3,
            kw=3,
            stride=(1, 1, 1),
            padding=(1, 1, 1),
            dilation=(1, 1, 1),
            tags=["scalar_ok", "descriptor"],
        ),
        conv3d_case(
            "conv3d_stride_dilate",
            rng,
            n=1,
            c=2,
            k=2,
            d=5,
            h=6,
            w=6,
            kd=3,
            kh=3,
            kw=3,
            stride=(1, 2, 2),
            padding=(1, 1, 1),
            tags=["per_axis", "descriptor"],
        ),
        conv3d_case(
            "conv3d_groups2",
            rng,
            n=1,
            c=4,
            k=4,
            d=3,
            h=4,
            w=4,
            kd=2,
            kh=2,
            kw=2,
            padding=(0, 0, 0),
            groups=2,
            tags=["descriptor"],
        ),
        conv3d_case(
            "conv3d_asymmetric_post_pad",
            rng,
            n=1,
            c=2,
            k=2,
            d=3,
            h=4,
            w=4,
            kd=2,
            kh=2,
            kw=2,
            padding=(1, 0, 0),
            post_padding=(0, 1, 1),
            tags=["descriptor", "post_padding"],
        ),
        # --- Spatial / bias ---
        maxpool2d_case(
            "maxpool2d_3x3",
            rng,
            n=1,
            c=3,
            h=10,
            w=10,
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            tags=["scalar_ok", "per_axis", "into_result"],
        ),
        maxpool2d_case(
            "maxpool2d_2x2",
            rng,
            n=2,
            c=4,
            h=8,
            w=8,
            kernel=(2, 2),
            stride=(2, 2),
            padding=(0, 0),
            tags=["scalar_ok", "per_axis"],
        ),
        channel_affine_case("channel_affine_nchw", rng, n=2, c=5, h=4, w=4, tags=["packed"]),
        gap_case("gap_nchw", rng, n=2, c=5, h=6, w=7, tags=["into_result"]),
        add_channel_bias_case("add_channel_bias_nchw", rng, n=2, c=4, h=3, w=3, tags=[]),
    ]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out_path = sys.argv[1]
    payload = {
        "schema": "ops-conv-reference/2",
        "seed": SEED,
        "generator": "eng/ops-conv-reference.py",
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cases": build_cases(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
        f.write("\n")
    print(f"wrote {len(payload['cases'])} cases to {out_path} (torch {torch.__version__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

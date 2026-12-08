# TensorSharp.Extend

个人扩展代码：构建在 [TensorSharp](../TensorSharp)（引擎克隆）之上、**暂不合入引擎主干**的项目集合。
跨目录用 ProjectReference 引用引擎克隆里的项目（见上层 [README](../README.md)）。

## 项目

| 项目 | 内容 |
|---|---|
| `TensorSharp.Ops.Conv` | 注入式 conv2d/conv3d 算子包：cuDNN 风格 API（ConvDescriptor/ConvForwardAlgo/ConvMathType），OpRegistry 注册；CPU 双精度参考实现；CUDA ImplicitGemm / cuBLAS GEMM / Direct 三种算法；SpatialOps（maxpool2d / channel_affine / gap）与 add_channel_bias；CUDA 12.4 内核源码 + 已提交的 PTX/fatbin 基线（无 nvcc 时回退） |
| `TensorSharp.Ops.ConvNet` | ResNet-50（BatchNorm 推理期折叠进 channel_affine），层名对齐 torchvision |
| `TensorSharp.Ops.Conv.Tests` | xUnit 测试（CPU + CUDA），黄金样例 `Fixtures/ops-conv-reference.json` |
| `benchmarks/ConvBench` | 对照 cuDNN 的逐形状基准（87 形状，几何平均口径） |
| `benchmarks/ResNet50Check` | 对 PyTorch 参考逐层比对（174 层 parity）+ 前向性能 |
| `eng/` | `ops-conv-reference.py`（重新生成黄金样例）、`use-cuda13-dev.ps1`（本进程切换 CUDA 13 环境） |

## 前置：引擎克隆的一行补丁

`TensorSharp.Ops.Conv` 使用 `TensorSharp.Backends.Cuda` 的 internal 成员，需要引擎克隆里有
（上游探针同款的）一行授权：

```csharp
[assembly: InternalsVisibleTo("TensorSharp.Ops.Conv")]
```

补丁文件：`patches/backends-cuda-internals-visible-to.patch`。在 `../TensorSharp` 里
`git apply ../TensorSharp.Extend/patches/backends-cuda-internals-visible-to.patch` 应用；
与上游更新冲突时，还原该文件后重新 apply 即可。

## 构建与测试

```bash
dotnet build TensorSharp.Extend.slnx -c Release          # 无 nvcc 时内核用已提交的 PTX 基线
dotnet test TensorSharp.Ops.Conv.Tests/TensorSharp.Ops.Conv.Tests.csproj -c Release   # 约 2 分钟，需要 GPU
```

- 内核想用本地 nvcc 现编时：`-p:ConvCudaRoot=<CUDA 12.4 根目录>`（见 csproj 内注释；提交的
  PTX/fatbin 基线在 `TensorSharp.Ops.Conv/native/ptx/`，与本机构建产物二选一）。
- `ConvBench` 对照的 cuDNN 9.x 不随本仓库分发：用 `--cudnndir <目录>` 指向一份
  cudnn（例如引擎克隆 `ExternalProjects/cudnn`，由原生构建的 fetch-cudnn.ps1 取回，
  或从旧工作区 `D:\ai\qwen-image2.1\src\TensorSharp\ExternalProjects\cudnn` 复制）。
- 运行 GPU 相关测试与基准前，把 CUDA 运行时 DLL 加入 PATH
  （`D:\ai\cuda13\bin\x64`；cuBLAS 解析见 TensorSharp.Ops.Conv.csproj 注释）。

## 来源

2026-12-08 自 `D:\ai\qwen-image2.1\src\TensorSharp` 的分支 `feature/ops-conv-pack`
（提交 b1fcfaa6，2026-11-29 .. 12-04 的工作快照）迁出；该分支保留在原仓库未动。

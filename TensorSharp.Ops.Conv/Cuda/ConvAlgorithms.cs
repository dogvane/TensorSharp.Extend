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
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Cuda
{
    /// <summary>
    /// The three CUDA convolution algorithms and their launches. The kernels are
    /// native/kernels/tensorsharp_conv_kernels.cu; the decisions of which tile and split to
    /// launch are <see cref="CudaConvPlan"/>'s.
    /// </summary>
    internal static class ConvAlgorithms
    {
        /// <summary>
        /// The forward convolution on CUDA: validate, make the operands contiguous, launch, and
        /// return the output (the <paramref name="result"/> given, or a new tensor).
        /// </summary>
        public static Tensor Forward(CudaAllocator allocator, int spatialDims, Tensor? result, Tensor input, Tensor filter,
            Tensor? bias, ConvDescriptor descriptor, ConvForwardAlgo requested)
        {
            ConvOperands operands = ConvOperands.Prepare(spatialDims, result, input, filter, bias, descriptor);
            try
            {
                Forward(allocator, operands, requested, descriptor.MathType);
                return operands.Output;
            }
            catch
            {
                // An output this call allocated is not handed out on failure.
                if (result == null)
                    operands.Output.Dispose();
                throw;
            }
            finally
            {
                operands.Dispose();
            }
        }

        private static void Forward(CudaAllocator allocator, ConvOperands operands, ConvForwardAlgo requested, ConvMathType mathType)
        {
            ConvProblem p = operands.Problem;
            ConvForwardAlgo algo = ConvProblem.Resolve(requested, p.Cpg, p.Kg);

            // The kernels index in 32-bit within one (image, group).
            if (p.OutPlane > int.MaxValue || p.InPlane > int.MaxValue || (long)p.Cpg * p.InPlane > int.MaxValue
                || (long)p.N * p.Groups > 65535)
                throw new NotSupportedException($"The convolution is too large for the CUDA kernels (an input or output plane of "
                    + $"{p.InPlane} / {p.OutPlane} values, {p.N} x {p.Groups} images x groups).");

            ConvKernels kernels = ConvKernels.Get(allocator);
            allocator.Context.MakeCurrent();
            IntPtr stream = allocator.Stream.Handle;

            CudaStorage xs = (CudaStorage)operands.Input.Storage;
            CudaStorage fs = (CudaStorage)operands.Filter.Storage;
            CudaStorage? bs = operands.Bias == null ? null : (CudaStorage)operands.Bias.Storage;
            CudaStorage ys = (CudaStorage)operands.Output.Storage;
            xs.EnsureDeviceCurrent();
            fs.EnsureDeviceCurrent();
            bs?.EnsureDeviceCurrent();

            // Implicit GEMM's epilogue may float4-store Y; a contiguous view whose element
            // offset is not a multiple of 4 is not 16-byte aligned. Write through a scratch
            // buffer (also covers committed PTX builds that predate the kernel-side check).
            Tensor writeTarget = operands.Output;
            Tensor? alignedScratch = null;
            if (algo == ConvForwardAlgo.ImplicitGemm && (operands.Output.StorageOffset & 3) != 0)
            {
                alignedScratch = new Tensor(allocator, DType.Float32, operands.Output.Sizes);
                writeTarget = alignedScratch;
            }

            try
            {
                CudaStorage ysWrite = (CudaStorage)writeTarget.Storage;
                ConvKernelParams parameters = ConvKernelParams.From(p);
                parameters.x = xs.DevicePtrAtElement(operands.Input.StorageOffset);
                parameters.w = fs.DevicePtrAtElement(operands.Filter.StorageOffset);
                parameters.b = bs == null ? IntPtr.Zero : bs.DevicePtrAtElement(operands.Bias!.StorageOffset);
                parameters.y = ysWrite.DevicePtrAtElement(writeTarget.StorageOffset);

                switch (algo)
                {
                    case ConvForwardAlgo.Direct:
                        LaunchDirect(kernels, stream, parameters, p);
                        break;
                    case ConvForwardAlgo.ImplicitGemm:
                        LaunchImplicitGemm(allocator, kernels, stream, parameters, p);
                        break;
                    case ConvForwardAlgo.Gemm:
                        LaunchGemm(allocator, kernels, stream, parameters, p, mathType);
                        break;
                }

                if (alignedScratch != null)
                    Ops.Copy(operands.Output, alignedScratch);
                ys.MarkDeviceModified();
            }
            finally
            {
                alignedScratch?.Dispose();
            }
        }

        /// <summary>
        /// Direct convolution: one thread computes 8 (4, when the output channels of a group are
        /// not a multiple of 8) consecutive output channels of one output pixel.
        /// </summary>
        private static void LaunchDirect(ConvKernels kernels, IntPtr stream, in ConvKernelParams parameters, ConvProblem p)
        {
            int kc = p.Kpg % 8 == 0 ? 8 : 4;
            long threads = (long)p.N * p.Groups * p.OutPlane * ((p.Kpg + kc - 1) / kc);
            string name = p.Spatial == 3 ? $"ts_conv_direct3d_f32_kc{kc}" : $"ts_conv_direct_f32_kc{kc}";
            ConvKernels.Launch(kernels[name], ConvKernels.Blocks(threads, 1 << 20), 1, 1, stream, parameters);
        }

        /// <summary>
        /// Implicit GEMM: one block per (pixel tile, channel tile, image, group, split). A split
        /// of GEMM-K writes its partial sums to a workspace that the reduction kernel then sums,
        /// in a fixed order, with the bias.
        /// </summary>
        private static void LaunchImplicitGemm(CudaAllocator allocator, ConvKernels kernels, IntPtr stream,
            in ConvKernelParams parameters, ConvProblem p)
        {
            GemmGrid grid = CudaConvPlan.ChooseGemmGrid(allocator, p, forceSplit: 0);
            ConvKernelParams launch = parameters;
            launch.split_k = grid.Split;
            // The kernel names put the 3-D marker straight against the tile (128x128_3d) or the
            // op (splitk_reduce3d): the name is always "ts_conv_<…><3d?><…>" with no separator.
            string tile = $"ts_conv_igemm_f32_{grid.Bm}x{grid.Bn}{(p.Spatial == 3 ? "_3d" : "")}";
            string reduce = $"ts_conv_splitk_reduce{(p.Spatial == 3 ? "3d" : "")}_f32";
            IntPtr kernel = kernels[tile];
            if (grid.Split == 1)
            {
                ConvKernels.Launch(kernel, grid.BlocksM, grid.BlocksN, (long)p.N * p.Groups, stream, launch);
                return;
            }

            using Tensor partials = new Tensor(allocator, DType.Float32, checked((long)grid.Split * p.N * p.Cout * p.OutPlane));
            launch.ws = ((CudaStorage)partials.Storage).DevicePtrAtElement(0);
            ConvKernels.Launch(kernel, grid.BlocksM, grid.BlocksN, (long)p.N * p.Groups * grid.Split, stream, launch);
            ConvKernels.Launch(kernels[reduce],
                ConvKernels.Blocks((long)p.N * p.Cout * p.OutPlane, 4096), 1, 1, stream, launch);
        }

        /// <summary>
        /// The GEMM algorithm: im2col of a band of output rows, then one strided-batched cuBLAS
        /// GEMM over the groups per band, straight into the NCHW / NCDHW output.
        /// <code>
        ///   C (band pixels x output channels, channel stride out_plane) = col^T (pixels x kg) * W_g (kg x kpg)
        /// </code>
        /// The bias is its own pass, as cuBLAS writes the bare product.
        /// </summary>
        private static void LaunchGemm(CudaAllocator allocator, ConvKernels kernels, IntPtr stream,
            in ConvKernelParams parameters, ConvProblem p, ConvMathType mathType)
        {
            long qw = p.Out[p.Spatial - 1];
            long rows = CudaConvPlan.Rows(p);
            long bandRows = CudaConvPlan.BandRows(p);
            int vec = p.Kg % 4 == 0 ? 4 : 1;
            string suffix = p.Spatial == 3 ? "3d" : "";
            bool tensorOp = mathType == ConvMathType.TensorOp || mathType == ConvMathType.TensorOpAllowConversion;

            IntPtr handle = ConvCublas.Get(allocator);
            ConvCublas.SetStream(handle, stream);

            for (int n = 0; n < p.N; n++)
            {
                for (long row0 = 0; row0 < rows; row0 += bandRows)
                {
                    long row1 = Math.Min(rows, row0 + bandRows);
                    long bandPixels = checked((row1 - row0) * qw);
                    long columnFloats = checked(bandPixels * p.Kg);
                    using Tensor columns = new Tensor(allocator, DType.Float32, checked(p.Groups * columnFloats));
                    IntPtr columnPointer = ((CudaStorage)columns.Storage).DevicePtrAtElement(0);

                    for (int g = 0; g < p.Groups; g++)
                    {
                        ConvKernelParams expand = parameters;
                        expand.ws = columnPointer + (nint)(g * columnFloats * sizeof(float));
                        expand.row0 = (int)row0;
                        expand.row1 = (int)row1;
                        expand.group = g;
                        expand.image = n;
                        ConvKernels.Launch(kernels[$"ts_conv_im2col{suffix}_f32_v{vec}"],
                            ConvKernels.Blocks(checked(bandPixels * (p.Kg / vec)), 65535), 1, 1, stream, expand);
                    }

                    ConvCublas.GemmStridedBatched(handle, ConvCublas.OpT, ConvCublas.OpN,
                        m: (int)bandPixels, n: p.Kpg, k: p.Kg,
                        a: columnPointer, lda: p.Kg, strideA: columnFloats,
                        b: parameters.w, ldb: p.Kg, strideB: (long)p.Kpg * p.Kg,
                        c: parameters.y + (nint)(((long)n * p.Cout * p.OutPlane + row0 * qw) * sizeof(float)), ldc: (int)p.OutPlane,
                        strideC: (long)p.Kpg * p.OutPlane, batchCount: p.Groups,
                        computeType: tensorOp ? ConvCublas.Compute32FFast16F : ConvCublas.Compute32F,
                        algo: tensorOp ? ConvCublas.GemmDefaultTensorOp : ConvCublas.GemmDefault);
                }
            }

            if (parameters.b != IntPtr.Zero)
                ConvKernels.Launch(kernels[$"ts_conv_add_bias{suffix}_f32"],
                    ConvKernels.Blocks((long)p.N * p.Cout * p.OutPlane, 4096), 1, 1, stream, parameters);
        }
    }
}

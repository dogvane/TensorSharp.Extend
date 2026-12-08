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
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TensorSharp.Cuda;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Conv.Cuda
{
    /// <summary>
    /// The single argument of every exported convolution kernel: <c>struct ts_conv_params</c>
    /// of native/kernels/tensorsharp_conv_common.cuh, field for field (pointers, then long long,
    /// then int; natural alignment on both sides, so no padding differs).
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct ConvKernelParams
    {
        public IntPtr x;
        public IntPtr w;
        public IntPtr b;
        public IntPtr y;
        public IntPtr ws;
        public long ws_elems;
        public int n;
        public int g;
        public int c_in;
        public int c_out;
        public fixed int in_d[3];
        public fixed int out_d[3];
        public fixed int k_d[3];
        public fixed int pad[3];
        public fixed int str[3];
        public fixed int dil[3];
        public int spatial;
        public int flip;
        public int split_k;
        public int row0;
        public int row1;
        public int group;
        public int image;

        public static ConvKernelParams From(ConvProblem p)
        {
            ConvKernelParams parameters = default;
            parameters.n = p.N;
            parameters.g = p.Groups;
            parameters.c_in = p.Cin;
            parameters.c_out = p.Cout;
            for (int i = 0; i < ConvProblem.MaxSpatial; i++)
            {
                parameters.in_d[i] = p.In[i];
                parameters.out_d[i] = p.Out[i];
                parameters.k_d[i] = p.Ker[i];
                parameters.pad[i] = p.Pad[i];
                parameters.str[i] = p.Str[i];
                parameters.dil[i] = p.Dil[i];
            }
            parameters.spatial = p.Spatial;
            parameters.flip = p.Flip ? 1 : 0;
            parameters.split_k = 1;
            return parameters;
        }
    }

    /// <summary>
    /// The convolution kernels of one CUDA context: native/kernels/tensorsharp_conv_kernels.cu,
    /// loaded from <c>cuda_kernels/tensorsharp_conv_kernels.ptx</c> (or the fatbin built beside
    /// it) through the backend's module loader, so the fatbin / PTX fallback is the backend's
    /// own. One per allocator, disposed with it before its context.
    /// </summary>
    internal sealed class ConvKernels : IDisposable
    {
        public const string FileName = "tensorsharp_conv_kernels.ptx";
        public const int BlockSize = 256;

        private static readonly ConditionalWeakTable<CudaAllocator, ConvKernels> byAllocator = new();
        private static readonly object gate = new();
        private readonly CudaModule module;

        private ConvKernels(CudaModule module)
        {
            this.module = module;
        }

        /// <summary>
        /// The kernels for <paramref name="allocator"/>'s context, loaded on first use. Loaded
        /// once per allocator: a module belongs to the context it was loaded in, and goes with it.
        /// </summary>
        public static ConvKernels Get(CudaAllocator allocator)
        {
            lock (gate)
            {
                if (byAllocator.TryGetValue(allocator, out ConvKernels? kernels))
                    return kernels;

                string? path = LocateModule();
                if (path == null)
                    throw new FileNotFoundException(
                        $"{FileName} was not found beside the application (cuda_kernels/{FileName}). Build TensorSharp.Ops.Conv "
                        + "with its kernels (they are compiled by nvcc, or taken from the committed native/ptx baseline without nvcc).");

                allocator.Context.MakeCurrent();
                kernels = new ConvKernels(CudaModule.LoadFromFile(path));
                byAllocator.Add(allocator, kernels);
                allocator.Own(kernels);
                return kernels;
            }
        }

        /// <summary>An exported kernel by its name (the backend's module caches the lookups).</summary>
        public IntPtr this[string name] => module.GetFunction(name);

        public void Dispose() => module.Dispose();

        /// <summary>The grid size that gives one element per thread of 256-thread blocks, capped.</summary>
        public static long Blocks(long elements, long cap) => Math.Min((elements + BlockSize - 1) / BlockSize, cap);

        /// <summary>Launch <paramref name="function"/> with one <see cref="ConvKernelParams"/>, 256 threads per block.</summary>
        public static unsafe void Launch(IntPtr function, long gx, long gy, long gz, IntPtr stream, in ConvKernelParams p)
        {
            if (gx < 0 || gy < 0 || gz < 0 || gx > uint.MaxValue || gy > 65535 || gz > 65535)
                throw new ArgumentOutOfRangeException(nameof(gx), $"Convolution kernel grid ({gx}, {gy}, {gz}) is out of range.");
            // Empty tensors (N=0 / K=0 / zero spatial output) produce a zero grid axis; cuLaunchKernel
            // rejects that with invalid argument. A no-op matches the CPU path and torch.
            if (gx == 0 || gy == 0 || gz == 0)
                return;
            fixed (ConvKernelParams* argument = &p)
            {
                void* argumentAddress = argument;
                void** kernelParameters = &argumentAddress;
                CudaDriverApi.cuLaunchKernel(function, (uint)gx, (uint)gy, (uint)gz, BlockSize, 1, 1, 0, stream,
                    (IntPtr)kernelParameters, IntPtr.Zero).ThrowOnError();
            }
        }

        private static string? LocateModule()
        {
            string assemblyDirectory = AppContext.BaseDirectory;
            try
            {
                assemblyDirectory = Path.GetDirectoryName(typeof(ConvKernels).Assembly.Location) ?? assemblyDirectory;
            }
            catch (NotSupportedException)
            {
            }
            // The application's folder, then this assembly's (plugin hosts, single-file
            // publishes); in each, the copied kernels, then this project's own source tree.
            foreach (string root in new[] { AppContext.BaseDirectory, assemblyDirectory })
            {
                string candidate = Path.Combine(root, "cuda_kernels", FileName);
                if (File.Exists(candidate))
                    return candidate;
                for (DirectoryInfo? dir = new DirectoryInfo(root); dir != null; dir = dir.Parent)
                {
                    candidate = Path.Combine(dir.FullName, "TensorSharp.Ops.Conv", "native", "ptx", FileName);
                    if (File.Exists(candidate))
                        return candidate;
                }
            }
            return null;
        }
    }
}

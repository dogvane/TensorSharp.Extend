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
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Cuda
{
    /// <summary>
    /// The cuBLAS of the GEMM convolution algorithm (im2col + <c>cublasGemmStridedBatchedEx</c>).
    /// It is the cuBLAS of the toolkit that built these kernels (CUDA 12.4 by default:
    /// <c>cublas64_12.dll</c>), not the backend's: the backend is built against CUDA 13 and
    /// resolves <c>cublas64_13.dll</c> for itself. Both load side by side on one context.
    /// </summary>
    internal static partial class ConvCublas
    {
        // cublasOperation_t
        public const int OpN = 0;
        public const int OpT = 1;
        // cudaDataType
        public const int R32F = 0;
        public const int R16F = 2;
        // cublasComputeType_t
        public const int Compute32F = 68;
        /// <summary>Tensor cores with the F32 operands rounded to F16 (Turing has no TF32).</summary>
        public const int Compute32FFast16F = 74;
        // cublasGemmAlgo_t
        public const int GemmDefault = -1;
        public const int GemmDefaultTensorOp = 99;
        // cublasMath_t
        private const int DefaultMath = 0;

        private const string LibraryName = "TensorSharpOpsConvCublas";
        private const string ToolkitFileName = "tensorsharp_conv_kernels.toolkit.txt";

        private static readonly ConditionalWeakTable<CudaAllocator, Handle> handles = new();
        private static readonly object gate = new();

        private sealed class Handle(IntPtr pointer) : IDisposable
        {
            public IntPtr Pointer { get; } = pointer;

            public void Dispose() => cublasDestroy(Pointer);
        }

        static ConvCublas()
        {
            NativeLibrary.SetDllImportResolver(typeof(ConvCublas).Assembly, Resolve);
        }

        /// <summary>
        /// The cuBLAS handle for <paramref name="allocator"/>'s context: one per allocator,
        /// destroyed with it before its context.
        /// </summary>
        public static IntPtr Get(CudaAllocator allocator)
        {
            lock (gate)
            {
                if (handles.TryGetValue(allocator, out Handle? handle))
                    return handle.Pointer;
                allocator.Context.MakeCurrent();
                int status = cublasCreate(out IntPtr pointer);
                if (status != 0)
                    throw new InvalidOperationException($"cublasCreate failed with status {status}.");
                Handle created = new Handle(pointer);
                cublasSetMathMode(pointer, DefaultMath);
                handles.Add(allocator, created);
                allocator.Own(created);
                return pointer;
            }
        }

        public static void SetStream(IntPtr handle, IntPtr stream)
        {
            int status = cublasSetStream(handle, stream);
            if (status != 0)
                throw new InvalidOperationException($"cublasSetStream failed with status {status}.");
        }

        /// <summary>C = op(A) op(B) for every batch member, with the types of the GEMM convolution.</summary>
        public static void GemmStridedBatched(IntPtr handle, int transA, int transB, int m, int n, int k, IntPtr a, int lda,
            long strideA, IntPtr b, int ldb, long strideB, IntPtr c, int ldc, long strideC, int batchCount,
            int computeType, int algo)
        {
            float alpha = 1.0f, beta = 0.0f;
            int status;
            try
            {
                status = cublasGemmStridedBatchedEx(handle, transA, transB, m, n, k, in alpha, a, R32F, lda, strideA,
                    b, R32F, ldb, strideB, in beta, c, R32F, ldc, strideC, batchCount, computeType, algo);
            }
            catch (DllNotFoundException ex)
            {
                throw new DllNotFoundException(
                    "The cuBLAS of the GEMM convolution algorithm was not found (cublas64_12.dll for the CUDA 12.4 build). "
                    + "Install that CUDA toolkit, or point TENSORSHARP_CONV_CUBLAS at the cublas64_*.dll to use.", ex);
            }
            if (status != 0)
                throw new InvalidOperationException($"cublasGemmStridedBatchedEx failed with status {status}.");
        }

        private static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
        {
            if (libraryName != LibraryName)
                return IntPtr.Zero;
            foreach (string candidate in Candidates())
            {
                if (NativeLibrary.TryLoad(candidate, assembly, searchPath, out IntPtr handle))
                    return handle;
            }
            return IntPtr.Zero;
        }

        /// <summary>
        /// Where the cuBLAS DLL may be, best first: the one named in TENSORSHARP_CONV_CUBLAS; the
        /// toolkit that built the kernels (its version is recorded beside them); then any
        /// installed toolkit's, newest CUDA first.
        /// </summary>
        private static IEnumerable<string> Candidates()
        {
            string? named = Environment.GetEnvironmentVariable("TENSORSHARP_CONV_CUBLAS");
            if (!string.IsNullOrWhiteSpace(named))
                yield return named;

            (string? version, string? root) = ReadToolkit();
            int major = version != null && int.TryParse(version.Split('.')[0], out int parsed) ? parsed : 12;
            string fileName = $"cublas64_{major}.dll";
            if (!string.IsNullOrEmpty(root))
                yield return Path.Combine(root, "bin", fileName);
            yield return fileName;

            // Another toolkit's cuBLAS (the call above is the same in all of them), by name: the
            // one on the PATH, then the installed toolkits', newest CUDA first.
            List<string> installed = new();
            string cudaRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                "NVIDIA GPU Computing Toolkit", "CUDA");
            if (Directory.Exists(cudaRoot))
                installed.AddRange(Directory.GetDirectories(cudaRoot, "v*"));
            installed.Sort((a, b) => ToolkitVersion(b).CompareTo(ToolkitVersion(a)));
            foreach (int other in new[] { 12, 13, 11 })
            {
                if (other == major)
                    continue;
                yield return $"cublas64_{other}.dll";
                foreach (string toolkit in installed)
                    yield return Path.Combine(toolkit, "bin", $"cublas64_{other}.dll");
            }
        }

        private static Version ToolkitVersion(string toolkitDirectory)
        {
            string name = Path.GetFileName(toolkitDirectory.TrimEnd('\\', '/'));
            return name.Length > 1 && name[0] == 'v' && Version.TryParse(name[1..], out Version? version) ? version : new Version(0, 0);
        }

        /// <summary>The toolkit that built the kernels, from the file the build put beside them.</summary>
        internal static (string? Version, string? Root) ReadToolkit()
        {
            try
            {
                string assemblyDirectory = AppContext.BaseDirectory;
                try
                {
                    assemblyDirectory = Path.GetDirectoryName(typeof(ConvCublas).Assembly.Location) ?? assemblyDirectory;
                }
                catch (NotSupportedException)
                {
                }
                foreach (string root in new[] { AppContext.BaseDirectory, assemblyDirectory })
                {
                    string path = Path.Combine(root, "cuda_kernels", ToolkitFileName);
                    if (!File.Exists(path))
                        continue;
                    string[] parts = File.ReadAllText(path).Trim().Split(';');
                    return (parts[0].Trim(), parts.Length > 1 ? parts[1].Trim() : null);
                }
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
            return (null, null);
        }

        [LibraryImport(LibraryName, EntryPoint = "cublasCreate_v2")]
        private static partial int cublasCreate(out IntPtr handle);

        [LibraryImport(LibraryName, EntryPoint = "cublasDestroy_v2")]
        private static partial int cublasDestroy(IntPtr handle);

        [LibraryImport(LibraryName, EntryPoint = "cublasSetStream_v2")]
        private static partial int cublasSetStream(IntPtr handle, IntPtr stream);

        [LibraryImport(LibraryName)]
        private static partial int cublasSetMathMode(IntPtr handle, int mathType);

        [LibraryImport(LibraryName)]
        private static partial int cublasGemmStridedBatchedEx(IntPtr handle, int transa, int transb, int m, int n, int k,
            in float alpha, IntPtr a, int aType, int lda, long strideA, IntPtr b, int bType, int ldb, long strideB,
            in float beta, IntPtr c, int cType, int ldc, long strideC, int batchCount, int computeType, int algo);
    }
}

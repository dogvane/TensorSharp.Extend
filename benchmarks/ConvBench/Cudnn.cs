// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Reflection;
using System.Runtime.InteropServices;

namespace ConvBench;

/// <summary>
/// cuDNN's convolution through its legacy C API (cudnnConvolutionForward and the descriptors
/// it takes), by P/Invoke. The library is the one the repository keeps for its GGML build
/// (ExternalProjects/cudnn) unless another folder is named.
/// </summary>
internal static unsafe partial class Cudnn
{
    private const string LibraryName = "ConvBenchCudnn";

    // cudnnDataType_t, cudnnTensorFormat_t, cudnnConvolutionMode_t, cudnnMathType_t: the values of
    // TensorSharp.Ops.Conv's ConvMode / ConvMathType are the same ones.
    public const int DataFloat = 0;
    public const int TensorNchw = 0;
    public const int StatusSuccess = 0;

    /// <summary>cudnnConvolutionFwdAlgoPerf_t: natural alignment, 48 bytes on x64.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AlgoPerf
    {
        public int Algo;
        public int Status;
        public float Time;
        public ulong Memory;
        public int Determinism;
        public int MathType;
        private fixed int Reserved[3];
    }

    private static IntPtr library = IntPtr.Zero;
    private static string? loadFailure;

    public static bool IsLoaded => library != IntPtr.Zero;

    /// <summary>Why cuDNN could not be loaded, when it could not.</summary>
    public static string? LoadFailure => loadFailure;

    /// <summary>
    /// Load cuDNN from <paramref name="directory"/>, or from the first of the standard places
    /// that has it: the folder named by --cudnn-dir or CONVBENCH_CUDNN_DIR, then the
    /// repository's ExternalProjects/cudnn/bin/x64.
    /// </summary>
    public static bool TryLoad(string? directory)
    {
        foreach (string candidate in Directories(directory))
        {
            if (TryLoadFrom(candidate))
                return true;
        }
        loadFailure ??= "cuDNN (cudnn64_9.dll) was not found. Name its folder with --cudnn-dir or CONVBENCH_CUDNN_DIR.";
        return false;
    }

    private static IEnumerable<string> Directories(string? named)
    {
        if (!string.IsNullOrWhiteSpace(named))
            yield return named;
        string? fromEnvironment = Environment.GetEnvironmentVariable("CONVBENCH_CUDNN_DIR");
        if (!string.IsNullOrWhiteSpace(fromEnvironment))
            yield return fromEnvironment;
        for (DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "ExternalProjects", "cudnn", "bin", "x64");
            if (Directory.Exists(candidate))
                yield return candidate;
        }
    }

    private static bool TryLoadFrom(string directory)
    {
        string main = Path.Combine(directory, "cudnn64_9.dll");
        if (!File.Exists(main))
            return false;
        try
        {
            // cudnn64_9.dll loads its sub-libraries (graph, cnn, ops, engines, heuristic, ...) by
            // name; load them first so the loader finds them all in this folder, whatever the PATH holds.
            foreach (string path in Directory.GetFiles(directory, "cudnn*64_9.dll").Where(p => !string.Equals(p, main, StringComparison.OrdinalIgnoreCase)))
            {
                try
                {
                    NativeLibrary.Load(path);
                }
                catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or FileLoadException)
                {
                    // An optional sub-library that does not load here; cudnn64_9.dll says so if it needed it.
                }
            }
            library = NativeLibrary.Load(main);
            return true;
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or FileLoadException)
        {
            loadFailure = $"Loading {main} failed: {ex.Message}";
            return false;
        }
    }

    private static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
        => libraryName == LibraryName && library != IntPtr.Zero ? library : IntPtr.Zero;

    static Cudnn()
    {
        NativeLibrary.SetDllImportResolver(typeof(Cudnn).Assembly, Resolve);
    }

    public static uint Version => cudnnGetVersion();

    public static string ErrorString(int status)
        => Marshal.PtrToStringAnsi(cudnnGetErrorString(status)) ?? $"status {status}";

    public static void Check(int status, string what)
    {
        if (status != StatusSuccess)
            throw new InvalidOperationException($"cuDNN {what} failed: {ErrorString(status)} ({status}).");
    }

    [LibraryImport(LibraryName)] private static partial int cudnnCreate(out IntPtr handle);
    [LibraryImport(LibraryName)] private static partial int cudnnDestroy(IntPtr handle);
    [LibraryImport(LibraryName)] private static partial int cudnnSetStream(IntPtr handle, IntPtr stream);
    [LibraryImport(LibraryName)] private static partial uint cudnnGetVersion();
    [LibraryImport(LibraryName)] private static partial IntPtr cudnnGetErrorString(int status);
    [LibraryImport(LibraryName)] private static partial int cudnnCreateTensorDescriptor(out IntPtr descriptor);
    [LibraryImport(LibraryName)] private static partial int cudnnSetTensorNdDescriptor(IntPtr descriptor, int dataType, int nbDims, int[] dimA, int[] strideA);
    [LibraryImport(LibraryName)] private static partial int cudnnDestroyTensorDescriptor(IntPtr descriptor);
    [LibraryImport(LibraryName)] private static partial int cudnnCreateFilterDescriptor(out IntPtr descriptor);
    [LibraryImport(LibraryName)] private static partial int cudnnSetFilterNdDescriptor(IntPtr descriptor, int dataType, int format, int nbDims, int[] filterDimA);
    [LibraryImport(LibraryName)] private static partial int cudnnDestroyFilterDescriptor(IntPtr descriptor);
    [LibraryImport(LibraryName)] private static partial int cudnnCreateConvolutionDescriptor(out IntPtr descriptor);
    [LibraryImport(LibraryName)] private static partial int cudnnSetConvolutionNdDescriptor(IntPtr descriptor, int arrayLength, int[] padA, int[] filterStrideA, int[] dilationA, int mode, int computeType);
    [LibraryImport(LibraryName)] private static partial int cudnnSetConvolutionGroupCount(IntPtr descriptor, int groupCount);
    [LibraryImport(LibraryName)] private static partial int cudnnSetConvolutionMathType(IntPtr descriptor, int mathType);
    [LibraryImport(LibraryName)] private static partial int cudnnDestroyConvolutionDescriptor(IntPtr descriptor);
    [LibraryImport(LibraryName)] private static partial int cudnnGetConvolutionForwardAlgorithmMaxCount(IntPtr handle, out int count);
    [LibraryImport(LibraryName)] private static partial int cudnnGetConvolutionForwardAlgorithm_v7(IntPtr handle, IntPtr xDesc, IntPtr wDesc, IntPtr convDesc, IntPtr yDesc, int requestedAlgoCount, out int returnedAlgoCount, AlgoPerf* perfResults);
    [LibraryImport(LibraryName)] private static partial int cudnnFindConvolutionForwardAlgorithm(IntPtr handle, IntPtr xDesc, IntPtr x, IntPtr wDesc, IntPtr w, IntPtr convDesc, IntPtr yDesc, IntPtr y, int requestedAlgoCount, out int returnedAlgoCount, AlgoPerf* perfResults);
    [LibraryImport(LibraryName)] private static partial int cudnnGetConvolutionForwardWorkspaceSize(IntPtr handle, IntPtr xDesc, IntPtr wDesc, IntPtr convDesc, IntPtr yDesc, int algo, out ulong sizeInBytes);
    [LibraryImport(LibraryName)] private static partial int cudnnConvolutionForward(IntPtr handle, in float alpha, IntPtr xDesc, IntPtr x, IntPtr wDesc, IntPtr w, IntPtr convDesc, int algo, IntPtr workSpace, ulong workSpaceSizeInBytes, in float beta, IntPtr yDesc, IntPtr y);

    /// <summary>
    /// One cuDNN convolution, set up once and run many times: the legacy descriptors of the
    /// tensors, the filter and the convolution, and the algorithm to run.
    /// </summary>
    public sealed class Plan : IDisposable
    {
        private readonly IntPtr handle;
        private readonly IntPtr xDesc, wDesc, yDesc, convDesc;
        private bool destroyed;

        public Plan(IntPtr handle, int[] xDims, int[] wDims, int[] yDims, int[] pad, int[] stride, int[] dilation,
            int groups, bool flip, int mathType)
        {
            this.handle = handle;
            Check(cudnnCreateTensorDescriptor(out xDesc), "cudnnCreateTensorDescriptor");
            try
            {
                Check(cudnnCreateFilterDescriptor(out wDesc), "cudnnCreateFilterDescriptor");
                Check(cudnnCreateTensorDescriptor(out yDesc), "cudnnCreateTensorDescriptor");
                Check(cudnnCreateConvolutionDescriptor(out convDesc), "cudnnCreateConvolutionDescriptor");
                Check(cudnnSetTensorNdDescriptor(xDesc, DataFloat, xDims.Length, xDims, ContiguousStrides(xDims)), "cudnnSetTensorNdDescriptor");
                Check(cudnnSetFilterNdDescriptor(wDesc, DataFloat, TensorNchw, wDims.Length, wDims), "cudnnSetFilterNdDescriptor");
                Check(cudnnSetTensorNdDescriptor(yDesc, DataFloat, yDims.Length, yDims, ContiguousStrides(yDims)), "cudnnSetTensorNdDescriptor");
                Check(cudnnSetConvolutionNdDescriptor(convDesc, pad.Length, pad, stride, dilation, flip ? 0 : 1, DataFloat),
                    "cudnnSetConvolutionNdDescriptor");
                if (groups > 1)
                    Check(cudnnSetConvolutionGroupCount(convDesc, groups), "cudnnSetConvolutionGroupCount");
                Check(cudnnSetConvolutionMathType(convDesc, mathType), "cudnnSetConvolutionMathType");
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private static int[] ContiguousStrides(int[] dims)
        {
            int[] strides = new int[dims.Length];
            int stride = 1;
            for (int i = dims.Length - 1; i >= 0; i--)
            {
                strides[i] = stride;
                stride = checked(stride * dims[i]);
            }
            return strides;
        }

        /// <summary>
        /// cuDNN's own ranking of its algorithms for this convolution
        /// (cudnnGetConvolutionForwardAlgorithm_v7: a heuristic; nothing is measured), best first.
        /// </summary>
        public AlgoPerf[] Heuristics()
        {
            Check(cudnnGetConvolutionForwardAlgorithmMaxCount(handle, out int max), "cudnnGetConvolutionForwardAlgorithmMaxCount");
            AlgoPerf[] results = new AlgoPerf[max];
            fixed (AlgoPerf* pointer = results)
            {
                Check(cudnnGetConvolutionForwardAlgorithm_v7(handle, xDesc, wDesc, convDesc, yDesc, max, out int returned, pointer),
                    "cudnnGetConvolutionForwardAlgorithm_v7");
                Array.Resize(ref results, returned);
            }
            return results;
        }

        /// <summary>
        /// The algorithm that measured fastest (cudnnFindConvolutionForwardAlgorithm): cuDNN
        /// runs each of them on the given buffers once. PyTorch's cudnn.benchmark = True.
        /// </summary>
        public AlgoPerf[] Find(IntPtr x, IntPtr w, IntPtr y)
        {
            Check(cudnnGetConvolutionForwardAlgorithmMaxCount(handle, out int max), "cudnnGetConvolutionForwardAlgorithmMaxCount");
            AlgoPerf[] results = new AlgoPerf[max];
            fixed (AlgoPerf* pointer = results)
            {
                Check(cudnnFindConvolutionForwardAlgorithm(handle, xDesc, x, wDesc, w, convDesc, yDesc, y, max, out int returned, pointer),
                    "cudnnFindConvolutionForwardAlgorithm");
                Array.Resize(ref results, returned);
            }
            return results;
        }

        public ulong WorkspaceSize(int algo)
        {
            Check(cudnnGetConvolutionForwardWorkspaceSize(handle, xDesc, wDesc, convDesc, yDesc, algo, out ulong size),
                "cudnnGetConvolutionForwardWorkspaceSize");
            return size;
        }

        public void Run(IntPtr x, IntPtr w, IntPtr y, int algo, IntPtr workspace, ulong workspaceBytes)
        {
            float alpha = 1.0f, beta = 0.0f;
            Check(cudnnConvolutionForward(handle, in alpha, xDesc, x, wDesc, w, convDesc, algo, workspace, workspaceBytes,
                in beta, yDesc, y), "cudnnConvolutionForward");
        }

        public void Dispose()
        {
            if (destroyed)
                return;
            destroyed = true;
            cudnnDestroyConvolutionDescriptor(convDesc);
            cudnnDestroyTensorDescriptor(yDesc);
            cudnnDestroyFilterDescriptor(wDesc);
            cudnnDestroyTensorDescriptor(xDesc);
        }
    }

    public sealed class Handle : IDisposable
    {
        public IntPtr Pointer { get; private set; }

        public Handle()
        {
            Check(cudnnCreate(out IntPtr pointer), "cudnnCreate");
            Pointer = pointer;
        }

        public void SetStream(IntPtr stream) => Check(cudnnSetStream(Pointer, stream), "cudnnSetStream");

        public void Dispose()
        {
            if (Pointer != IntPtr.Zero)
            {
                cudnnDestroy(Pointer);
                Pointer = IntPtr.Zero;
            }
        }
    }

    public static string AlgoName(int algo)
        => algo switch
        {
            0 => "IMPLICIT_GEMM",
            1 => "IMPLICIT_PRECOMP_GEMM",
            2 => "GEMM",
            3 => "DIRECT",
            4 => "FFT",
            5 => "FFT_TILING",
            6 => "WINOGRAD",
            7 => "WINOGRAD_NONFUSED",
            _ => $"algo {algo}",
        };
}

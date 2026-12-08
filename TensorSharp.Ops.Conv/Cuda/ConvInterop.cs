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
using TensorSharp.Cuda;
using TensorSharp.Cuda.Interop;
using TensorSharp.Conv.Cuda;

namespace TensorSharp.Conv
{
    /// <summary>
    /// What code outside the CUDA backend needs to work beside these ops on the same tensors:
    /// the device memory and stream of a CUDA tensor, and a timer that measures GPU work.
    /// Meant for other op packs, benchmarks and validation tools.
    /// </summary>
    public static class ConvInterop
    {
        private static CudaAllocator AllocatorOf(Tensor tensor, string argument)
        {
            ArgumentNullException.ThrowIfNull(tensor, argument);
            if (tensor.Allocator is not CudaAllocator allocator)
                throw new ArgumentException($"The tensor lives on {tensor.Storage.LocationDescription()}; this needs a CUDA tensor "
                    + "(one made with TensorSharp.Cuda.CudaAllocator).", argument);
            return allocator;
        }

        /// <summary>
        /// The device address of a CUDA tensor's first element. The tensor must be current on
        /// the device (<see cref="EnsureDeviceCurrent"/>) for it to hold the host's latest writes.
        /// </summary>
        public static IntPtr DevicePointer(Tensor tensor)
        {
            AllocatorOf(tensor, nameof(tensor));
            return ((CudaStorage)tensor.Storage).DevicePtrAtElement(tensor.StorageOffset);
        }

        /// <summary>The allocator's stream, the one every TensorSharp op queues its work on.</summary>
        public static IntPtr Stream(Tensor tensor) => AllocatorOf(tensor, nameof(tensor)).Stream.Handle;

        /// <summary>Wait for the allocator's stream to finish everything queued so far.</summary>
        public static void Synchronize(Tensor tensor) => AllocatorOf(tensor, nameof(tensor)).Stream.Synchronize();

        /// <summary>Upload host writes made through the storage's host pointer (as when a tensor was filled from an array).</summary>
        public static void EnsureDeviceCurrent(Tensor tensor)
        {
            ArgumentNullException.ThrowIfNull(tensor, nameof(tensor));
            tensor.EnsureDeviceCurrent();
        }

        /// <summary>
        /// Say that device code wrote the tensor: the host mirror is stale until it is read
        /// back. Call it after launching a kernel that writes a tensor, or the host keeps the
        /// old values.
        /// </summary>
        public static void MarkDeviceModified(Tensor tensor)
        {
            ArgumentNullException.ThrowIfNull(tensor, nameof(tensor));
            if (tensor.Storage is not CudaStorage storage)
                throw new ArgumentException($"The tensor lives on {tensor.Storage.LocationDescription()}; this needs a CUDA tensor.", nameof(tensor));
            storage.MarkDeviceModified();
        }

        /// <summary>The streaming multiprocessors of a CUDA tensor's device.</summary>
        public static int SmCount(Tensor tensor) => CudaConvPlan.SmCount(AllocatorOf(tensor, nameof(tensor)));

        /// <summary>
        /// How the convolution kernels in use were built: the toolkit whose nvcc compiled them
        /// (recorded beside them by the build) and whether a fatbin or only PTX is present.
        /// </summary>
        public static string KernelBuild
        {
            get
            {
                (string? version, string? root) = ConvCublas.ReadToolkit();
                bool fatbin = File.Exists(Path.Combine(AppContext.BaseDirectory, "cuda_kernels", "tensorsharp_conv_kernels.fatbin"));
                return $"nvcc {version ?? "unknown"}{(root == null ? "" : $" from {root}")}, "
                    + (fatbin ? "fatbin (SASS, and PTX for other GPUs)" : "PTX (JIT-compiled by the driver)");
            }
        }

        /// <summary>
        /// CUDA-event timing of work on one stream: <see cref="Start"/>, queue the work,
        /// <see cref="Stop"/>. It measures the GPU time of what was queued in between, whatever
        /// the CPU was doing.
        /// </summary>
        public sealed class GpuTimer : IDisposable
        {
            private readonly IntPtr stream;
            private readonly IntPtr startEvent;
            private readonly IntPtr stopEvent;
            private bool started;

            public GpuTimer(IntPtr stream)
            {
                this.stream = stream;
                CudaDriverApi.cuEventCreate(out startEvent, 0).ThrowOnError();
                try
                {
                    CudaDriverApi.cuEventCreate(out stopEvent, 0).ThrowOnError();
                }
                catch
                {
                    CudaDriverApi.cuEventDestroy(startEvent);
                    throw;
                }
            }

            public void Start()
            {
                CudaDriverApi.cuEventRecord(startEvent, stream).ThrowOnError();
                started = true;
            }

            /// <summary>Stop the clock and wait for the timed work; the elapsed GPU time in milliseconds.</summary>
            public float Stop()
            {
                if (!started)
                    throw new InvalidOperationException("The timer was not started.");
                CudaDriverApi.cuEventRecord(stopEvent, stream).ThrowOnError();
                CudaDriverApi.cuEventSynchronize(stopEvent).ThrowOnError();
                CudaDriverApi.cuEventElapsedTime(out float milliseconds, startEvent, stopEvent).ThrowOnError();
                started = false;
                return milliseconds;
            }

            public void Dispose()
            {
                CudaDriverApi.cuEventDestroy(stopEvent);
                CudaDriverApi.cuEventDestroy(startEvent);
            }
        }
    }
}

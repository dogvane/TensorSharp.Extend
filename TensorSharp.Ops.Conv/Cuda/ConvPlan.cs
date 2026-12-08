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
using TensorSharp.Cuda;

namespace TensorSharp.Conv.Cuda
{
    /// <summary>The block tile and the GEMM-K split of one implicit GEMM.</summary>
    internal readonly struct GemmGrid
    {
        public GemmGrid(int bm, int bn, int blocksM, int blocksN, int split, int tiles)
        {
            Bm = bm;
            Bn = bn;
            BlocksM = blocksM;
            BlocksN = blocksN;
            Split = split;
            Tiles = tiles;
        }

        /// <summary>Rows (output pixels) of the block tile: 64 or 128.</summary>
        public int Bm { get; }
        /// <summary>Columns (output channels of the group) of the block tile: 64 or 128.</summary>
        public int Bn { get; }
        public int BlocksM { get; }
        public int BlocksN { get; }
        /// <summary>How many ways GEMM-K is split; 1 when the tiles fill the GPU on their own.</summary>
        public int Split { get; }
        /// <summary>Whole k-tiles (8 wide) of one (image, group).</summary>
        public int Tiles { get; }
    }

    /// <summary>
    /// The launch decisions of the CUDA algorithms, in one place: the op and the workspace
    /// estimate (cuDNN's algorithm and workspace queries) both read them.
    /// </summary>
    internal static class CudaConvPlan
    {
        /// <summary>A GEMM band's column block stays under this, per group (im2col workspace).</summary>
        public const long MaxBandBytes = 256L * 1024 * 1024;
        private const int TileK = 8;
        /// <summary>The implicit GEMM blocks that run at once: two 256-thread blocks per SM.</summary>
        private const int BlocksPerSm = 2;
        /// <summary>One more split of GEMM-K writes and reads one partial sum per output value:
        /// about this many FMAs' worth of time at the GPU's bandwidth.</summary>
        private const long PartialCostInFmas = 215;
        /// <summary>The reduction launch a split needs, in the same units.</summary>
        private const long LaunchCostInFmas = 20000;

        private static readonly Dictionary<int, int> smCounts = new Dictionary<int, int>();
        private static readonly object gate = new object();

        // (BM, BN, how close to its peak a 256-thread block computes with the tile): a thread of a
        // small tile owns fewer accumulators and spends more shared loads per FMA.
        private static readonly (int Bm, int Bn, double Efficiency)[] Tiles =
        {
            (128, 128, 1.00), (128, 64, 0.82), (64, 128, 0.82), (64, 64, 0.62),
        };

        public static int SmCount(CudaAllocator allocator)
        {
            lock (gate)
            {
                if (!smCounts.TryGetValue(allocator.DeviceId, out int count))
                {
                    count = CudaDevice.GetDevice(allocator.DeviceId).MultiprocessorCount;
                    smCounts.Add(allocator.DeviceId, count);
                }
                return count;
            }
        }

        /// <summary>
        /// Tile and split-K choice of the implicit GEMM, by a cost model: the blocks of all
        /// (image, group) pairs run <see cref="BlocksPerSm"/> per SM, so whole waves are what
        /// counts. For every tile and every split the model adds the waves of block work and the
        /// partial sums a split costs, and takes the cheapest. A 20x20 map of 512 channels has 16
        /// tiles: split 8 is one full wave of 128 blocks; split 9 is 144 blocks, two half-empty
        /// waves, nearly twice the time.
        /// </summary>
        public static GemmGrid ChooseGemmGrid(CudaAllocator allocator, ConvProblem p, int forceSplit)
        {
            int m = (int)p.OutPlane;
            int tiles = (p.Kg + TileK - 1) / TileK;
            int resident = BlocksPerSm * SmCount(allocator);

            if (forceSplit > 1)
            {
                // A forced split keeps the simple tile rules, so that the tests still exercise
                // every tile with every split.
                int bm = m >= 96 ? 128 : 64;
                int bn = p.Kpg >= 96 ? 128 : 64;
                return new GemmGrid(bm, bn, (m + bm - 1) / bm, (p.Kpg + bn - 1) / bn, Math.Min(forceSplit, tiles), tiles);
            }

            (GemmGrid Grid, long Cost) best = (default, long.MaxValue);
            foreach ((int bm, int bn, double efficiency) in Tiles)
            {
                // A tile far wider than its dimension wastes most of its work.
                if (bm > 2 * m || bn > 2 * p.Kpg || (bn == 128 && p.Kpg <= 48) || (bm == 128 && m <= 48))
                    continue;
                int blocksM = (m + bm - 1) / bm;
                int blocksN = (p.Kpg + bn - 1) / bn;
                long blockFmas = (long)bm * bn * p.Kg;
                for (int split = 1; split <= tiles && split <= 256; split++)
                {
                    long total = (long)blocksM * blocksN * split * p.N * p.Groups;
                    long waves = (total + resident - 1) / resident;
                    long work = (long)(waves * blockFmas / (double)split / efficiency);
                    long partials = split > 1 ? (long)((split - 1) * (double)m * p.Kpg * p.N * p.Groups * PartialCostInFmas / resident) : 0;
                    long cost = work + partials + (split > 1 ? LaunchCostInFmas : 0);
                    if (cost < best.Cost)
                        best = (new GemmGrid(bm, bn, blocksM, blocksN, split, tiles), cost);
                }
            }
            if (best.Cost == long.MaxValue)
            {
                // Every heuristic tile was rejected (tiny map / few channels). Still run the
                // cost model over 64x64 with split-K: a lone block with split=1 serializes
                // thousands of k-tiles and is far slower than splitting across SMs.
                const int bm = 64, bn = 64;
                int blocksM = Math.Max(1, (m + bm - 1) / bm);
                int blocksN = Math.Max(1, (p.Kpg + bn - 1) / bn);
                long blockFmas = (long)bm * bn * p.Kg;
                for (int split = 1; split <= tiles && split <= 256; split++)
                {
                    long total = (long)blocksM * blocksN * split * p.N * p.Groups;
                    long waves = (total + resident - 1) / resident;
                    long work = (long)(waves * blockFmas / (double)split / 0.62);
                    long partials = split > 1
                        ? (long)((split - 1) * (double)m * p.Kpg * p.N * p.Groups * PartialCostInFmas / resident)
                        : 0;
                    long cost = work + partials + (split > 1 ? LaunchCostInFmas : 0);
                    if (cost < best.Cost)
                        best = (new GemmGrid(bm, bn, blocksM, blocksN, split, tiles), cost);
                }
            }
            return best.Grid;
        }

        /// <summary>
        /// Output rows per im2col band: as many whole rows as keep the column block of one
        /// group under <paramref name="maxBytes"/>, and at least 256 pixels wide when the
        /// output has that many (a narrow GEMM runs cuBLAS poorly).
        /// </summary>
        public static long BandRows(ConvProblem p, long maxBytes = MaxBandBytes)
        {
            long rows = Rows(p);
            long qw = p.Out[p.Spatial - 1];
            long bandRows = 1;
            while (bandRows * 2 * qw * p.Kg * 4 < maxBytes && bandRows * 2 <= rows)
                bandRows *= 2;
            if (bandRows * qw < 256 && bandRows < rows)
                bandRows = Math.Min(rows, (256 + qw - 1) / qw);
            return bandRows;
        }

        /// <summary>The output rows over which the GEMM algorithm bands: (depth x) height.</summary>
        public static long Rows(ConvProblem p)
            => p.Spatial == 2 ? p.Out[0] : (long)p.Out[0] * p.Out[1];
    }
}

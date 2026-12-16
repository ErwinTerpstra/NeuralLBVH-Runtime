
using System;
using System.Threading;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.InferenceEngine;
using Unity.Jobs;
using Unity.Jobs.LowLevel.Unsafe;
using Unity.Mathematics;

namespace NLBVH
{
	/// <summary>
	/// Implements the neural warp pipeline using the Inference Engine CPU backend (Burst jobs)
	/// </summary>
	public class NeuralWarpCPU : NeuralWarp
	{
		private const int BATCH_SIZE = 1024;

		private NativeArray<Bounds> partialBounds;

		private NativeReference<NormalizationParams> normalizationParams;

		public NeuralWarpCPU(int sampleCount = DEFAULT_SAMPLE_COUNT) : base(BackendType.CPU, sampleCount)
		{
			partialBounds = new NativeArray<Bounds>(JobsUtility.MaxJobThreadCount, Allocator.Persistent);
			normalizationParams = new NativeReference<NormalizationParams>(Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
		}

		public override void Dispose()
		{
			base.Dispose();

			if (partialBounds.IsCreated)
			{
				partialBounds.Dispose();
				partialBounds = default;
			}

			if (normalizationParams.IsCreated)
			{
				normalizationParams.Dispose();
				normalizationParams = default;
			}
		}

		private void PinTensorMemory(out NativeArray<float3> centroids, out CPUTensorData centroidsData)
		{
			centroidsData = CPUTensorData.Pin(centroidsTensor);
			centroids = centroidsData.array.GetNativeArrayHandle<float>().Reinterpret<float3>(sizeof(float));
		}

		public Input PrepareInput(int elementCount)
		{
			Allocate(elementCount);

			PinTensorMemory(out var centroids, out _);

			return new Input()
			{
				centroids = centroids
			};
		}

		public Output WarpCentroids(JobHandle dependency)
		{
			PinTensorMemory(out var centroids, out var centroidsData);

			for (int i = 0; i < JobsUtility.MaxJobThreadCount; ++i)
				partialBounds[i] = Bounds.Empty;

			// Calculate bounds
			var calculateBoundsJob = new CalculatePartialBoundsJob()
			{
				points = centroids,
				partialBounds = partialBounds
			};

			dependency = calculateBoundsJob.Schedule(centroids.Length, BATCH_SIZE, dependency);

			// reduce bounds
			var reduceBoundsJob = new ReduceBoundsJob()
			{
				partialBounds = partialBounds,
				normalizationParams = normalizationParams
			};

			dependency = reduceBoundsJob.Schedule(dependency);

			// Normalize points
			var normalizeJob = new NormalizationJob()
			{
				points = centroids,
				normalizationParams = normalizationParams
			};

			dependency = normalizeJob.Schedule(centroids.Length, BATCH_SIZE, dependency);

			// Set input dependency
			centroidsData.fence = dependency;

			// Run the model
			worker.Schedule();

			// Get output
			var output = worker.PeekOutput("warp_knots") as Tensor<float>;

			var knotsData = CPUTensorData.Pin(output);
			var warpKnots = knotsData
								.array
								.GetNativeArrayHandle<float>()
								.GetSubArray(0, 9)
								.Reinterpret<float3>(sizeof(float));
			dependency = knotsData.fence;

			// Warp job
			var warpJob = new WarpJob()
			{
				normalizationParams = normalizationParams,
				warpKnots = warpKnots,
				points = centroids,
			};

			dependency = warpJob.Schedule(centroids.Length, BATCH_SIZE, dependency);

			return new Output()
			{
				dependency = dependency,
				warpedCentroids = centroids,
			};
		}

		public struct Input
		{
			public NativeArray<float3> centroids;
		}

		public struct Output
		{
			public JobHandle dependency;

			public NativeArray<float3> warpedCentroids;
		}

		[BurstCompile(CompileSynchronously = true)]
		private struct CalculatePartialBoundsJob : IJobParallelForBatch
		{
			[NativeSetThreadIndex]
			private int threadIdx;

			[ReadOnly]
			public NativeArray<float3> points;

			[NativeDisableContainerSafetyRestriction]
			public NativeArray<Bounds> partialBounds;

			public void Execute(int startIndex, int count)
			{
				float3 min = partialBounds[threadIdx].min;
				float3 max = partialBounds[threadIdx].max;

				for (int i = startIndex; i < startIndex + count; ++i)
				{
					min = math.min(min, points[i]);
					max = math.max(max, points[i]);
				}

				partialBounds[threadIdx] = new Bounds(min, max);
			}
		}

		[BurstCompile(CompileSynchronously = true)]
		private struct ReduceBoundsJob : IJob
		{
			[ReadOnly]
			public NativeArray<Bounds> partialBounds;

			[WriteOnly]
			public NativeReference<NormalizationParams> normalizationParams;

			public void Execute()
			{
				float3 min = partialBounds[0].min;
				float3 max = partialBounds[0].max;

				for (int i = 1; i < JobsUtility.MaxJobThreadCount; ++i)
				{
					min = math.min(min, partialBounds[i].min);
					max = math.max(max, partialBounds[i].max);
				}

				// Sort axis order: longest axis last
				// (Current implementations put the Z dimension highest in the Morton codes)
				var o = new int3(0, 1, 2);
				var e = max - min;

				if (e[o.x] > e[o.y])
					(o.x, o.y) = (o.y, o.x);

				if (e[o.y] > e[o.z])
					(o.y, o.z) = (o.z, o.y);

				if (e[o.x] > e[o.y])
					(o.x, o.y) = (o.y, o.x);

				normalizationParams.Value = new NormalizationParams(o, new Bounds(min, max));
			}
		}

		[BurstCompile(CompileSynchronously = true)]
		private struct NormalizationJob : IJobParallelForBatch
		{
			[ReadOnly]
			public NativeReference<NormalizationParams> normalizationParams;

			public NativeArray<float3> points;

			public void Execute(int startIndex, int count)
			{
				var bounds = normalizationParams.Value.bounds;
				var order = normalizationParams.Value.axisOrder;

				for (int index = startIndex; index < startIndex + count; ++index)
				{
					float3 p = bounds.Normalize(points[index]);
					points[index] = new float3(p[order.x], p[order.y], p[order.z]);
				}
			}
		}

		[BurstCompile(CompileSynchronously = true)]
		private struct WarpJob : IJobParallelForBatch
		{
			[ReadOnly]
			public NativeReference<NormalizationParams> normalizationParams;

			[ReadOnly]
			public NativeArray<float3> warpKnots;

			public NativeArray<float3> points;

			public void Execute(int startIndex, int count)
			{
				Span<float> thresholds = stackalloc float[5];
				thresholds[0] = 0.0f;
				thresholds[4] = 1.0f;

				for (int index = startIndex; index < startIndex + count; ++index)
				{
					float3 point = points[index];

					for (int a = 0; a < 3; ++a)
					{
						float p = point[a];
						float3 k = warpKnots[a];

						// Copy knot positions to local thresholds array
						thresholds[1] = k[0];
						thresholds[2] = k[1];
						thresholds[3] = k[2];

						// Determine in which segment idx this point falls
						int3 i3 = new int3(p >= k);
						int i = i3.x + i3.y + i3.z;

						// Warp the position
						float lo = thresholds[i];
						float hi = thresholds[i + 1];
						float f = (p - lo) / (hi - lo);
						p = (i + f) * 0.25f;

						point[a] = p;
					}

					points[index] = point;
				}
			}
		}
	}
}

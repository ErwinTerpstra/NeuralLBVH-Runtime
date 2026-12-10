
using System;
using Unity.Burst;
using Unity.Collections;
using Unity.InferenceEngine;
using Unity.Jobs;
using Unity.Mathematics;

namespace NLBVH
{
	/// <summary>
	/// Implements the neural warp pipeline using the Inference Engine CPU backend (Burst jobs)
	/// </summary>
	public class NeuralWarpCPU : NeuralWarp
	{
		private NativeReference<NormalizationParams> normalizationParams;

		public NeuralWarpCPU(int sampleCount = DEFAULT_SAMPLE_COUNT) : base(BackendType.CPU, sampleCount)
		{
			normalizationParams = new NativeReference<NormalizationParams>(Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
		}

		public override void Dispose()
		{
			base.Dispose();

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

			// Calculate bounds
			var calculateBoundsJob = new CalculateBoundsJob()
			{
				points = centroids,
				normalizationParams = normalizationParams,
			};

			dependency = calculateBoundsJob.Schedule(dependency);

			// Normalize points
			var normalizeJob = new NormalizationJob()
			{
				points = centroids,
				normalizationParams = normalizationParams
			};

			dependency = normalizeJob.Schedule(centroids.Length, 256, dependency);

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

			dependency = warpJob.Schedule(centroids.Length, 256, dependency);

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
		private struct CalculateBoundsJob : IJob
		{
			[ReadOnly]
			public NativeArray<float3> points;

			[WriteOnly]
			public NativeReference<NormalizationParams> normalizationParams;

			public void Execute()
			{
				float3 min = points[0];
				float3 max = points[0];

				for (int i = 1; i < points.Length; ++i)
				{
					min = math.min(min, points[i]);
					max = math.max(max, points[i]);
				}

				// Sort axis order: longest axis last
				// (Current implementations put the Z dimension highest in the Morton codes)
				var o = AxisOrder.DEFAULT;
				var e = max - min;

				if (e[o.a0] > e[o.a1])
					(o.a0, o.a1) = (o.a1, o.a0);

				if (e[o.a1] > e[o.a2])
					(o.a1, o.a2) = (o.a2, o.a1);

				if (e[o.a0] > e[o.a1])
					(o.a0, o.a1) = (o.a1, o.a0);

				normalizationParams.Value = new NormalizationParams(o, new Bounds(min, max));
			}
		}

		[BurstCompile(CompileSynchronously = true)]
		private struct NormalizationJob : IJobParallelFor
		{
			[ReadOnly]
			public NativeReference<NormalizationParams> normalizationParams;

			public NativeArray<float3> points;

			public void Execute(int index)
			{
				var bounds = normalizationParams.Value.bounds;
				var order = normalizationParams.Value.axisOrder;

				float3 p = bounds.Normalize(points[index]);
				points[index] = order.Permute(p);
			}
		}

		[BurstCompile(CompileSynchronously = true)]
		private struct WarpJob : IJobParallelFor
		{
			[ReadOnly]
			public NativeReference<NormalizationParams> normalizationParams;

			[ReadOnly]
			public NativeArray<float3> warpKnots;

			public NativeArray<float3> points;

			public void Execute(int index)
			{
				Span<float> thresholds = stackalloc float[5];
				thresholds[0] = 0.0f;
				thresholds[4] = 1.0f;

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

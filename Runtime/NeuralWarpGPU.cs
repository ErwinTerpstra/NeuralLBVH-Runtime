
using System;
using System.Linq;
using Unity.Burst;
using Unity.Collections;
using Unity.InferenceEngine;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace NLBVH
{
	/// <summary>
	/// Implements the neural warp pipeline using the Inference Engine using the GPU Compute backend
	/// </summary>
	public class NeuralWarpGPU : NeuralWarp
	{
		private const int GROUP_SIZE = 64;

		private readonly ComputeShader computeShader;

		private readonly int calculateNormalizationKernel;

		private readonly int normalizationKernel;

		private readonly int warpKernel;

		private NativeArray<float3> centroidsHost;

		private ComputeBuffer normalizationParams;

		public NeuralWarpGPU(int sampleCount = DEFAULT_SAMPLE_COUNT) : base(BackendType.GPUCompute, sampleCount)
		{
			computeShader = Resources.Load<ComputeShader>("NeuralWarp");
			calculateNormalizationKernel = computeShader.FindKernel("CalculateNormalizationParams");
			normalizationKernel = computeShader.FindKernel("NormalizeCentroids");
			warpKernel = computeShader.FindKernel("WarpCentroids");

			normalizationParams = new ComputeBuffer(1, sizeof(float) * 6 + sizeof(int) * 3, ComputeBufferType.Structured, ComputeBufferMode.Immutable);

			computeShader.SetBuffer(calculateNormalizationKernel, "_NormalizationParams", normalizationParams);
			computeShader.SetBuffer(normalizationKernel, "_NormalizationParams", normalizationParams);
		}

		public override void Dispose()
		{
			base.Dispose();

			if (centroidsHost.IsCreated)
			{
				centroidsHost.Dispose();
				centroidsHost = default;
			}

			if (normalizationParams.IsValid())
			{
				normalizationParams.Dispose();
				normalizationParams = default;
			}
		}

		private void PinInputTensor(out ComputeBuffer centroids, out ComputeTensorData centroidsData)
		{
			centroidsData = ComputeTensorData.Pin(centroidsTensor);
			centroids = centroidsData.buffer;
		}

		private void PinOutputTensor(out ComputeBuffer warpKnots, out ComputeTensorData warpKnotsData)
		{
			var knotsTensor = worker.PeekOutput("warp_knots") as Tensor<float>;

			warpKnotsData = ComputeTensorData.Pin(knotsTensor);
			warpKnots = warpKnotsData.buffer;
		}

		public Input PrepareInput(int elementCount, NativeSlice<float3> centroids)
		{
			Allocate(elementCount);

			if (!centroidsHost.IsCreated || centroidsHost.Length < elementCount)
			{
				if (centroidsHost.IsCreated)
					centroidsHost.Dispose();

				centroidsHost = new NativeArray<float3>(elementCount, Allocator.Persistent);
			}

			PinInputTensor(out var centroidsBuffer, out _);

			computeShader.SetBuffer(calculateNormalizationKernel, "_Centroids", centroidsBuffer);
			computeShader.SetBuffer(normalizationKernel, "_Centroids", centroidsBuffer);
			computeShader.SetBuffer(warpKernel, "_Centroids", centroidsBuffer);

			computeShader.SetInt("_PrimCount", elementCount);

			// Sentis doesn't allocate their compute buffers with the subupdated flag, 
			// so we can't use BeginWrite(), and need to copy the slice to another NativeArray first
			var centroidsData = centroidsHost.GetSubArray(0, centroids.Length);
			centroids.CopyTo(centroidsData);
			centroidsBuffer.SetData(centroidsData);

			return new Input()
			{
				centroids = centroidsBuffer
			};
		}

		public Output WarpCentroids(CommandBuffer cmd)
		{
			int groupCount = (centroidsTensor.shape[1] + GROUP_SIZE - 1) / GROUP_SIZE;

			// Calculate bounds
			cmd.DispatchCompute(computeShader, calculateNormalizationKernel, 1, 1, 1);

			// Normalize points
			cmd.DispatchCompute(computeShader, normalizationKernel, groupCount, 1, 1);

			// Run the model
			cmd.ScheduleWorker(worker);

			// Warp centroids
			PinOutputTensor(out var warpKnots, out _);
			computeShader.SetBuffer(warpKernel, "_WarpKnots", warpKnots);

			cmd.DispatchCompute(computeShader, warpKernel, groupCount, 1, 1);

			// Centroids are warped in-place, so get the input again to
			// return as output buffer
			PinInputTensor(out var centroids, out _);

			return new Output()
			{
				warpedCentroids = centroids,
			};
		}

		public struct Input
		{
			public ComputeBuffer centroids;
		}

		public struct Output
		{
			public ComputeBuffer warpedCentroids;
		}


	}
}

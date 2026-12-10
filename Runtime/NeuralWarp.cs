using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.InferenceEngine;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace NLBVH
{
	/// <summary>
	/// Base class for neural warp models. 
	/// Handles the Inference Engine worker and tensor creation
	/// </summary>
	public class NeuralWarp : IDisposable
	{
		public const int DEFAULT_SAMPLE_COUNT = 2048;

		protected readonly int sampleCount;

		protected readonly Worker worker;

		protected readonly FunctionalGraph graph;

		protected Tensor<float> centroidsTensor;

		protected Tensor<int> sampleSizeTensor;

		public NeuralWarp(BackendType backendType, int sampleCount)
		{
			this.sampleCount = sampleCount;

			string modelFile = backendType == BackendType.GPUCompute ? "NeuralWarpMatMul" : "NeuralWarpScatter";
			var modelAsset = Resources.Load<ModelAsset>(modelFile);
			var model = ModelLoader.Load(modelAsset);

			graph = new FunctionalGraph();

			var inputCentroids = graph.AddInput<float>(new DynamicTensorShape(-1, 3), name: "centroids");
			var inputSampleSize = graph.AddInput<int>(TensorShape.Ones(1), name: "sample_size");

			// Unsqueeze to (1, N, D)
			inputCentroids = inputCentroids.Unsqueeze(0);

			// Run model forward
			var modelOutputs = Functional.Forward(model, inputCentroids, inputSampleSize);

			// Squeeze batch dim
			var outputKnots = modelOutputs[0].Squeeze();
			graph.AddOutput(outputKnots, name: "warp_knots");

			worker = new Worker(graph.Compile(), backendType);

			// Set sample size
			sampleSizeTensor = new Tensor<int>(TensorShape.Ones(1), new int[] { sampleCount });
			worker.SetInput("sample_size", sampleSizeTensor);
		}

		public virtual void Dispose()
		{
			worker?.Dispose();
			centroidsTensor?.Dispose();
			sampleSizeTensor?.Dispose();
		}

		protected void Allocate(int elementCount)
		{
			// Create the input tensor
			if (centroidsTensor == null || centroidsTensor.shape[0] != elementCount)
			{
				if (centroidsTensor != null)
					centroidsTensor.Dispose();

				centroidsTensor = new Tensor<float>(new TensorShape(elementCount, 3));
				worker.SetInput("centroids", centroidsTensor);
			}

			// Make sure sample counts don't exceed total number of elements
			int samplesToUse = math.min(elementCount, sampleCount);
			if (sampleSizeTensor.backendType == BackendType.CPU)
				sampleSizeTensor[0] = samplesToUse; // CPU tensors we can write directly
			else
				WriteSingleTensorValue(sampleSizeTensor, samplesToUse);
		}

		// Helper hack to write a single value to a tensor without allocating a native/managed array on the heap
		private unsafe void WriteSingleTensorValue<T>(Tensor tensor, T value) where T : unmanaged
		{
			var data = tensor.dataOnBackend;
			T* dataPointer = &value;

			NativeArray<T> array = NativeArrayUnsafeUtility.ConvertExistingDataToNativeArray<T>(dataPointer, 1, Allocator.None);
			NativeArrayUnsafeUtility.SetAtomicSafetyHandle(ref array, AtomicSafetyHandle.Create());
			data.Upload(array, array.Length);
		}

		public void DebugCentroids()
		{
			string message = $"Centroids ({GetType().Name}):\n";
			var cpuTensor = centroidsTensor.ReadbackAndClone();

			const int limit = 100;
			for (int i = 0; i < Math.Min(centroidsTensor.shape[0], limit); ++i)
			{
				float x = cpuTensor[i, 0];
				float y = cpuTensor[i, 1];
				float z = cpuTensor[i, 2];

				message += $"#{i}: {x:n10}; {y:n10}; {z:n10}\n";
			}

			Debug.Log(message);

			message = $"Errors ({GetType().Name}):\n";
			for (int i = 0; i < centroidsTensor.shape[0]; ++i)
			{
				for (int a = 0; a < 3; ++a)
				{
					double d = cpuTensor[i, a];

					if (math.isnan(d) || math.isinf(d))
						message += $"#{i}: NaN/Inf\n";
				}
			}

			Debug.Log(message);
		}

		public void DebugKnots()
		{
			string message = $"Knots ({GetType().Name}):\n";
			var knotsTensor = worker.PeekOutput("warp_knots") as Tensor<float>;
			var cpuTensor = knotsTensor.ReadbackAndClone();

			for (int a = 0; a < 3; ++a)
			{
				float t0 = cpuTensor[a, 0];
				float t1 = cpuTensor[a, 1];
				float t2 = cpuTensor[a, 2];

				message += $"#{a}: {t0:n10}; {t1:n10}; {t2:n10}\n";
			}

			Debug.Log(message);
		}

		public struct AxisOrder
		{
			public static readonly AxisOrder DEFAULT = new()
			{
				a0 = 0,
				a1 = 1,
				a2 = 2
			};

			public int a0, a1, a2;

			public int this[int i]
			{
				get
				{
					switch (i)
					{
						case 0: return a0;
						case 1: return a1;
						case 2: return a2;
						default:
							return -1;
					}
				}
				set
				{
					switch (i)
					{
						case 0: a0 = value; break;
						case 1: a1 = value; break;
						case 2: a2 = value; break;
					}
				}
			}

			public float3 Permute(float3 p)
			{
				return new float3(
					p[a0],
					p[a1],
					p[a2]
				);
			}

			public int Rank(int axis)
			{
				if (axis == a0)
					return 0;

				if (axis == a1)
					return 1;

				return 2;
			}
		}

		public readonly struct NormalizationParams
		{
			public readonly AxisOrder axisOrder;

			public readonly Bounds bounds;

			public NormalizationParams(AxisOrder axisOrder, Bounds bounds)
			{
				this.axisOrder = axisOrder;
				this.bounds = bounds;
			}
		}

	}
}

# Neural LBVH

Unity runtime for the Neural LBVH model, which warps input points for more optimal LBVH generation.

## Requirements

Tested with Unity 6000.3.25f1 and the following dependencies:

- `com.unity.mathematics`: 1.2.6
- `com.unity.collections`: 2.6.8
- `com.unity.burst`: 1.8.30
- `com.unity.ai.inference`: 2.6.1

## Usage

The runtime works using Unity Inference Engine (formerly Unity Sentis) to run inference and provides the pre- and postprocessing logic required to fully process a point cloud.

Two main interfaces available are `NeuralWarpCPU` and `NeuralWarpGPU`, which use the Inference Engine CPU backend (Burst + Jobs) and GPU Compute backend respectively.

Example usage (CPU):

```cs
// Your centroids from your mesh or simulation data
var centroids = new NativeArray<float3>(...);

// Create a neural warp instance
// This loads the model and creates the inference worker
var neuralWarp = new NLBVH.NeuralWarpCPU();

// Allocate the input tensors and retrieve a NativeArray to copy the data to
var input = neuralWarp.PrepareInput(centroids.Length);
centroids.CopyTo(input.centroids);

var output = neuralWarp.WarpCentroids(default) // Optionally pass in job dependency

// Pass the warped centroids to your BVH builder
// Note that the dependency is passed to the builder
// If the builder runs synchronously, make sure to call output.dependency.Complete()
BuildBVH(output.warpedCentroids, output.dependency)
```

The GPU version has a slightly different interface, allowing passing in GraphicsBuffers and scheduling using CommandBuffers.

Example usage (GPU):

```cs
// Your centroids from your mesh or simulation data
var centroids = new NativeArray<float3>(...);

// Create a neural warp instance
// This loads the model and creates the inference worker
var neuralWarp = new NLBVH.NeuralWarpGPU();

// Allocate the input tensors and upload the centroids
// NOTE: The use-case where the centroids are already GPU resident is not supported yet.
var input = neuralWarp.PrepareInput(centroids.Length, centroids.Slice(0, centroids.Length));

// Create a command buffer to record the model's command
var cmd = new CommandBuffer();

// Schedule commands to perform the centroids warp
var output = neuralWarp.WarpCentroids(cmd);

// Pass the warped centroids to your BVH builder
// Record in the same command buffer to handle synchronization
BuildBVH(cmd, output.warpedCentroids);

// Dispatch the command buffer
// Note that the Unity Inference Engine doesn't support Async Compute
Graphics.ExecuteCommandBuffer(cmd);
```

In both cases, the centroids returned in `output.warpedCentroids` are already normalized and can directly be passed to Morton code calculation.

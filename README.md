# Neural LBVH

Unity runtime for the Neural LBVH model, which warps input points for more optimal LBVH generation.

## Requirements

Tested with Unity 6000.3.25f1 and the following dependencies:
- `com.unity.mathematics`: "1.2.6",
- `com.unity.collections`: "2.6.8",
- `com.unity.burst`: "1.8.30",
- `com.unity.ai.inference`: "2.6.1"

## Usage

The runtime works using Unity Inference Engine (formerly Unity Sentis) to run inference and provides the pre- and postprocessing logic required to fully process a point cloud.

Two main interfaces available are `NeuralWarpCPU` and `NeuralWarpGPU`, which use the Inference Engine CPU backend (Burst) and GPU Compute backend respectively.
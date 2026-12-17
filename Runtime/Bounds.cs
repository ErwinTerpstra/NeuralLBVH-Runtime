
using Unity.Mathematics;

namespace NLBVH
{
	/// <summary>
	/// AABB represented by min/max corners
	/// </summary>
	public readonly struct Bounds
	{
		public static readonly Bounds Empty = new Bounds(float.MaxValue, float.MinValue);

		public readonly float3 min, max;

		private readonly float3 normalizationScale;

		public float3 Center => min + (max - min) * 0.5f;

		public float3 Extents => max - min;

		public Bounds(float3 min, float3 max)
		{
			this.min = min;
			this.max = max;

			normalizationScale = 1.0f / math.max(max - min, 1e-8f);
		}

		public float3 Normalize(float3 point)
		{
			return math.min(math.max((point - min) * normalizationScale, 0.0f), 1.0f);
		}
	}
}
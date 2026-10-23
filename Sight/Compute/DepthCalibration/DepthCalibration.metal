//
//  DepthCalibration.metal
//  Fabric
//

#include <metal_stdlib>
using namespace metal;

// Mirrors DepthCalibrationNode's RemapUniforms exactly.
struct DepthCalibrationRemapUniforms
{
    float near;
    float far;
};

/// A small anchor set is fit once per invocation, then consumed by the remap pass.
/// No GPU-to-CPU transfer or shared coefficient cache is needed.
kernel void depthCalibrationFitRelativeDepth(
    texture2d<float, access::read> relativeDepth [[texture(0)]],
    constant float4 *anchors [[buffer(0)]],
    device float2 &coefficients [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    if (count == 0) { coefficients = float2(1, 0); return; }
    float sumRelative = 0, sumKnown = 0;
    for (uint index = 0; index < count; ++index) {
        uint2 texel = uint2(clamp(anchors[index].xy, float2(0),
            float2(relativeDepth.get_width() - 1, relativeDepth.get_height() - 1)));
        sumRelative += relativeDepth.read(texel).r;
        sumKnown += anchors[index].z;
    }
    float meanRelative = sumRelative / count, meanKnown = sumKnown / count;
    float covariance = 0, variance = 0;
    for (uint index = 0; index < count; ++index) {
        uint2 texel = uint2(clamp(anchors[index].xy, float2(0),
            float2(relativeDepth.get_width() - 1, relativeDepth.get_height() - 1)));
        float delta = relativeDepth.read(texel).r - meanRelative;
        covariance += delta * (anchors[index].z - meanKnown);
        variance += delta * delta;
    }
    float scale = count > 1 && variance > 1e-6 ? covariance / variance : 1;
    coefficients = float2(scale, meanKnown - scale * meanRelative);
}

/// Remaps ZipDepth's affine-invariant relative depth into Satin's reverse-Z
/// NDC depth: metricDepth = scale * relative + offset, then
/// ndc = near * (far - metricDepth) / (metricDepth * (far - near)) --
/// derived from Satin's own perspectiveMatrixf (SatinCore/Transforms.mm),
/// not a generic textbook formula, so it matches what Satin's rasterizer
/// actually produces for real geometry at the same near/far.
kernel void depthCalibrationRemapToSceneDepth(
    texture2d<float, access::read> relativeDepth [[texture(0)]],
    texture2d<float, access::write> sceneDepth [[texture(1)]],
    constant DepthCalibrationRemapUniforms &uniforms [[buffer(0)]],
    constant float2 &coefficients [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
)
{
    float relative = relativeDepth.read(gid).r;
    float metricDepth = coefficients.x * relative + coefficients.y;
    // Guard the divide below: a metricDepth at or behind near is invalid input,
    // not a value the affine fit should ever legitimately produce.
    metricDepth = max(metricDepth, uniforms.near);

    float ndcDepth = uniforms.near * (uniforms.far - metricDepth)
        / (metricDepth * (uniforms.far - uniforms.near));

    sceneDepth.write(float4(saturate(ndcDepth), 0.0, 0.0, 1.0), gid);
}

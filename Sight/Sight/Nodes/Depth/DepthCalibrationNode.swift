//
//  DepthCalibrationNode.swift
//  Fabric
//

import Fabric
import Foundation
import Metal
import Satin
import simd

/// Calibrates an affine-invariant relative depth image (e.g. Zip Depth's
/// output) into Satin's reverse-Z scene depth, using a handful of
/// image-space points with known metric depth as calibration anchors.
///
/// Monocular relative-depth models are only correct up to an unknown global
/// scale and shift per image: metricDepth = scale * relativeDepth + offset.
/// Given calibration points (e.g. face landmarks with a known world-space Z),
/// this node solves that affine fit by least squares and remaps every texel
/// through it, then through Satin's own reverse-Z projection formula --
/// derived from `perspectiveMatrixf` in SatinCore/Transforms.mm, not a
/// generic textbook formula, so it matches what Satin's rasterizer actually
/// produces at the same near/far for real geometry.
public final class DepthCalibrationNode: Node
{
    override public class var name: String { "Depth Calibration" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String {
        "Calibrates affine-invariant relative depth (e.g. Zip Depth) into Satin's reverse-Z scene depth, using image-space points with known metric depth as calibration anchors."
    }

    override public class func registerPorts(context: Context) -> [(name: String, port: Fabric.Port)]
    {
        super.registerPorts(context: context) + [
            ("inputRelativeDepth", NodePort<FabricImage>(
                name: "Relative Depth",
                kind: .Inlet,
                description: "Single-channel Float32 affine-invariant relative depth, e.g. from Zip Depth"
            )),
            ("inputImagePoints", NodePort<ContiguousArray<simd_float2>>(
                name: "Image Points",
                kind: .Inlet,
                description: "Calibration points in unit coordinates, matching the image the relative depth was estimated from"
            )),
            ("inputKnownDepths", NodePort<ContiguousArray<Float>>(
                name: "Known Depths",
                kind: .Inlet,
                description: "Known metric depth at each calibration point, matched to Image Points by index"
            )),
            ("inputNear", ParameterPort(parameter: FloatParameter(
                "Near", 0.01, 0.001, 1000.0, .slider, "Near clipping distance, matching the camera that will render occluded geometry"
            ))),
            ("inputFar", ParameterPort(parameter: FloatParameter(
                "Far", 100.0, 0.001, 1000.0, .slider, "Far clipping distance, matching the camera that will render occluded geometry"
            ))),
            ("outputSceneDepth", NodePort<FabricImage>(
                name: "Scene Depth",
                kind: .Outlet,
                description: "Reverse-Z NDC depth for the given near/far, single-channel Float32"
            )),
        ]
    }

    public var inputRelativeDepth: NodePort<FabricImage> { port(named: "inputRelativeDepth") }
    public var inputImagePoints: NodePort<ContiguousArray<simd_float2>> { port(named: "inputImagePoints") }
    public var inputKnownDepths: NodePort<ContiguousArray<Float>> { port(named: "inputKnownDepths") }
    public var inputNear: ParameterPort<Float> { port(named: "inputNear") }
    public var inputFar: ParameterPort<Float> { port(named: "inputFar") }
    public var outputSceneDepth: NodePort<FabricImage> { port(named: "outputSceneDepth") }

    private var samplePipeline: MTLComputePipelineState?
    private var remapPipeline: MTLComputePipelineState?

    // Mirrors DepthCalibrationRemapUniforms in DepthCalibration.metal.
    private struct RemapUniforms {
        var near: Float
        var far: Float
    }

    public required init(context: Context)
    {
        super.init(context: context)
        self.setupComputePipelines()
    }

    public required init(from decoder: any Decoder) throws
    {
        try super.init(from: decoder)
        self.setupComputePipelines()
    }

    private func setupComputePipelines()
    {
        let device = self.context.device
        guard
            let shaderURL = Bundle(for: DepthCalibrationNode.self).url(
                forResource: "DepthCalibration",
                withExtension: "metal",
                subdirectory: "Compute/DepthCalibration"
            ),
            let source = try? String(contentsOf: shaderURL, encoding: .utf8),
            let library = try? device.makeLibrary(source: source, options: nil)
        else
        {
            // Without this, a missing resource or shader compile failure
            // leaves both pipelines nil and execute() throws "unavailable"
            // every frame with no clue why -- indistinguishable from a
            // build/packaging mistake unless it's logged here.
            print("Depth Calibration: could not load or compile DepthCalibration.metal")
            return
        }

        func pipeline(_ name: String) -> MTLComputePipelineState?
        {
            guard let function = library.makeFunction(name: name) else
            {
                print("Depth Calibration: missing Metal function \(name)")
                return nil
            }
            return try? device.makeComputePipelineState(function: function)
        }

        self.samplePipeline = pipeline("depthCalibrationFitRelativeDepth")
        self.remapPipeline = pipeline("depthCalibrationRemapToSceneDepth")
    }

    override public func execute(
        renderer: GraphRenderer,
        executionInfo: GraphExecutionInfo,
        renderPassDescriptor: MTLRenderPassDescriptor,
        commandBuffer: MTLCommandBuffer
    ) throws
    {
        guard let relativeDepthImage = self.inputRelativeDepth.value else
        {
            self.outputSceneDepth.send(nil)
            return
        }
        guard let samplePipeline, let remapPipeline else
        {
            throw FabricError(
                .execution(.gpu),
                severity: .recoverable,
                message: "Depth Calibration compute kernels are unavailable"
            )
        }

        let width = relativeDepthImage.texture.width
        let height = relativeDepthImage.texture.height
        let near = self.inputNear.value ?? 0.01
        let far = max(self.inputFar.value ?? 100.0, near + 0.001)

        let outputImage = try renderer.newImage(withWidth: width, height: height, format: .r32Float)
        outputImage.texture.label = "Depth Calibration Scene Depth"

        commandBuffer.pushDebugGroup("Depth Calibration \(width)×\(height)")
        defer { commandBuffer.popDebugGroup() }

        let coefficients = try encodeCalibration(samplePipeline: samplePipeline,
            relativeDepthTexture: relativeDepthImage.texture, presentationWidth: width,
            presentationHeight: height, commandBuffer: commandBuffer)
        var uniforms = RemapUniforms(near: near, far: far)

        guard let remapEncoder = commandBuffer.makeComputeCommandEncoder() else
        {
            throw FabricError(
                .execution(.gpu),
                severity: .recoverable,
                message: "Could not create the Depth Calibration remap encoder"
            )
        }
        remapEncoder.label = "Depth Calibration Remap"
        remapEncoder.setComputePipelineState(remapPipeline)
        remapEncoder.setTexture(relativeDepthImage.texture, index: 0)
        remapEncoder.setTexture(outputImage.texture, index: 1)
        remapEncoder.setBytes(&uniforms, length: MemoryLayout<RemapUniforms>.stride, index: 0)
        remapEncoder.setBuffer(coefficients, offset: 0, index: 1)
        remapEncoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
        remapEncoder.endEncoding()

        self.outputSceneDepth.send(outputImage)
    }

    /// The fit feeds this invocation's GPU remap directly. There is no CPU readback,
    /// shared delayed coefficient state, or Iterator-specific bookkeeping.
    private func encodeCalibration(samplePipeline: MTLComputePipelineState,
                                   relativeDepthTexture: MTLTexture,
                                   presentationWidth: Int, presentationHeight: Int,
                                   commandBuffer: MTLCommandBuffer) throws -> MTLBuffer {
        let imagePoints = inputImagePoints.value ?? []
        let knownDepths = inputKnownDepths.value ?? []
        let pointCount = min(imagePoints.count, knownDepths.count)
        let width = Float(presentationWidth)
        let height = Float(presentationHeight)
        let aspect = height / width
        var anchors: [simd_float4] = []
        anchors.reserveCapacity(pointCount)
        for index in 0..<pointCount {
            let point = imagePoints[index]
            anchors.append(simd_float4(remap(point.x, -1, 1, 0, width),
                remap(point.y, -aspect, aspect, 0, height), knownDepths[index], 0))
        }
        // One dummy element keeps empty-anchor storage valid; the fit returns identity.
        if anchors.isEmpty { anchors.append(.zero) }
        guard let anchorBuffer = context.device.makeBuffer(bytes: anchors,
                length: anchors.count * MemoryLayout<simd_float4>.stride),
              let coefficients = context.device.makeBuffer(length: MemoryLayout<simd_float2>.stride,
                options: .storageModePrivate),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw FabricError(.execution(.outOfMemory), severity: .recoverable,
                              message: "Could not allocate Depth Calibration fit storage")
        }
        var count = UInt32(pointCount)
        encoder.label = "Depth Calibration Fit"
        encoder.setComputePipelineState(samplePipeline)
        encoder.setTexture(relativeDepthTexture, index: 0)
        encoder.setBuffer(anchorBuffer, offset: 0, index: 0)
        encoder.setBuffer(coefficients, offset: 0, index: 1)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 2)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        return coefficients
    }
}

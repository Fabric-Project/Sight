import Fabric
import Metal
import MetalPerformanceShaders
import MPSMediaPipe
import simd

/// Graph-ordered encoding with independently owned per-invocation storage.
/// Only an explicitly synchronous result request drains the frame's current segment.
enum MPSFrameEncoding {
    static func crop(preprocessor: MediaPipeCropPreprocessor,
                     texture: MTLTexture, textureTransform: simd_float4x4,
                     centerNormalizedBottomLeft: simd_float2, sizeNormalized: simd_float2,
                     rotationRadians: Float, commandBuffer: MTLCommandBuffer) throws -> MTLBuffer {
        guard let output = commandBuffer.device.makeBuffer(length: preprocessor.outputBufferLength,
                                                            options: .storageModeShared) else {
            throw FabricError(.execution(.outOfMemory), severity: .recoverable,
                              message: "Could not allocate request-owned MediaPipe crop")
        }
        return try preprocessor.encode(texture: texture, textureTransform: textureTransform,
            centerNormalizedBottomLeft: centerNormalizedBottomLeft, sizeNormalized: sizeNormalized,
            rotationRadians: rotationRadians, outputBuffer: output, commandBuffer: commandBuffer)
    }

    /// Both timing modes decode on the graph owner. Fabric stages deferred sends under
    /// the captured node/iteration; synchronous callers use the same body after readback.
    static func complete(renderer: GraphRenderer, commandBuffer: MTLCommandBuffer,
                         synchronous: Bool, body: @escaping () throws -> Void) throws {
        if synchronous {
            try renderer.waitForGPUResults(commandBuffer: commandBuffer)
            try body()
        } else {
            try commandBuffer.addCompletion(body)
        }
    }

    static func encode(model: MediaPipeMPSGraph, inputBuffer: MTLBuffer, outputBuffers: [MTLBuffer],
                       commandBuffer: MPSCommandBuffer) throws {
        guard try model.encode(inputBuffer: inputBuffer, outputBuffers: outputBuffers, commandBuffer: commandBuffer) else {
            throw FabricError(.execution(.gpu), severity: .recoverable,
                              message: "MediaPipe did not encode the requested inference")
        }
    }
}

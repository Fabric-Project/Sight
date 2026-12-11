import Fabric
import Foundation
import Metal
import MetalPerformanceShaders
import MPSRTMPose
import Satin
import simd

/// The pool owns one reference. A recorded completion keeps its request non-unique until
/// decoding/publication (or cancellation cleanup) finishes. No weak owners or identity map.
final class RTMRequestPool<Request: AnyObject> {
    private var requests: [Request] = []
    private var nextIndex = 0
    private let makeRequest: () throws -> Request

    init(makeRequest: @escaping () throws -> Request) { self.makeRequest = makeRequest }

    func acquire() throws -> Request {
        if !requests.isEmpty {
            let index = nextIndex
            nextIndex = (index + 1) % requests.count
            if isKnownUniquelyReferenced(&requests[index]) { return requests[index] }
        }
        let request = try makeRequest()
        requests.append(request)
        return request
    }
}

enum RTMModelFamily { case person; case landmarks(RTMPoseGraphModel) }
enum RTMInferenceResult {
    case detections([RTMDetDecoder.Detection])
    case landmarks([(position: simd_float2, confidence: Float)])
}

/// Composed by nodes: model preparation, invocation storage and delivery are shared.
/// Mutable state is touched only by Fabric's execution owner. Async operations see captured
/// immutable models and exclusive requests, never this controller, nodes or ports.
final class RTMInferenceController {
    private enum PreparedModel {
        case detector(RTMDetMPSGraph, RTMRequestPool<RTMGraphRequest>)
        case pose(RTMPoseMPSGraph, RTMRequestPool<RTMGraphRequest>)
    }
    private let family: RTMModelFamily
    private var prepared: PreparedModel?
    private(set) var settings: MPSModelSettings

    init(family: RTMModelFamily, settings: MPSModelSettings) {
        self.family = family
        self.settings = settings
    }

    func enable(context: Context) throws {
        if prepared == nil { prepared = try makeModel(context: context, settings: settings) }
    }
    func disable() { prepared = nil }

    func apply(_ settings: MPSModelSettings, context: Context) throws {
        guard settings != self.settings else { return }
        if prepared != nil && !self.settings.usesSameModel(as: settings) {
            // A failed load leaves the active configuration intact.
            prepared = try makeModel(context: context, settings: settings)
        }
        self.settings = settings
    }

    private func makeModel(context: Context, settings: MPSModelSettings) throws -> PreparedModel {
        switch family {
        case .person:
            let model = try RTMDetMPSGraph(model: .person, precision: settings.graphPrecision, computeUnits: settings.graphComputeUnits,
                                          commandQueue: context.commandQueue)
            return .detector(model, RTMRequestPool { try model.makeRequest() })
        case let .landmarks(variant):
            let model = try RTMPoseMPSGraph(model: variant, precision: settings.graphPrecision, computeUnits: settings.graphComputeUnits,
                                           commandQueue: context.commandQueue)
            return .pose(model, RTMRequestPool { try model.makeRequest() })

        }
    }

    func infer(image: FabricImage, region: simd_float4 = simd_float4(0, 0, 1, 1),
               scoreThreshold: Float = 0.4, maxDetections: Int = 16,
               renderer: GraphRenderer, commandBuffer: MTLCommandBuffer,
               receive: @escaping (RTMInferenceResult) -> Void) throws {
        guard let prepared else {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "RTM model is not enabled")
        }
        let synchronous = settings.inferenceTiming == .synchronous
        switch prepared {
        case let .detector(model, pool):
            guard let commands = commandBuffer as? MPSCommandBuffer else { throw GraphReadbackError.requiresRendererCommandBuffer }
            let request = try pool.acquire()
            try model.encode(texture: image.texture, textureTransform: image.textureTransform,
                             regionOfInterest: region, request: request, commandBuffer: commands)
            let decode = { [model, request] in
                let values = request.readOutputs()
                receive(.detections(RTMDetDecoder.decode(perLevelScores: Array(values[0..<3]),
                    perLevelBoxDistances: Array(values[3..<6]), levelSizes: model.levelSizes,
                    scoreThreshold: scoreThreshold, maxDetections: maxDetections)))
            }
            if synchronous {
                try renderer.waitForGPUResults(commandBuffer: commandBuffer)
                decode()
            } else { try commandBuffer.addCompletion(decode) }
        case let .pose(model, pool):
            guard let commands = commandBuffer as? MPSCommandBuffer else { throw GraphReadbackError.requiresRendererCommandBuffer }
            let request = try pool.acquire()
            try model.encode(texture: image.texture, textureTransform: image.textureTransform,
                             regionOfInterest: region, request: request, commandBuffer: commands)
            let decode = { [model, request] in
                let values = request.readOutputs()
                receive(.landmarks(SimCCDecoder.decodeAll(simccX: values[0], simccY: values[1], keypointCount: model.keypointCount)))
            }
            if synchronous {
                try renderer.waitForGPUResults(commandBuffer: commandBuffer)
                decode()
            } else { try commandBuffer.addCompletion(decode) }

        }
    }
}

import Testing
import Foundation
import Fabric
import Metal
import MetalPerformanceShaders
import MPSMediaPipe
import simd
import Satin
import MPSZipDepth

@Suite("Sight frame readback", .serialized)
struct FrameContractReadbackTests {
    @Test("Saved inference timing maps to the shared Fabric policy")
    func timingCompatibility() throws {
        #expect(MPSInferenceTiming.synchronous.executionPolicy == .synchronous)
        #expect(MPSInferenceTiming.asynchronous.executionPolicy == .asynchronous)
        #expect(try JSONDecoder().decode(MPSInferenceTiming.self, from: Data("\"synchronous\"".utf8)) == .synchronous)
        #expect(try JSONDecoder().decode(MPSInferenceTiming.self, from: Data("\"asynchronous\"".utf8)) == .asynchronous)
    }

    @Test("Detector confidence survives document decode and interactive edits", arguments: ["pose", "hand", "shortFace", "fullFace"])
    func detectionConfidenceRoundTrip(detector: String) throws {
        let harness = try #require(GraphExecutionTestHarness())
        let node: Node
        switch detector {
        case "hand": node = MediaPipeHandDetectionNode(context: harness.context,
            settings: MPSDetectionSettings(strategy: MediaPipeDetectionMode.multi.rawValue, model: .defaults))
        case "shortFace": node = MediaPipeFaceDetectionNode(context: harness.context,
            settings: MediaPipeFaceDetectionSettings(strategy: MediaPipeDetectionMode.multi.rawValue, detectorVariant: .shortRange, model: .defaults))
        case "fullFace": node = MediaPipeFaceDetectionNode(context: harness.context,
            settings: MediaPipeFaceDetectionSettings(strategy: MediaPipeDetectionMode.multi.rawValue, detectorVariant: .fullRange, model: .defaults))
        default: node = MediaPipePoseDetectionNode(context: harness.context,
            settings: MPSDetectionSettings(strategy: MediaPipeDetectionMode.multi.rawValue, model: .defaults))
        }
        let confidence = try #require(node.findPort(named: "inputDetectionConfidence") as? ParameterPort<Float>)
        #expect(confidence.value == (detector == "fullFace" ? 0.6 : 0.5))
        #expect((confidence.parameter as? FloatParameter)?.defaultValue == (detector == "fullFace" ? 0.6 : 0.5))
        confidence.value = 0.2
        let data = try JSONEncoder().encode(node)
        let decoder = JSONDecoder()
        decoder.context = DecoderContext(documentContext: harness.context)
        let restored = try decoder.decode(type(of: node), from: data)
        let restoredConfidence = try #require(restored.findPort(named: "inputDetectionConfidence") as? ParameterPort<Float>)
        #expect(restoredConfidence.value == 0.2)
        #expect(restored.ports.filter { $0.id == restoredConfidence.id }.count == 1)
        restored.markClean()
        let parameter = try #require(restoredConfidence.parameter as? FloatParameter)
        #expect(parameter.defaultValue == (detector == "fullFace" ? 0.6 : 0.5))
        parameter.value = 0.3
        #expect(restored.isDirty)
        #expect(restoredConfidence.valueDidChange)
        #expect(restoredConfidence.value == 0.3)

        if detector == "fullFace" {
            var legacy = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            let ports = try #require(legacy["ports"] as? [[String: Any]])
            legacy["ports"] = ports.filter { ($0["name"] as? String) != "inputDetectionConfidence" }
            let oldDocument = try decoder.decode(type(of: node), from: JSONSerialization.data(withJSONObject: legacy))
            let migrated = try #require(oldDocument.findPort(named: "inputDetectionConfidence") as? ParameterPort<Float>)
            #expect(migrated.value == 0.6, "Old full-range face documents retain their former cutoff")
        }
    }

    @Test("Crop allocation never drains earlier frame work")
    func saturatedCrop() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let commands = try #require(harness.renderer.makeCommandBuffer())
        let firstRoot = try #require((commands as? MPSCommandBuffer)?.rootCommandBuffer)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 4, height: 4, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .shaderRead
        let texture = try #require(harness.context.device.makeTexture(descriptor: descriptor))
        let preprocessor = try MediaPipeCropPreprocessor(device: harness.context.device,
            outputWidth: 4, outputHeight: 4, maxFramesInFlight: 1)
        _ = try MPSFrameEncoding.crop(preprocessor: preprocessor,
            texture: texture, textureTransform: matrix_identity_float4x4, centerNormalizedBottomLeft: .init(repeating: 0.5),
            sizeNormalized: .init(repeating: 1), rotationRadians: 0, commandBuffer: commands)
        #expect(firstRoot.status == .notEnqueued)
        _ = try MPSFrameEncoding.crop(preprocessor: preprocessor,
            texture: texture, textureTransform: matrix_identity_float4x4, centerNormalizedBottomLeft: .init(repeating: 0.5),
            sizeNormalized: .init(repeating: 1), rotationRadians: 0, commandBuffer: commands)
        #expect(firstRoot.status == .notEnqueued)
        commands.commit()
        commands.waitUntilCompleted()
        #expect(commands.status == .completed)
    }

    @Test("Frame crops own independent storage beyond the package slot count")
    func independentCrops() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let commands = try #require(harness.renderer.makeCommandBuffer())
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 4, height: 4, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .shaderRead
        let texture = try #require(harness.context.device.makeTexture(descriptor: descriptor))
        let preprocessor = try MediaPipeCropPreprocessor(device: harness.context.device,
            outputWidth: 4, outputHeight: 4, maxFramesInFlight: 1)
        defer {
            if commands.status.rawValue < MTLCommandBufferStatus.committed.rawValue { commands.commit() }
            commands.waitUntilCompleted()
            withExtendedLifetime(preprocessor) {}
        }
        var crops: [MTLBuffer] = []
        for _ in 0..<7 {
            let crop = try MPSFrameEncoding.crop(preprocessor: preprocessor,
                texture: texture, textureTransform: matrix_identity_float4x4,
                centerNormalizedBottomLeft: .init(repeating: 0.5), sizeNormalized: .init(repeating: 1),
                rotationRadians: 0, commandBuffer: commands)
            #expect(crops.allSatisfy { $0 !== crop })
            crops.append(crop)
        }
        #expect((commands as? MPSCommandBuffer)?.rootCommandBuffer.status == .notEnqueued)
        commands.commit()
        commands.waitUntilCompleted()
        #expect(commands.status == .completed)
    }

    @Test("Calibration invocations fit their own anchors without a CPU wait")
    func independentDepthCalibration() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 2, height: 2, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .shaderRead
        let texture = try #require(harness.context.device.makeTexture(descriptor: descriptor))
        let input = FabricImage.unmanaged(texture: texture)
        let values: [Float] = [0.2, 0.2, 0.2, 0.2]
        values.withUnsafeBytes { bytes in
            input.texture.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0,
                withBytes: bytes.baseAddress!, bytesPerRow: 2 * MemoryLayout<Float>.stride)
        }
        let node = DepthCalibrationNode(context: harness.context)
        node.inputRelativeDepth.send(input)
        node.inputImagePoints.send([.zero])
        node.inputKnownDepths.send([2])
        node.inputNear.send(1)
        node.inputFar.send(100)
        let commands = try #require(harness.renderer.makeCommandBuffer())
        let info = harness.makeExecutionContext(time: 0, deltaTime: 0, frameNumber: 0)
        try node.execute(renderer: harness.renderer, executionInfo: info,
            renderPassDescriptor: MTLRenderPassDescriptor(), commandBuffer: commands)
        let first = try #require(node.outputSceneDepth.value)
        node.markClean()
        node.inputKnownDepths.send([4])
        try node.execute(renderer: harness.renderer, executionInfo: info,
            renderPassDescriptor: MTLRenderPassDescriptor(), commandBuffer: commands)
        let second = try #require(node.outputSceneDepth.value)
        #expect(first.texture !== second.texture)
        #expect((commands as? MPSCommandBuffer)?.rootCommandBuffer.status == .notEnqueued)
        // Copy private GPU outputs into CPU-readable buffers before checking their values.
        let firstReadback = try #require(harness.context.device.makeBuffer(length: 256 * 2, options: .storageModeShared))
        let secondReadback = try #require(harness.context.device.makeBuffer(length: 256 * 2, options: .storageModeShared))
        let blit = try #require(commands.makeBlitCommandEncoder())
        for (image, buffer) in [(first, firstReadback), (second, secondReadback)] {
            blit.copy(from: image.texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
                sourceSize: MTLSize(width: 2, height: 2, depth: 1), to: buffer, destinationOffset: 0,
                destinationBytesPerRow: 256, destinationBytesPerImage: 512)
        }
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        #expect(abs(firstReadback.contents().load(as: Float.self) - 98.0 / 198.0) < 0.0001)
        #expect(abs(secondReadback.contents().load(as: Float.self) - 96.0 / 396.0) < 0.0001)
    }

    @Test("Caller-owned depth inference encodes every invocation beyond fixed slot capacity")
    func independentZipDepthInvocations() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let model = try ZipDepthMPSGraph(inputWidth: 32, inputHeight: 32,
                                       commandQueue: harness.context.commandQueue, maxFramesInFlight: 1)
        let values = [Float](repeating: 0.5, count: 32 * 32 * 3)
        let input = try #require(harness.context.device.makeBuffer(bytes: values,
            length: values.count * MemoryLayout<Float>.stride))
        let commands = try #require(harness.renderer.makeCommandBuffer() as? MPSCommandBuffer)
        defer {
            if commands.status.rawValue < MTLCommandBufferStatus.committed.rawValue { commands.commit() }
            commands.waitUntilCompleted()
            withExtendedLifetime(model) {}
        }
        var outputs: [MTLBuffer] = []
        for _ in 0..<5 {
            let output = try #require(harness.context.device.makeBuffer(length: model.outputBufferLength,
                                                                       options: .storageModeShared))
            #expect(try model.encode(inputBuffer: input, outputBuffer: output, commandBuffer: commands))
            outputs.append(output)
        }
        commands.commit()
        commands.waitUntilCompleted()
        #expect(commands.status == .completed)
        for output in outputs {
            #expect(output.contents().load(as: Float.self).isFinite)
        }
    }

    @Test("Same-frame readback includes upstream GPU work and continues downstream encoding")
    func graphOrderedReadback() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let commands = try #require(harness.renderer.makeCommandBuffer())
        let output = try #require(harness.context.device.makeBuffer(length: 4, options: .storageModeShared))
        let upstream = try #require(commands.makeBlitCommandEncoder())
        upstream.fill(buffer: output, range: 0..<4, value: 7)
        upstream.endEncoding()
        let results = GPUResultReadback<UInt8>()
        let value = try results.read(renderer: harness.renderer, commandBuffer: commands,
                                     policy: MPSInferenceTiming.synchronous.executionPolicy, frameNumber: 0) {
            output.contents().load(as: UInt8.self)
        }
        #expect(value == 7)
        let downstream = try #require(commands.makeBlitCommandEncoder())
        downstream.fill(buffer: output, range: 0..<4, value: 11)
        downstream.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        #expect(output.contents().load(as: UInt8.self) == 11)
    }
}

private final class SightCompletionProbe: Node {
    override class var name: String { "Sight Completion Probe" }
    override class var nodeType: Node.NodeType { .Utility }
    override class var nodeExecutionMode: Node.ExecutionMode { .Consumer }
    override class var nodeTimeMode: Node.TimeMode { .None }
    override class var nodeDescription: String { "Tests the plugin completion adapter" }
    override class func registerPorts() -> [(name: String, port: Fabric.Port)] {
        super.registerPorts() + [("output", NodePort<Int>(name: "Result", kind: .Outlet))]
    }
    var output: NodePort<Int> { port(named: "output") }
    var timing = MPSInferenceTiming.asynchronous
    var observed: [Int?] = []
    var requests = 0
    var failDecode = false

    override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo,
                          renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws {
        observed.append(output.value)
        guard executionInfo.timing.frameNumber == 0 else { return }
        let readback = try #require(context.device.makeBuffer(length: 4, options: .storageModeShared))
        let blit = try #require(commandBuffer.makeBlitCommandEncoder())
        blit.fill(buffer: readback, range: 0..<4, value: UInt8(10 + requests))
        blit.endEncoding()
        let output = self.output
        let failDecode = self.failDecode
        try MPSFrameEncoding.complete(renderer: renderer, commandBuffer: commandBuffer,
                                     synchronous: timing == .synchronous) {
            output.send(Int(readback.contents().load(as: UInt8.self)))
            if failDecode { throw GraphExecutionTestFailure("decode failed") }
        }
        requests += 1
    }
}

extension FrameContractReadbackTests {
    @Test("Plugin async delivery restores each nested iteration without synchronous fallback")
    func nestedCompletionDelivery() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let graph = Graph(context: harness.context)
        let outer = IteratorNode(context: harness.context)
        let inner = IteratorNode(context: harness.context)
        let probe = SightCompletionProbe(context: harness.context)
        outer.inputIteratonCount.value = 2
        inner.inputIteratonCount.value = 4
        inner.subGraph.addNode(probe)
        outer.subGraph.addNode(inner)
        graph.addNode(outer)
        let renderer = harness.graphRenderer(for: graph)
        try renderer.startExecution()
        defer { try? renderer.stopExecution() }
        try harness.execute(graph, frameNumber: 0)
        #expect(probe.observed == Array(repeating: nil, count: 8))
        #expect(probe.output.value == nil)
        try harness.execute(graph, frameNumber: 1)
        try harness.execute(graph, frameNumber: 2)
        let delivered = (10..<18).map { Optional($0) }
        #expect(probe.observed == Array(repeating: nil, count: 8) + delivered + delivered)
        #expect(probe.requests == 8)
    }

    @Test("MediaPipe detector retains asynchronous timing inside Iterator")
    func detectorAsyncIterator() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let graph = Graph(context: harness.context)
        let iterator = IteratorNode(context: harness.context)
        iterator.inputIteratonCount.value = 4
        let detector = MediaPipeHandDetectionNode(context: harness.context,
            settings: MPSDetectionSettings(strategy: MediaPipeDetectionMode.multi.rawValue,
                                           model: MPSModelSettings(precision: .highQuality, computeUnits: .gpuAndNeuralEngine, inferenceTiming: .asynchronous)))
        detector.inputImage.send(try harness.makeImage(width: 16, height: 16))
        iterator.subGraph.addNode(detector)
        graph.addNode(iterator)
        let renderer = harness.graphRenderer(for: graph)
        try renderer.startExecution()
        defer { try? renderer.stopExecution() }
        try harness.execute(graph, frameNumber: 0)
        #expect(detector.modelSettings.inferenceTiming == .asynchronous)
        #expect(detector.outputDetectionCount.value == nil)
        try harness.execute(graph, frameNumber: 1)
        #expect(detector.outputDetectionCount.value != nil)
    }

    @Test("An empty pose crop stays asynchronous and emits no skeleton or mask")
    func poseAsyncIterator() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let graph = Graph(context: harness.context)
        let iterator = IteratorNode(context: harness.context)
        iterator.inputIteratonCount.value = 4
        let pose = MediaPipePoseLandmarkNode(context: harness.context,
            settings: MediaPipePoseLandmarkSettings(modelTier: .lite, precision: .highQuality, computeUnits: .gpuAndNeuralEngine, inferenceTiming: .asynchronous))
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 16, height: 16, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .shaderRead
        let emptyImage = FabricImage.unmanaged(texture: try #require(harness.context.device.makeTexture(descriptor: descriptor)))
        let black = [UInt8](repeating: 0, count: 16 * 16 * 4)
        black.withUnsafeBytes { bytes in
            emptyImage.texture.replace(region: MTLRegionMake2D(0, 0, 16, 16), mipmapLevel: 0,
                withBytes: bytes.baseAddress!, bytesPerRow: 16 * 4)
        }
        pose.inputImage.send(emptyImage)
        iterator.subGraph.addNode(pose)
        graph.addNode(iterator)
        let renderer = harness.graphRenderer(for: graph)
        try renderer.startExecution()
        defer { try? renderer.stopExecution() }
        try harness.execute(graph, frameNumber: 0)
        #expect(pose.outputSegmentationMask.value == nil)
        try harness.execute(graph, frameNumber: 1)
        #expect(pose.modelSettings.inferenceTiming == .asynchronous)
        #expect(pose.outputLandmarks.value == nil)
        #expect(pose.outputLandmarksScene.value == nil)
        #expect(pose.outputSegmentationMask.value == nil)
    }

    @Test("Plugin synchronous delivery remains visible in the current execution")
    func synchronousCompletionDelivery() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let graph = Graph(context: harness.context)
        let probe = SightCompletionProbe(context: harness.context)
        probe.timing = .synchronous
        graph.addNode(probe)
        let renderer = harness.graphRenderer(for: graph)
        try renderer.startExecution()
        defer { try? renderer.stopExecution() }
        try harness.execute(graph, frameNumber: 0)
        #expect(probe.output.value == 10)
    }

    @Test("Plugin decode failure rolls back staged sends and reaches the graph owner")
    func failedCompletionDelivery() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let graph = Graph(context: harness.context)
        let probe = SightCompletionProbe(context: harness.context)
        probe.failDecode = true
        graph.addNode(probe)
        let renderer = harness.graphRenderer(for: graph)
        let errors = RecordingErrorDelegate()
        renderer.errorDelegate = errors
        try renderer.startExecution()
        defer { try? renderer.stopExecution() }
        try harness.execute(graph, frameNumber: 0)
        try harness.execute(graph, frameNumber: 1)
        #expect(probe.output.value == nil)
        #expect(errors.reportedErrors.count == 1)
    }
}

extension FrameContractReadbackTests {
    @Test("A failed landmark presence gate clears earlier points and optional geometry")
    func absentLandmarksClearOutputs() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let image = try harness.makeImage(width: 16, height: 16)
        let face = MediaPipeFaceLandmarkNode(context: harness.context,
            settings: MediaPipeFaceLandmarkSettings(enableGeometry: true, enableTransform: true, model: .defaults))
        face.outputLandmarks.send([.zero])
        face.outputLandmarksScene.send([.zero])
        face.outputGeometry?.send(BoxGeometry(context: harness.context, size: 1))
        face.outputTransform?.send(matrix_identity_float4x4)
        face.publishLandmarks(inImage: image, insideIterator: true, enableSmoothing: false)
        #expect(face.outputLandmarks.value == nil)
        #expect(face.outputLandmarksScene.value == nil)
        #expect(face.outputGeometry?.value == nil)
        #expect(face.outputTransform?.value == nil)
        let hand = MediaPipeHandLandmarkNode(context: harness.context)
        hand.outputLandmarks.send([.zero])
        hand.outputLandmarksScene.send([.zero])
        hand.outputThumb.send([.zero])
        hand.outputWrist.send(.zero)
        hand.publishLandmarks(inImage: image, insideIterator: true, enableSmoothing: false)
        #expect(hand.outputLandmarks.value == nil)
        #expect(hand.outputLandmarksScene.value == nil)
        #expect(hand.outputThumb.value == nil)
        #expect(hand.outputWrist.value == nil)
        let pose = MediaPipePoseLandmarkNode(context: harness.context)
        pose.outputLandmarks.send([.zero])
        pose.outputLandmarksScene.send([.zero])
        pose.publishLandmarks(inImage: image, insideIterator: true, enableSmoothing: false, maskImage: nil)
        #expect(pose.outputLandmarks.value == nil)
        #expect(pose.outputLandmarksScene.value == nil)
    }
}

private final class AlternatingDetectionImage: Node {
    override class var name: String { "Alternating Detection Image" }
    override class var nodeType: Node.NodeType { .Utility }
    override class var nodeExecutionMode: Node.ExecutionMode { .Provider }
    override class var nodeTimeMode: Node.TimeMode { .None }
    override class var nodeDescription: String { "Tests missing per-iteration images" }
    override class func registerPorts() -> [(name: String, port: Fabric.Port)] {
        super.registerPorts() + [("image", NodePort<FabricImage>(name: "Image", kind: .Outlet))]
    }
    var image: NodePort<FabricImage> { port(named: "image") }
    var source: FabricImage?
    override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo,
                          renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws {
        image.send(executionInfo.iterationInfo?.currentIteration == 0 ? source : nil, force: true)
    }
}

private final class DetectionCountCollector: Node {
    override class var name: String { "Detection Count Collector" }
    override class var nodeType: Node.NodeType { .Utility }
    override class var nodeExecutionMode: Node.ExecutionMode { .Consumer }
    override class var nodeTimeMode: Node.TimeMode { .None }
    override class var nodeDescription: String { "Observes per-iteration delivery" }
    override class func registerPorts() -> [(name: String, port: Fabric.Port)] {
        super.registerPorts() + [("count", NodePort<Int>(name: "Count", kind: .Inlet))]
    }
    var count: NodePort<Int> { port(named: "count") }
    var observed: [Int?] = []
    override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo,
                          renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws {
        observed.append(count.value)
    }
}

extension FrameContractReadbackTests {
    @Test("An empty iteration cannot cancel another iteration's MediaPipe result")
    func missingImageDoesNotCancelOtherIterations() throws {
        let harness = try #require(GraphExecutionTestHarness())
        let graph = Graph(context: harness.context)
        let iterator = IteratorNode(context: harness.context)
        iterator.inputIteratonCount.value = 2
        let source = AlternatingDetectionImage(context: harness.context)
        source.source = try harness.makeImage(width: 16, height: 16)
        let detector = MediaPipeHandDetectionNode(context: harness.context,
            settings: MPSDetectionSettings(strategy: MediaPipeDetectionMode.multi.rawValue,
                                           model: MPSModelSettings(precision: .highQuality, computeUnits: .gpuAndNeuralEngine, inferenceTiming: .asynchronous)))
        let collector = DetectionCountCollector(context: harness.context)
        for node in [source, detector, collector] as [Node] { iterator.subGraph.addNode(node) }
        #expect(iterator.subGraph.connect(source.image, to: detector.inputImage) != nil)
        #expect(iterator.subGraph.connect(detector.outputDetectionCount, to: collector.count) != nil)
        graph.addNode(iterator)
        let renderer = harness.graphRenderer(for: graph)
        try renderer.startExecution()
        defer { try? renderer.stopExecution() }
        try harness.execute(graph, frameNumber: 0)
        try harness.execute(graph, frameNumber: 1)
        #expect(collector.observed.count == 4)
        #expect(collector.observed[0] == nil)
        #expect(collector.observed[1] == nil)
        #expect(collector.observed[2] != nil)
        #expect(collector.observed[3] == nil)
    }
}

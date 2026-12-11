//
//  MediaPipePoseDetectionNode.swift
//  Fabric
//

import Fabric
import Foundation
import Metal
import MetalPerformanceShaders
import Satin
import simd
import MPSMediaPipe
import SwiftUI

/// Detects a body using MediaPipe's BlazePose detector. Standalone
/// comparison path, mirroring MediaPipeFaceDetectionNode/
/// MediaPipeHandDetectionNode's structure. Outputs a region (matching
/// RegionDetectionNode's own bottom-left-origin simd_float4 convention)
/// plus a separate rotation in radians — MediaPipePoseLandmarkNode
/// consumes both directly. Single model, no variant switch.
///
/// Single/Multi is a Settings choice (see MediaPipeDetectionMode) since it
/// reshapes this node's ports, not a runtime value:
///
/// Single mode tracks exactly one body and exposes the tracking fast path
/// — wire MediaPipe Pose Landmark's outputTrackedRegionOfInterest/
/// outputTrackedRotation back into this node's Tracked Region/Previous
/// Rotation inputs to skip re-running the detector while tracking holds. A
/// nil or unconnected Tracked Region falls through to running the detector
/// every frame. Re-Detect Interval forces a fresh detector run periodically
/// even while a previous region is present. This mirrors mediapipe's own
/// pose_landmark_cpu.pbtxt exactly, which is genuinely single-instance-only
/// (prev_pose_rect_from_landmarks is a singular NormalizedRect there too,
/// with no association/matching calculator at all).
///
/// Multi mode detects up to Max Detections bodies every frame (no tracking
/// fast path — mediapipe itself has no multi-person equivalent to port,
/// unlike hand/face) and exposes plural Regions/Rotations. Wire those into
/// an Iterator (with Iterator Info + an Array Index Value node picking
/// Regions[i]/Rotations[i] per iteration) feeding a single MediaPipe Pose
/// Landmark node inside — not a change to the Landmark node itself.
///
/// Keypoint semantics: 0 mid hip center, 1 size/rotation point (full
/// body), 2 mid shoulder center, 3 size/rotation point (upper body).
public class MediaPipePoseDetectionNode: StrategyNode
{
    override public class var name: String { "MediaPipe Pose Detection" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Detects a body using MediaPipe's BlazePose detector, run via MPSGraph (test/comparison path, separate from RegionDetectionNode/RTMDet). Single/Multi mode (Settings) picks between one tracked body with Tracked Region/Rotation, or up to Max Detections bodies with plural Regions/Rotations." }

    override public class var strategyOptions: [any NodeStrategyOption] { MediaPipeDetectionMode.allCases }

    /// The Single/Multi mode is a Settings choice, not part of the node's name:
    /// the title stays the plain type name (or the user's rename).
    override public func deriveSubtitle() -> String? { nil }

    override public var settingsSize: SettingsViewSize { .Small }

    private static let allDynamicPortNames: Set<String> = [
        "inputPreviousRegionOfInterest", "inputPreviousRotation", "inputRedetectInterval",
        "outputRegionOfInterest", "outputRotation", "outputKeypoints", "outputSubjectID",
        "inputMaxDetections", "outputRegionsOfInterest", "outputRotations", "outputSubjectIDs",
    ]

    private static func dynamicPorts(for mode: MediaPipeDetectionMode) -> [(name: String, port: Fabric.Port)]
    {
        switch mode
        {
        case .single:
            return [
                ("inputPreviousRegionOfInterest", NodePort<simd_float4>(name: "Tracked Region", kind: .Inlet, description: "Optional tracking fast path — wire in MediaPipe Pose Landmark's Tracked Region output. When present (and the redetect interval hasn't elapsed), the detector model is skipped and this region is passed straight through. Leave unconnected for plain per-frame detection.")),
                ("inputPreviousRotation", NodePort<Float>(name: "Tracked Rotation", kind: .Inlet, description: "Paired with Tracked Region — wire in MediaPipe Pose Landmark's Tracked Rotation output.")),
                ("inputRedetectInterval", ParameterPort(parameter: IntParameter("Re-Detect Interval", Self.defaultRedetectInterval, 1, 240, .inputfield, "Forces a fresh detector run at least this often even while a tracked region is present, so a stale or wrong lock can recover — neither this node nor MediaPipe's own graph can otherwise notice tracking has drifted"))),
                ("outputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Outlet, description: "The tracked/detected region, or the full frame (0,0,1,1) if nothing was detected")),
                ("outputRotation", NodePort<Float>(name: "Rotation", kind: .Outlet, description: "Rotation for the tracked/detected region, or 0 if nothing was detected")),
                ("outputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Outlet, description: "Geometrically associated subject identity; not recognition.")),
                ("outputKeypoints", NodePort<ContiguousArray<simd_float2>>(name: "Keypoints", kind: .Outlet, description: "The detection's 4 raw BlazePose keypoints (mid-hip center, full-body size/rotation point, mid-shoulder center, upper-body size/rotation point, in that order), in Fabric's unit coordinate space (-1...1 horizontally, -aspect...aspect vertically) — empty if nothing was detected")),
            ]
        case .multi:
            return [
                ("inputMaxDetections", ParameterPort(parameter: IntParameter("Max Detections", 1, 1, 8, .inputfield, "Maximum number of bodies to detect"))),
                ("outputRegionsOfInterest", NodePort<ContiguousArray<simd_float4>>(name: "Regions", kind: .Outlet, description: "Detected body regions, ordered by associated subject identity, as (x, y, width, height) normalized bottom-left-origin rects")),
                ("outputSubjectIDs", NodePort<ContiguousArray<Int>>(name: "Subject IDs", kind: .Outlet, description: "Subject identities aligned with Regions and Rotations. Missing subjects are omitted; array indices can shift.")),
                ("outputRotations", NodePort<ContiguousArray<Float>>(name: "Rotations", kind: .Outlet, description: "In-plane rotation in radians per region (index-aligned with Regions) — mid-hip-to-body-size-point angle, MediaPipe's own convention (image-raster Y-down, independent of the region's bottom-left-origin coordinate convention)")),
            ]
        }
    }

    private static func portOrder(for mode: MediaPipeDetectionMode) -> [String]
    {
        switch mode
        {
        case .single: return ["inputImage", "inputDetectionConfidence", "inputPreviousRegionOfInterest", "inputPreviousRotation", "inputRedetectInterval", "outputRegionOfInterest", "outputRotation", "outputKeypoints", "outputSubjectID", "outputDetectionCount"]
        case .multi: return ["inputImage", "inputDetectionConfidence", "inputMaxDetections", "outputRegionsOfInterest", "outputRotations", "outputSubjectIDs", "outputDetectionCount"]
        }
    }

    override public class func registerPorts() -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts()

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to detect a body in")),
            ("inputDetectionConfidence", MediaPipeDetectionConfidence.makePort()),
            ("outputDetectionCount", NodePort<Int>(name: "Count", kind: .Outlet, description: "Number of bodies actually detected")),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var inputDetectionConfidence: ParameterPort<Float> { port(named: "inputDetectionConfidence") }
    public var outputDetectionCount: NodePort<Int> { port(named: "outputDetectionCount") }

    public override func rebuildPorts(forStrategy strategy: (any NodeStrategyOption)?)
    {
        cancelPendingCompletions()
        subjectTracker.reset()
        needsInference = true

        super.rebuildPorts(forStrategy: strategy)
        let mode = strategy as? MediaPipeDetectionMode ?? .single
        let wanted = Self.dynamicPorts(for: mode)
        let wantedNames = Set(wanted.map(\.name))

        for name in Self.allDynamicPortNames.subtracting(wantedNames)
        {
            if let p = findPort(named: name) { removePort(p) }
        }
        for (name, p) in wanted where findPort(named: name) == nil
        {
            addDynamicPort(p, name: name)
        }

        let reordered: [Fabric.Port] = Self.portOrder(for: mode).compactMap { findPort(named: $0) }
        if reordered.count == self.ports.count { reorderPorts(reordered) }

        self.framesSinceLastDetect = 0
        self.lastRects = []
    }

    private static let fullFrameRegion = simd_float4(0, 0, 1, 1)

    private static let defaultRedetectInterval = 30

    /// Consecutive frames served from a tracked region without running the
    /// detector. Reset to 0 whenever the detector actually runs, or the
    /// mode changes. Only ever touched from execute()/rebuildPorts on the
    /// graph thread.
    private var framesSinceLastDetect = 0



    private var preprocessor: MediaPipeCropPreprocessor?

    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors (rawBoxes, rawScores) -- .storageModeShared so the completion
    /// handler can read them back without a CPU round-trip through submit().
    private var model: MediaPipeMPSGraph?
    private var preparedExecution: MPSModelExecution?

    /// How the model runs; the mode is the strategy. Changed by apply(_:).
    public private(set) var modelSettings: MPSModelSettings = .defaults
    private let subjectTracker = MediaPipeSubjectTracker(debugLabel: "Pose Detection")
    private typealias DecodedInferenceResult = [MediaPipeSubjectDetection]
    private struct RecordedInferenceResult {
        let value: DecodedInferenceResult
        let presentationSize: simd_float2
    }
    private var lastInferenceSize = simd_float2(repeating: 1)
    private var needsInference = true
    override public var isDirty: Bool {
        get { super.isDirty || needsInference }
        set { } // Node owns its input dirty flag.
    }

    private func applyReadbackResult(_ recorded: RecordedInferenceResult) {
        self.lastInferenceSize = recorded.presentationSize
        let result = recorded.value
        self.lastRects = result
    }

    public required init(context: Context)
    {
        super.init(context: context)
    }

    public init(context: Context, settings: MPSDetectionSettings)
    {
        self.modelSettings = settings.model
        super.init(context: context, initialStrategy: settings.strategy)
    }

    public required init(from decoder: any Decoder) throws
    {
        self.modelSettings = (try? MPSModelSettings(from: decoder)) ?? .defaults
        try super.init(from: decoder)
    }

    override public var settings: (any NodeSettings)? { MPSDetectionSettings(strategy: self.strategyName, model: self.modelSettings) }

    /// A loaded model means execution is enabled: a change of model swaps it
    /// now, and one that fails to load leaves the old model and the settings
    /// as they were. A change of inference timing takes effect on the next
    /// frame.
    override public func apply(_ settings: any NodeSettings)
    {
        guard let settings = settings as? MPSDetectionSettings else { return }
        defer { self.performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        let model = settings.model
        if model != self.modelSettings
        {
            if self.model != nil
            {
                do
                {
                    try self.prepareModel(execution: model.execution)
                }
                catch
                {
                    print("MediaPipePoseDetectionNode: could not apply model settings: \(error)")
                    return
                }
            }
            if model.inferenceTiming != self.modelSettings.inferenceTiming
            {
                self.cancelPendingCompletions()
                self.subjectTracker.reset()
                self.needsInference = true
            }
            self.modelSettings = model
            self.markDirty()
        }
        super.apply(settings)
    }

    override public func settingsView() -> AnyView
    {
        self.performOnMainSync { AnyView(MPSDetectionSettingsView(strategyModel: self.strategySettingsModel, model: self.settingsModel)) }
    }

    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MPSDetectionSettings>?

    private var settingsModel: MPSNodeSettingsModel<MPSDetectionSettings>
    {
        self.performOnMainSync
        {
            if let model = self.settingsModelStorage { return model }
            let model = MPSNodeSettingsModel(node: self, settings: MPSDetectionSettings(strategy: self.strategyName, model: self.modelSettings))
            self.settingsModelStorage = model
            return model
        }
    }

    override public func enableExecution(renderer: GraphRenderer) throws
    {
        try self.prepareModel(execution: self.modelExecution)
        try super.enableExecution(renderer: renderer)
    }

    override public func stopExecution(renderer: GraphRenderer) throws {
        cancelPendingCompletions()
        subjectTracker.reset()
        needsInference = true
        try super.stopExecution(renderer: renderer)
    }

    override public func disableExecution(renderer: GraphRenderer) throws
    {
        self.model = nil
        self.preprocessor = nil
        self.preparedExecution = nil
        try super.disableExecution(renderer: renderer)
    }

    private var modelExecution: MPSModelExecution
    {
        self.modelSettings.execution
    }

    private var lastRectsStorage: [MediaPipeSubjectDetection] = []
    /// Cached only on the graph execution owner; Metal callbacks never mutate it.
    private var lastRects: [MediaPipeSubjectDetection]
    {
        get
        {
            return self.lastRectsStorage
        }
        set
        {
            self.lastRectsStorage = newValue

        }
    }

    public override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo, renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws
    {
        if inputImage.value == nil {
            (findPort(named: "outputSubjectID") as NodePort<Int>?)?.send(nil)
            (findPort(named: "outputSubjectIDs") as NodePort<ContiguousArray<Int>>?)?.send([])
            // A missing image in one iteration must not cancel other iterations' work.
            if executionInfo.iterationInfo == nil {
                cancelPendingCompletions()
                subjectTracker.reset()
            }
            self.outputDetectionCount.send(nil)
            (findPort(named: "outputRegionOfInterest") as NodePort<simd_float4>?)?.send(nil)
            (findPort(named: "outputRotation") as NodePort<Float>?)?.send(nil)
            (findPort(named: "outputKeypoints") as NodePort<ContiguousArray<simd_float2>>?)?.send(nil)
            (findPort(named: "outputRegionsOfInterest") as NodePort<ContiguousArray<simd_float4>>?)?.send(nil)
            (findPort(named: "outputRotations") as NodePort<ContiguousArray<Float>>?)?.send(nil)
            return
        }
        let refreshInference = needsInference || super.isDirty
        needsInference = false

        let mode = self.strategyOption(as: MediaPipeDetectionMode.self) ?? .single

        if (self.inputImage.valueDidChange || refreshInference), let inputImage = self.inputImage.value
        {
            switch mode
            {
            case .single:
                let redetectInterval = max(1, (findPort(named: "inputRedetectInterval") as ParameterPort<Int>?)?.value ?? Self.defaultRedetectInterval)
                let previousRegion: simd_float4? = (findPort(named: "inputPreviousRegionOfInterest") as NodePort<simd_float4>?)?.value

                if let previousRegion, self.framesSinceLastDetect < redetectInterval
                {
                    self.framesSinceLastDetect += 1
                    let previousRotation = (findPort(named: "inputPreviousRotation") as NodePort<Float>?)?.value ?? 0
                    self.lastRects = [MediaPipeSubjectDetection(region: previousRegion, rotation: previousRotation, score: 1.0, keypoints: [])]
                    self.publishDetections(mode: mode, image: inputImage, frameNumber: executionInfo.timing.frameNumber, timestamp: executionInfo.timing.hostMediaTime)
                }
                else
                {
                    self.framesSinceLastDetect = 0
                    try self.detect(image: inputImage, maxDetections: 1, renderer: renderer, commandBuffer: commandBuffer, synchronous: self.modelSettings.inferenceTiming == .synchronous, frameNumber: executionInfo.timing.frameNumber, timestamp: executionInfo.timing.hostMediaTime)
                }

            case .multi:
                let maxDetections = max(1, (findPort(named: "inputMaxDetections") as ParameterPort<Int>?)?.value ?? 1)
                try self.detect(image: inputImage, maxDetections: maxDetections, renderer: renderer, commandBuffer: commandBuffer, synchronous: self.modelSettings.inferenceTiming == .synchronous, frameNumber: executionInfo.timing.frameNumber, timestamp: executionInfo.timing.hostMediaTime)
            }
        }

    }

    private func publishDetections(mode: MediaPipeDetectionMode, image: FabricImage, frameNumber: Int, timestamp: TimeInterval) {
        for index in lastRectsStorage.indices {
            let detection = lastRectsStorage[index]
            lastRectsStorage[index].subjectID = subjectTracker.request(
                region: detection.region, rotation: detection.rotation, imageSize: lastInferenceSize,
                imageIdentity: ObjectIdentifier(image), frame: frameNumber, timestamp: timestamp).id
        }
        if mode == .multi { lastRectsStorage.sort { $0.subjectID < $1.subjectID } }
        let currentRects = self.lastRects
        let regions = ContiguousArray(currentRects.map(\.region))
        let rotations = ContiguousArray(currentRects.map(\.rotation))

        switch mode
        {
        case .single:
            (findPort(named: "outputSubjectID") as NodePort<Int>?)?.send(currentRects.first?.subjectID)
            (findPort(named: "outputRegionOfInterest") as NodePort<simd_float4>?)?.send(regions.first ?? Self.fullFrameRegion)
            (findPort(named: "outputRotation") as NodePort<Float>?)?.send(rotations.first ?? 0)
            (findPort(named: "outputKeypoints") as NodePort<ContiguousArray<simd_float2>>?)?.send(self.unitKeypoints(currentRects.first?.keypoints ?? []))

        case .multi:
            (findPort(named: "outputSubjectIDs") as NodePort<ContiguousArray<Int>>?)?.send(ContiguousArray(currentRects.map(\.subjectID)))
            (findPort(named: "outputRegionsOfInterest") as NodePort<ContiguousArray<simd_float4>>?)?.send(regions)
            (findPort(named: "outputRotations") as NodePort<ContiguousArray<Float>>?)?.send(rotations)
        }

        self.outputDetectionCount.send(regions.count)
    }

    /// Converts keypoints from this node's own bottom-left-origin normalized
    /// [0,1] space into Fabric's unit coordinate space (-1...1 horizontally,
    /// -aspect...aspect vertically). Empty when there's no current image to
    /// derive aspect from.
    private func unitKeypoints(_ keypoints: [simd_float2]) -> ContiguousArray<simd_float2>
    {
        guard keypoints.isEmpty == false else { return [] }
        let aspect = self.lastInferenceSize.y / self.lastInferenceSize.x
        return ContiguousArray(keypoints.map {
            simd_float2(remap($0.x, 0.0, 1.0, -1.0, 1.0), remap($0.y, 0.0, 1.0, -aspect, aspect))
        })
    }

    private func outputBuffers(for model: MediaPipeMPSGraph) throws -> [MTLBuffer]
    {

        let buffers = try model.outputBufferLengths.map { length -> MTLBuffer in
            guard let buffer = self.context.device.makeBuffer(length: length, options: .storageModeShared) else
            {
                throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate MediaPipe pose detection output buffer")
            }
            return buffer
        }
        return buffers
    }

    /// All modes encode onto Fabric's frame buffer in graph order. Per-request output storage
    /// stays immutable; the execution owner consumes results now or in a later frame.
    private func detect(image: FabricImage, maxDetections: Int, renderer: GraphRenderer, commandBuffer: MTLCommandBuffer, synchronous: Bool, frameNumber: Int, timestamp: TimeInterval) throws
    {
        let startTime = Date()
        try self.prepareModel(execution: self.modelExecution)
        guard let preprocessor = self.preprocessor, let model = self.model else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe pose detection model is unavailable")
        }
        let outputBuffers = try self.outputBuffers(for: model)
        // Capture the control with this request. Async decode must not read a later edit.
        let minScore = MediaPipeDetectionConfidence.value(from: inputDetectionConfidence)

        // Letterbox: full image, no rotation, square side = max(iw, ih), centered.
        let presentationSize = image.presentationSize
        let imageWidth = Float(presentationSize.width)
        let imageHeight = Float(presentationSize.height)
        let side = max(imageWidth, imageHeight)

        guard let targetBuffer = commandBuffer as? MPSCommandBuffer else {
            throw GraphReadbackError.requiresRendererCommandBuffer
        }

        let inputBuffer = try MPSFrameEncoding.crop(preprocessor: preprocessor,
            texture: image.texture,
            textureTransform: image.textureTransform,
            centerNormalizedBottomLeft: simd_float2(0.5, 0.5),
            sizeNormalized: simd_float2(side / imageWidth, side / imageHeight),
            rotationRadians: 0,
            commandBuffer: targetBuffer
        )

        func decodedRects(_ outputs: [[Float]]) -> [MediaPipeSubjectDetection]?
        {
            guard outputs.count >= 2 else { return nil }
            return Self.decodeRects(rawBoxes: outputs[0], rawScores: outputs[1], maxDetections: maxDetections, imageWidth: imageWidth, imageHeight: imageHeight, minScore: minScore)
        }

        try MPSFrameEncoding.encode(model: model, inputBuffer: inputBuffer,
                                    outputBuffers: outputBuffers, commandBuffer: targetBuffer)
        self.needsInference = false
        let capturedPresentationSize = simd_float2(Float(image.presentationSize.width), Float(image.presentationSize.height))
        let mode = self.strategyOption(as: MediaPipeDetectionMode.self) ?? .single
        try MPSFrameEncoding.complete(renderer: renderer, commandBuffer: targetBuffer, synchronous: synchronous) {
            // Own every request's buffers and source lease until the result is consumed or cancelled.
            withExtendedLifetime((image, model, preprocessor, inputBuffer)) {}
            let outputs = outputBuffers.map { buffer -> [Float] in
                Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self),
                                          count: buffer.length / MemoryLayout<Float>.stride))
            }
            MediaPipeInferenceTimingLogger.log(nodeName: Self.name, elapsed: Date().timeIntervalSince(startTime))
            let value: DecodedInferenceResult = {
                return decodedRects(outputs) ?? []
            }()
            let recorded = RecordedInferenceResult(value: value, presentationSize: capturedPresentationSize)
            self.applyReadbackResult(recorded)
            self.publishDetections(mode: mode, image: image, frameNumber: frameNumber, timestamp: timestamp)
        }
    }

    private static func decodeRects(rawBoxes: [Float], rawScores: [Float], maxDetections: Int, imageWidth: Float, imageHeight: Float, minScore: Float) -> [MediaPipeSubjectDetection]
    {
        let detections = MediaPipePoseDetector.decodeDetections(rawBoxes: rawBoxes, rawScores: rawScores, maxDetections: maxDetections, imageWidth: imageWidth, imageHeight: imageHeight, minScore: minScore)

        return detections.map { detection in
            // Convert (cx, cy, w, h) top-left-origin normalized -> Fabric's
            // bottom-left-origin (x, y, w, h) rect convention. Rotation is
            // left unflipped.
            let regionBottomLeft = simd_float4(
                detection.region.cx - detection.region.width / 2,
                1 - (detection.region.cy - detection.region.height / 2) - detection.region.height,
                detection.region.width,
                detection.region.height
            )
            // keypoints are top-left-origin normalized full-image -- flip y
            // to match the region's bottom-left-origin convention.
            let keypointsBottomLeft = detection.keypoints.map { simd_float2($0.x, 1 - $0.y) }
            return MediaPipeSubjectDetection(region: regionBottomLeft, rotation: detection.rotation, score: detection.score, keypoints: keypointsBottomLeft)
        }
    }

    private static func mpsGraphModel(execution: MPSModelExecution, commandQueue: MTLCommandQueue) throws -> MediaPipeMPSGraph
    {
        try MediaPipeSharedModels.model(named: MediaPipePoseDetector.resourcePrefix, inputWidth: MediaPipePoseDetector.detectSize, inputHeight: MediaPipePoseDetector.detectSize, execution: execution, commandQueue: commandQueue)
    }

    private func prepareModel(execution: MPSModelExecution) throws
    {
        guard self.model == nil || self.preparedExecution != execution else { return }
        let model = try Self.mpsGraphModel(execution: execution, commandQueue: self.context.commandQueue)
        self.preprocessor = try MediaPipeCropPreprocessor(
            device: self.context.device,
            outputWidth: MediaPipePoseDetector.detectSize,
            outputHeight: MediaPipePoseDetector.detectSize,
            outputPixelRange: MediaPipePoseDetector.detectorPixelRange,
            // MediaPipe PoseDetectorGraph uses BORDER_ZERO for the letterboxed input.
            borderMode: .zero
        )
        self.cancelPendingCompletions()
        subjectTracker.reset()
        self.needsInference = true
        self.model = model
        self.preparedExecution = execution
    }
}

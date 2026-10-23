//
//  MediaPipeFaceDetectionNode.swift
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

public struct MediaPipeFaceDetectionSettings: Codable, Equatable
{
    public enum DetectorVariant: String, Codable, CaseIterable
    {
        case shortRange = "Short Range"
        case fullRange = "Full Range"
    }

    public var detectorVariant: DetectorVariant

    public init(detectorVariant: DetectorVariant = .shortRange)
    {
        self.detectorVariant = detectorVariant
    }
}

/// Detects faces using MediaPipe's BlazeFace detector (Short Range or Full
/// Range, selected in Node Settings because the choice reloads weights).
/// Test/comparison path, separate from RegionDetectionNode/RTMDet. Outputs
/// a region (bottom-left-origin, matching RegionDetectionNode) plus a
/// separate rotation in radians -- wire both into MediaPipe Face Landmark's
/// matching inputs.
///
/// Single/Multi is a Settings choice (see MediaPipeDetectionMode) since it
/// reshapes this node's ports, not a runtime value:
///
/// Single mode tracks exactly one face and exposes the tracking fast path
/// — wire MediaPipe Face Landmark's outputTrackedRegionOfInterest/
/// outputTrackedRotation back into this node's Tracked Region/Previous
/// Rotation inputs to skip re-running the detector while tracking holds. A
/// nil or unconnected Tracked Region falls through to running the detector
/// every frame. Re-Detect Interval forces a fresh detector run periodically
/// even while a previous region is present, since nothing here can otherwise
/// notice a stale-but-still-confident lock.
///
/// Multi mode detects up to Max Detections faces every frame (no tracking
/// fast path — see MediaPipeDetectionMode's own header for why) and
/// exposes plural Regions/Rotations. Wire those into an Iterator (with
/// Iterator Info + an Array Index Value node picking Regions[i]/
/// Rotations[i] per iteration) feeding a single MediaPipe Face Landmark
/// node inside — not a change to the Landmark node itself.
public class MediaPipeFaceDetectionNode: StrategyNode
{
    override public class var name: String { "MediaPipe Face Detection" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Detects faces using MediaPipe's BlazeFace detector (Short Range or Full Range), run via MPSGraph (test/comparison path, separate from RegionDetectionNode/RTMDet — RTMDet has no face-detector checkpoint at all). Single/Multi mode (Settings) picks between one tracked face with Tracked Region/Rotation, or up to Max Detections faces with plural Regions/Rotations." }

    override public class var strategyOptions: [any NodeStrategyOption] { MediaPipeDetectionMode.allCases }

    /// The Single/Multi mode is a Settings choice, not part of the node's name:
    /// the title stays the plain type name (or the user's rename).
    override public func deriveSubtitle() -> String? { nil }

    private typealias DetectorVariant = MediaPipeFaceDetector.Variant

    private static let allDynamicPortNames: Set<String> = [
        "inputPreviousRegionOfInterest", "inputPreviousRotation", "inputRedetectInterval",
        "outputRegionOfInterest", "outputRotation", "outputKeypoints",
        "inputMaxDetections", "outputRegionsOfInterest", "outputRotations",
    ]

    private static func dynamicPorts(for mode: MediaPipeDetectionMode) -> [(name: String, port: Fabric.Port)]
    {
        switch mode
        {
        case .single:
            return [
                ("inputPreviousRegionOfInterest", NodePort<simd_float4>(name: "Tracked Region", kind: .Inlet, description: "Optional tracking fast path — wire in MediaPipe Face Landmark's Tracked Region output. When present (and the redetect interval hasn't elapsed), the detector model is skipped and this region is passed straight through. Leave unconnected for plain per-frame detection.")),
                ("inputPreviousRotation", NodePort<Float>(name: "Tracked Rotation", kind: .Inlet, description: "Paired with Tracked Region — wire in MediaPipe Face Landmark's Tracked Rotation output.")),
                ("inputRedetectInterval", ParameterPort(parameter: IntParameter("Re-Detect Interval", Self.defaultRedetectInterval, 1, 240, .inputfield, "Forces a fresh detector run at least this often even while a tracked region is present, so a stale or wrong lock can recover"))),
                ("outputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Outlet, description: "The tracked/detected region, or the full frame (0,0,1,1) if nothing was detected")),
                ("outputRotation", NodePort<Float>(name: "Rotation", kind: .Outlet, description: "Rotation for the tracked/detected region, or 0 if nothing was detected")),
                ("outputKeypoints", NodePort<ContiguousArray<simd_float2>>(name: "Keypoints", kind: .Outlet, description: "The detection's 6 raw BlazeFace keypoints, in the model's own output order: index 0/1 are the two eyes (used for rotation — MediaPipe's own C++ graph comments and Python solutions wrapper disagree on which is left/right, so treat that labeling as unconfirmed), then nose tip, mouth center, and the two ear tragions (index 4/5, same left/right caveat) — Fabric's unit coordinate space (-1...1 horizontally, -aspect...aspect vertically), empty if nothing was detected")),
            ]
        case .multi:
            return [
                ("inputMaxDetections", ParameterPort(parameter: IntParameter("Max Detections", 2, 1, 16, .inputfield, "Maximum number of faces to detect"))),
                ("outputRegionsOfInterest", NodePort<ContiguousArray<simd_float4>>(name: "Regions", kind: .Outlet, description: "Detected face regions, confidence-sorted descending, as (x, y, width, height) normalized bottom-left-origin rects")),
                ("outputRotations", NodePort<ContiguousArray<Float>>(name: "Rotations", kind: .Outlet, description: "In-plane rotation in radians per region (index-aligned with Regions) — left-eye-to-right-eye angle, MediaPipe's own convention (image-raster Y-down, independent of the region's bottom-left-origin coordinate convention)")),
            ]
        }
    }

    private static func portOrder(for mode: MediaPipeDetectionMode) -> [String]
    {
        switch mode
        {
        case .single: return ["inputImage", "inputPreviousRegionOfInterest", "inputPreviousRotation", "inputRedetectInterval", "outputRegionOfInterest", "outputRotation", "outputKeypoints", "outputDetectionCount"]
        case .multi: return ["inputImage", "inputMaxDetections", "outputRegionsOfInterest", "outputRotations", "outputDetectionCount"]
        }
    }

    override public class func registerPorts(context: Context) -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts(context: context)

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to detect faces in")),
            ("outputDetectionCount", NodePort<Int>(name: "Count", kind: .Outlet, description: "Number of faces actually detected")),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var outputDetectionCount: NodePort<Int> { port(named: "outputDetectionCount") }

    public private(set) var modelSettings: MediaPipeFaceDetectionSettings

    public override func rebuildPorts(forStrategy strategy: String)
    {
        cancelPendingCompletions()
        needsInference = true

        super.rebuildPorts(forStrategy: strategy)
        let mode = MediaPipeDetectionMode(rawValue: strategy) ?? .single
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

    /// Consecutive frames served from a tracked region (Tracked Region inlet)
    /// without running the detector. Reset to 0 whenever the detector
    /// actually runs, or the mode changes. Only ever touched from
    /// execute()/rebuildPorts on the graph thread.
    private var framesSinceLastDetect = 0



    private var preprocessor: MediaPipeCropPreprocessor?

    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors (rawBoxes, rawScores) -- .storageModeShared so the completion
    /// handler can read them back without a CPU round-trip through submit().
    private var model: MediaPipeMPSGraph?
    private var preparedVariant: DetectorVariant?
    private var preparedExecution: MPSModelExecution?
    private var executionEnabled = false

    public private(set) var modelPrecision: MPSModelPrecision
    public private(set) var modelComputeUnits: MPSModelComputeUnits = .gpuAndNeuralEngine
    private typealias DecodedInferenceResult = [(region: simd_float4, rotation: Float, score: Float, keypoints: [simd_float2])]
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

    public private(set) var inferenceTiming: MPSInferenceTiming = .synchronous

    private enum ModelSettingsCodingKeys: String, CodingKey
    {
        case modelSettings
        case modelPrecision
        case modelComputeUnits
        case inferenceTiming
    }

    public required init(context: Context)
    {
        self.modelSettings = .init()
        self.modelPrecision = .highQuality
        super.init(context: context)
    }

    public init(
        context: Context,
        modelSettings: MediaPipeFaceDetectionSettings,
        mode: MediaPipeDetectionMode = .single,
        modelPrecision: MPSModelPrecision = .highQuality, modelComputeUnits: MPSModelComputeUnits = .gpuAndNeuralEngine, inferenceTiming: MPSInferenceTiming = .synchronous
    )
    {
        self.modelSettings = modelSettings
        self.modelPrecision = modelPrecision
        self.modelComputeUnits = modelComputeUnits
        self.inferenceTiming = inferenceTiming
        super.init(context: context, initialStrategy: mode.rawValue)
    }

    public required init(from decoder: any Decoder) throws
    {
        let container = try decoder.container(keyedBy: ModelSettingsCodingKeys.self)
        self.modelSettings = try container.decodeIfPresent(MediaPipeFaceDetectionSettings.self, forKey: .modelSettings)
            ?? MediaPipeFaceDetectionSettings(detectorVariant: .shortRange)
        self.modelPrecision = try container.decodeIfPresent(MPSModelPrecision.self, forKey: .modelPrecision) ?? .highQuality
        self.modelComputeUnits = try container.decodeIfPresent(MPSModelComputeUnits.self, forKey: .modelComputeUnits) ?? .gpuAndNeuralEngine
        self.inferenceTiming = try container.decodeIfPresent(MPSInferenceTiming.self, forKey: .inferenceTiming) ?? .synchronous
        try super.init(from: decoder)
    }

    public override func encode(to encoder: Encoder) throws
    {
        try super.encode(to: encoder)
        var container = encoder.container(keyedBy: ModelSettingsCodingKeys.self)
        try container.encode(self.modelSettings, forKey: .modelSettings)
        try container.encode(self.modelPrecision, forKey: .modelPrecision)
        try container.encode(self.modelComputeUnits, forKey: .modelComputeUnits)
        try container.encode(self.inferenceTiming, forKey: .inferenceTiming)
    }

    override public func providesSettingsView() -> Bool { true }
    override public var settingsSize: SettingsViewSize { .Small }

    override public func settingsView() -> AnyView
    {
        AnyView(MediaPipeFaceDetectionSettingsView(
            strategyModel: self.strategySettingsModel,
            detectorVariant: Binding(
                get: { [weak self] in self?.modelSettings.detectorVariant.rawValue ?? MediaPipeFaceDetectionSettings.DetectorVariant.shortRange.rawValue },
                set: { [weak self] value in
                    guard let self, let variant = MediaPipeFaceDetectionSettings.DetectorVariant(rawValue: value) else { return }
                    self.apply(modelSettings: .init(detectorVariant: variant))
                }
            ),
            precision: Binding(
                get: { [weak self] in (self?.modelPrecision ?? .highQuality).label },
                set: { [weak self] value in
                    guard let self, let precision = MPSModelPrecision(label: value) else { return }
                    self.apply(modelPrecision: precision)
                }
            ),
            computeUnits: Binding(
                get: { [weak self] in (self?.modelComputeUnits ?? .gpuAndNeuralEngine).label },
                set: { [weak self] value in
                    guard let self, let computeUnits = MPSModelComputeUnits(label: value) else { return }
                    self.apply(modelComputeUnits: computeUnits)
                }
            ),
            inferenceTiming: Binding(
                get: { [weak self] in (self?.inferenceTiming ?? .synchronous).label },
                set: { [weak self] value in
                    guard let self, let inferenceTiming = MPSInferenceTiming(label: value) else { return }
                    self.apply(inferenceTiming: inferenceTiming)
                }
            )
        ))
    }

    override public func enableExecution(renderer: GraphRenderer) throws
    {
        try self.prepareModel(for: self.selectedVariant, execution: self.modelExecution)
        self.executionEnabled = true
        try super.enableExecution(renderer: renderer)
    }

    override public func stopExecution(renderer: GraphRenderer) throws {
        cancelPendingCompletions()
        needsInference = true
        try super.stopExecution(renderer: renderer)
    }

    override public func disableExecution(renderer: GraphRenderer) throws
    {
        self.executionEnabled = false
        self.releasePreparedModel()
        try super.disableExecution(renderer: renderer)
    }

    private var lastRectsStorage: [(region: simd_float4, rotation: Float, score: Float, keypoints: [simd_float2])] = []
    /// Cached only on the graph execution owner; Metal callbacks never mutate it.
    private var lastRects: [(region: simd_float4, rotation: Float, score: Float, keypoints: [simd_float2])]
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
            // A missing image in one iteration must not cancel other iterations' work.
            if executionInfo.iterationInfo == nil { cancelPendingCompletions() }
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
        let variant = self.selectedVariant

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
                    self.lastRects = [(region: previousRegion, rotation: previousRotation, score: 1.0, keypoints: [])]
                    self.publishDetections(mode: mode)
                }
                else
                {
                    self.framesSinceLastDetect = 0
                    try self.detect(image: inputImage, variant: variant, maxDetections: 1, renderer: renderer, commandBuffer: commandBuffer, synchronous: self.inferenceTiming == .synchronous)
                }

            case .multi:
                let maxDetections = max(1, (findPort(named: "inputMaxDetections") as ParameterPort<Int>?)?.value ?? 2)
                try self.detect(image: inputImage, variant: variant, maxDetections: maxDetections, renderer: renderer, commandBuffer: commandBuffer, synchronous: self.inferenceTiming == .synchronous)
            }
        }

    }

    private func publishDetections(mode: MediaPipeDetectionMode) {
        let currentRects = self.lastRects
        let regions = ContiguousArray(currentRects.map(\.region))
        let rotations = ContiguousArray(currentRects.map(\.rotation))

        switch mode
        {
        case .single:
            (findPort(named: "outputRegionOfInterest") as NodePort<simd_float4>?)?.send(regions.first ?? Self.fullFrameRegion)
            (findPort(named: "outputRotation") as NodePort<Float>?)?.send(rotations.first ?? 0)
            (findPort(named: "outputKeypoints") as NodePort<ContiguousArray<simd_float2>>?)?.send(self.unitKeypoints(currentRects.first?.keypoints ?? []))

        case .multi:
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

    private func outputBuffers(for variant: DetectorVariant, model: MediaPipeMPSGraph) throws -> [MTLBuffer]
    {

        let buffers = try model.outputBufferLengths.map { length -> MTLBuffer in
            guard let buffer = self.context.device.makeBuffer(length: length, options: .storageModeShared) else
            {
                throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate MediaPipe face detection output buffer")
            }
            return buffer
        }
        return buffers
    }

    /// All modes encode onto Fabric's frame buffer in graph order. Per-request output storage
    /// stays immutable; the execution owner consumes results now or in a later frame.
    private func detect(image: FabricImage, variant: DetectorVariant, maxDetections: Int, renderer: GraphRenderer, commandBuffer: MTLCommandBuffer, synchronous: Bool) throws
    {
        let startTime = Date()
        try self.prepareModel(for: variant, execution: self.modelExecution)
        guard let preprocessor = self.preprocessor, let model = self.model else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe face detection model is unavailable")
        }
        let outputBuffers = try self.outputBuffers(for: variant, model: model)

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

        func decodedRects(_ outputs: [[Float]]) -> [(region: simd_float4, rotation: Float, score: Float, keypoints: [simd_float2])]?
        {
            guard outputs.count >= 2 else { return nil }
            return Self.decodeRects(rawBoxes: outputs[0], rawScores: outputs[1], variant: variant, maxDetections: maxDetections, imageWidth: imageWidth, imageHeight: imageHeight)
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
            self.publishDetections(mode: mode)
        }
    }

    private static func decodeRects(rawBoxes: [Float], rawScores: [Float], variant: DetectorVariant, maxDetections: Int, imageWidth: Float, imageHeight: Float) -> [(region: simd_float4, rotation: Float, score: Float, keypoints: [simd_float2])]
    {
        let detections = MediaPipeFaceDetector.decodeDetections(rawBoxes: rawBoxes, rawScores: rawScores, variant: variant, maxDetections: maxDetections, imageWidth: imageWidth, imageHeight: imageHeight)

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
            return (region: regionBottomLeft, rotation: detection.rotation, score: detection.score, keypoints: keypointsBottomLeft)
        }
    }

    private static func mpsGraphModel(for variant: DetectorVariant, execution: MPSModelExecution, commandQueue: MTLCommandQueue) throws -> MediaPipeMPSGraph
    {
        try MediaPipeSharedModels.model(named: variant.resourcePrefix, inputWidth: variant.detectSize, inputHeight: variant.detectSize, execution: execution, commandQueue: commandQueue)
    }

    private var selectedVariant: DetectorVariant
    {
        DetectorVariant.from(self.modelSettings.detectorVariant.rawValue)
    }

    private func prepareModel(for variant: DetectorVariant, execution: MPSModelExecution) throws
    {
        guard self.model == nil || self.preparedVariant != variant || self.preparedExecution != execution else { return }
        let model = try Self.mpsGraphModel(for: variant, execution: execution, commandQueue: self.context.commandQueue)
        let preprocessor = try MediaPipeCropPreprocessor(
            device: self.context.device,
            outputWidth: variant.detectSize,
            outputHeight: variant.detectSize,
            outputPixelRange: MediaPipeFaceDetector.detectorPixelRange
        )

        self.cancelPendingCompletions()
        self.needsInference = true
        self.model = model
        self.preprocessor = preprocessor
        self.preparedVariant = variant
        self.preparedExecution = execution
    }

    private func releasePreparedModel()
    {
        cancelPendingCompletions()
        needsInference = true

        self.model = nil
        self.preprocessor = nil
        self.preparedVariant = nil
        self.preparedExecution = nil
    }

    private func apply(modelSettings: MediaPipeFaceDetectionSettings)
    {
        guard modelSettings != self.modelSettings else { return }
        if self.executionEnabled
        {
            do
            {
                try self.prepareModel(for: DetectorVariant.from(modelSettings.detectorVariant.rawValue), execution: self.modelExecution)
            }
            catch
            {
                print("MediaPipeFaceDetectionNode: could not apply model settings: \(error)")
                return
            }
        }
        self.modelSettings = modelSettings
        self.markDirty()
    }

    private func apply(modelPrecision: MPSModelPrecision)
    {
        guard modelPrecision != self.modelPrecision else { return }
        if self.executionEnabled
        {
            do
            {
                try self.prepareModel(for: self.selectedVariant, execution: MPSModelExecution(precision: modelPrecision, computeUnits: self.modelComputeUnits))
            }
            catch
            {
                print("MediaPipeFaceDetectionNode: could not apply precision: \(error)")
                return
            }
        }
        self.modelPrecision = modelPrecision
        self.markDirty()
    }

    private func apply(modelComputeUnits: MPSModelComputeUnits)
    {
        guard modelComputeUnits != self.modelComputeUnits else { return }
        if self.executionEnabled
        {
            do
            {
                try self.prepareModel(for: self.selectedVariant, execution: MPSModelExecution(precision: self.modelPrecision, computeUnits: modelComputeUnits))
            }
            catch
            {
                print("MediaPipeFaceDetectionNode: could not apply compute units: \(error)")
                return
            }
        }
        self.modelComputeUnits = modelComputeUnits
        self.markDirty()
    }

    private var modelExecution: MPSModelExecution
    {
        MPSModelExecution(precision: self.modelPrecision, computeUnits: self.modelComputeUnits)
    }

    /// Takes effect on the next frame; the model does not change.
    private func apply(inferenceTiming: MPSInferenceTiming)
    {
        guard inferenceTiming != self.inferenceTiming else { return }
        self.cancelPendingCompletions()
        self.needsInference = true
        self.inferenceTiming = inferenceTiming
        self.markDirty()
    }
}

private struct MediaPipeFaceDetectionSettingsView: View
{
    @Bindable var strategyModel: StrategyNode.SettingsModel
    let detectorVariant: Binding<String>
    let precision: Binding<String>
    let computeUnits: Binding<String>
    let inferenceTiming: Binding<String>

    var body: some View
    {
        Form
        {
            StrategyPickerView(model: strategyModel)
            MPSModelConfigurationPicker(option: MPSModelConfigurationOption(
                label: "Detector Variant",
                choices: MediaPipeFaceDetectionSettings.DetectorVariant.allCases.map(\.rawValue),
                selection: self.detectorVariant
            ))
            MPSModelConfigurationPicker(option: MPSModelConfigurationOption(
                label: "Precision",
                choices: MPSModelPrecision.labels,
                selection: self.precision
            ))
            MPSModelConfigurationPicker(option: MPSModelConfigurationOption(
                label: "Compute",
                choices: MPSModelComputeUnits.labels,
                selection: self.computeUnits
            ))
            MPSModelConfigurationPicker(option: MPSModelConfigurationOption(
                label: "Inference",
                choices: MPSInferenceTiming.labels,
                selection: self.inferenceTiming
            ))
        }
        .padding()
    }
}

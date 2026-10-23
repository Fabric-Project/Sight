//
//  MediaPipePoseLandmarkNode.swift
//  Fabric
//

import Fabric
import Foundation
import Metal
import MetalPerformanceShaders
import Satin
import QuartzCore
import simd
import MPSMediaPipe
import SwiftUI

public struct MediaPipePoseLandmarkSettings: Codable, Equatable
{
    public enum ModelTier: String, Codable, CaseIterable
    {
        case lite = "Lite"
        case full = "Full"
        case heavy = "Heavy"
    }

    public var modelTier: ModelTier

    public init(modelTier: ModelTier = .lite)
    {
        self.modelTier = modelTier
    }
}

/// Runs MediaPipe's BlazePose landmark model (33 points) against a
/// caller-supplied region + rotation. Standalone comparison path,
/// mirroring MediaPipeFaceLandmarkNode/MediaPipeHandLandmarkNode's
/// structure. Wire MediaPipe Pose Detection's Region/Rotation outputs into
/// this node's matching inputs.
///
/// Model tier (Lite/Full/Heavy) is selected in Node Settings because changing
/// it reloads weights. It never changes port shape, only accuracy/latency.
///
/// outputSegmentationMask is computed by the model every frame regardless
/// of whether it's wired up, so exposing it costs no extra inference.
/// outputLandmarksScene is the model's world-landmarks output, aligned to
/// the image (see MediaPipeLandmarkSceneSpace.scenePoints).
///
/// For multiple bodies (MediaPipe Pose Detection's Multi mode), this
/// node's own ports don't change — wire it inside an Iterator fed by
/// Detection's Regions/Rotations (Iterator Info + an Array Index Value
/// node picking Regions[i]/Rotations[i] per iteration; an Array Append/
/// Queue node collects each iteration's Landmarks back into an array).
/// Iterator preserves the selected timing and restores deferred outputs per
/// iteration. Smoothing is bypassed so unrelated subjects do not share a filter.
public class MediaPipePoseLandmarkNode: Node
{
    override public class var name: String { "MediaPipe Pose Landmarks" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Runs MediaPipe's BlazePose landmark model (33 points), via MPSGraph, against a region + rotation from MediaPipe Pose Detection (test/comparison path)." }

    private typealias ModelTier = MediaPipePoseLandmarkProjection.ModelTier

    override public class func registerPorts(context: Context) -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts(context: context)

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to analyze for pose landmarks")),
            ("inputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Inlet, description: "Body region as (x, y, width, height) normalized bottom-left-origin — wire in from MediaPipe Pose Detection's Region output. Defaults to the full frame when unconnected.")),
            ("inputRotation", NodePort<Float>(name: "Rotation", kind: .Inlet, description: "In-plane rotation in radians — wire in from MediaPipe Pose Detection's Rotation output. Defaults to 0 (no rotation) when unconnected.")),
            ("inputEnableSmoothing", ParameterPort(parameter: BoolParameter("Smoothing", true, .toggle, "Temporally smooth landmarks with a One Euro filter. Disable to see the model's raw, unsmoothed output."))),

            ("outputLandmarks", NodePort<ContiguousArray<simd_float2>>(name: "Landmarks", kind: .Outlet, description: "All 33 BlazePose landmarks (see mediapipe's own topology: 0 nose, 1-6 eyes, 7-8 ears, 9-10 mouth, 11-22 shoulders/elbows/wrists/hands, 23-32 hips/knees/ankles/feet), in unit coordinates")),
            ("outputLandmarksScene", NodePort<ContiguousArray<simd_float3>>(name: "3D Landmarks", kind: .Outlet, description: "All 33 BlazePose landmarks (same order as Landmarks) as the model's metric, view-independent world shape, placed in Fabric's scene space so the default perspective camera sees it on top of the image: it keeps its metric size and only its position is fit to the image landmarks (weighted by each landmark's visibility), so a body that appears larger sits nearer the camera (larger z); a body 1 m away sits on the image plane. A true 3D shape, so x/y match Landmarks only approximately. Directly comparable against MediaPipe Face/Hand Landmarks' own 3D Landmarks output, so all three can be composited in one 3D scene — not physically metric, just a consistent shared space. Empty if nothing was detected.")),
            ("outputSegmentationMask", NodePort<FabricImage>(name: "Segmentation Mask", kind: .Outlet, description: "BlazePose's per-pixel person-segmentation confidence (sigmoid-activated), reprojected to full image space. Not temporally smoothed.")),
            ("outputTrackedRegionOfInterest", NodePort<simd_float4>(name: "Tracked Region", kind: .Outlet, description: "This frame's landmarks re-expressed as a region for tracking the same body next frame, matching MediaPipe Pose Detection's Tracked Region inlet. Sent as nil (not a stale rect) whenever this frame's pose presence gate fails.")),
            ("outputTrackedRotation", NodePort<Float>(name: "Tracked Rotation", kind: .Outlet, description: "Paired with Tracked Region — wire into MediaPipe Pose Detection's Tracked Rotation inlet.")),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var inputRegionOfInterest: NodePort<simd_float4> { port(named: "inputRegionOfInterest") }
    public var inputRotation: NodePort<Float> { port(named: "inputRotation") }
    public var inputEnableSmoothing: ParameterPort<Bool> { port(named: "inputEnableSmoothing") }

    public private(set) var modelSettings: MediaPipePoseLandmarkSettings

    public var outputLandmarks: NodePort<ContiguousArray<simd_float2>> { port(named: "outputLandmarks") }
    public var outputLandmarksScene: NodePort<ContiguousArray<simd_float3>> { port(named: "outputLandmarksScene") }
    public var outputSegmentationMask: NodePort<FabricImage> { port(named: "outputSegmentationMask") }
    public var outputTrackedRegionOfInterest: NodePort<simd_float4> { port(named: "outputTrackedRegionOfInterest") }
    public var outputTrackedRotation: NodePort<Float> { port(named: "outputTrackedRotation") }

    private static let fullFrameRegion = simd_float4(0, 0, 1, 1)



    private var preprocessor: MediaPipeCropPreprocessor?
    private var model: MediaPipeMPSGraph?
    private var preparedTier: ModelTier?
    private var preparedExecution: MPSModelExecution?
    private var executionEnabled = false

    public private(set) var modelPrecision: MPSModelPrecision
    public private(set) var modelComputeUnits: MPSModelComputeUnits = .gpuAndNeuralEngine
    private typealias DecodedInferenceResult = (landmarks: [simd_float3], auxiliaryLandmarks: [simd_float3], worldLandmarks: [simd_float3], confidence: [Float], cropSize: simd_float2)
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
        self.lastLandmarks = result.landmarks
        self.lastAuxiliaryLandmarks = result.auxiliaryLandmarks
        self.lastWorldLandmarks = (result.worldLandmarks, result.confidence)
        self.lastCropSize = result.cropSize
    }

    public private(set) var inferenceTiming: MPSInferenceTiming = .synchronous

    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors (landmarks, pose flag, segmentation) -- .storageModeShared so
    /// the completion handler can read them back without a CPU round-trip
    /// through submit(). Recreated when the active tier changes.
    private var segmentationMaskProjector: MediaPipeSegmentationMaskProjector?
    private let landmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(debugLabel: "Pose")
    private let worldLandmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(minCutoff: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingMinCutoff, beta: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingBeta)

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

    public init(context: Context, modelSettings: MediaPipePoseLandmarkSettings, modelPrecision: MPSModelPrecision = .highQuality, modelComputeUnits: MPSModelComputeUnits = .gpuAndNeuralEngine, inferenceTiming: MPSInferenceTiming = .synchronous)
    {
        self.modelSettings = modelSettings
        self.modelPrecision = modelPrecision
        self.modelComputeUnits = modelComputeUnits
        self.inferenceTiming = inferenceTiming
        super.init(context: context)
    }

    public required init(from decoder: any Decoder) throws
    {
        let container = try decoder.container(keyedBy: ModelSettingsCodingKeys.self)
        self.modelSettings = try container.decodeIfPresent(MediaPipePoseLandmarkSettings.self, forKey: .modelSettings)
            ?? MediaPipePoseLandmarkSettings(modelTier: .lite)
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
        AnyView(MPSModelConfigurationSettingsView(options: [
            MPSModelConfigurationOption(
                label: "Model Tier",
                choices: MediaPipePoseLandmarkSettings.ModelTier.allCases.map(\.rawValue),
                selection: Binding(
                    get: { [weak self] in self?.modelSettings.modelTier.rawValue ?? MediaPipePoseLandmarkSettings.ModelTier.lite.rawValue },
                    set: { [weak self] value in
                        guard let self, let tier = MediaPipePoseLandmarkSettings.ModelTier(rawValue: value) else { return }
                        self.apply(modelSettings: .init(modelTier: tier))
                    }
                )
            ),
            MPSModelConfigurationOption(
                label: "Precision",
                choices: MPSModelPrecision.labels,
                selection: Binding(
                    get: { [weak self] in (self?.modelPrecision ?? .highQuality).label },
                    set: { [weak self] value in
                        guard let self, let precision = MPSModelPrecision(label: value) else { return }
                        self.apply(modelPrecision: precision)
                    }
                )
            ),
            MPSModelConfigurationOption(
                label: "Compute",
                choices: MPSModelComputeUnits.labels,
                selection: Binding(
                    get: { [weak self] in (self?.modelComputeUnits ?? .gpuAndNeuralEngine).label },
                    set: { [weak self] value in
                        guard let self, let computeUnits = MPSModelComputeUnits(label: value) else { return }
                        self.apply(modelComputeUnits: computeUnits)
                    }
                )
            ),
            MPSModelConfigurationOption(
                label: "Inference",
                choices: MPSInferenceTiming.labels,
                selection: Binding(
                    get: { [weak self] in (self?.inferenceTiming ?? .synchronous).label },
                    set: { [weak self] value in
                        guard let self, let inferenceTiming = MPSInferenceTiming(label: value) else { return }
                        self.apply(inferenceTiming: inferenceTiming)
                    }
                )
            ),
        ]))
    }

    override public func enableExecution(renderer: GraphRenderer) throws
    {
        try self.prepareModel(for: self.selectedTier, execution: self.modelExecution)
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

    private var lastLandmarksStorage: [simd_float3] = []
    private var lastLandmarksTimestampStorage: CFTimeInterval = 0
    /// Cached only on the graph execution owner; Metal callbacks never mutate it.
    private var lastLandmarks: [simd_float3]
    {
        get
        {
            return self.lastLandmarksStorage
        }
        set
        {
            self.lastLandmarksStorage = newValue
            self.lastLandmarksTimestampStorage = CACurrentMediaTime()

        }
    }
    /// Real wall-clock time lastLandmarks was last actually set (stamped in
    /// its setter above) -- NOT executionInfo.timing.time, which is the
    /// render loop's own per-frame cadence and can run at a different rate
    /// than genuinely new landmarks arrive under the async path. Feeding
    /// the smoothing filter the render tick's own clock would make its
    /// adaptive cutoff see a spurious near-zero-delta sample on every tick
    /// where lastLandmarks is stale, then overestimate velocity on the
    /// tick a real update lands (its dt would only span one tick instead
    /// of the true time since the last genuine change).
    private var lastLandmarksTimestamp: CFTimeInterval
    {

        return self.lastLandmarksTimestampStorage
    }

    /// The 2 dedicated region-derivation points, written alongside
    /// lastLandmarks (same execution owner). Next frame's tracking region
    /// must be derived from these, not from lastLandmarks[0]/[1].
    private var lastAuxiliaryLandmarksStorage: [simd_float3] = []
    private var lastAuxiliaryLandmarks: [simd_float3]
    {
        get
        {
            return self.lastAuxiliaryLandmarksStorage
        }
        set
        {
            self.lastAuxiliaryLandmarksStorage = newValue

        }
    }

    /// The model's metric world landmarks for the same frame as
    /// lastLandmarks (same execution owner), in MediaPipe's own axes,
    /// with each landmark's in-frame-and-visible confidence.
    private var lastWorldLandmarksStorage: (landmarks: [simd_float3], confidence: [Float]) = ([], [])
    private var lastWorldLandmarks: (landmarks: [simd_float3], confidence: [Float])
    {
        get
        {
            return self.lastWorldLandmarksStorage
        }
        set
        {
            self.lastWorldLandmarksStorage = newValue

        }
    }

    /// Request-owned crop size used only to normalize the temporal filter.
    private var lastCropSize = simd_float2.zero

    public override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo, renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws
    {
        if inputImage.value == nil {
            // A missing image in one iteration must not cancel other iterations' work.
            if executionInfo.iterationInfo == nil { cancelPendingCompletions() }
            clearLandmarkOutputs()
            return
        }
        let refreshInference = needsInference || super.isDirty
        needsInference = false

        // One filter cannot smooth unrelated subjects; Iterator delivery remains asynchronous.
        let insideIterator = executionInfo.iterationInfo != nil

        if (self.inputImage.valueDidChange || refreshInference), let inputImage = self.inputImage.value
        {
            let region = self.inputRegionOfInterest.value ?? Self.fullFrameRegion
            let rotation = self.inputRotation.value ?? 0
            let tier = self.selectedTier
            let synchronous = self.inferenceTiming == .synchronous

            try self.detectLandmarks(image: inputImage, region: region, rotation: rotation, tier: tier, renderer: renderer, commandBuffer: commandBuffer, synchronous: synchronous, insideIterator: insideIterator, enableSmoothing: self.inputEnableSmoothing.value ?? true)
        }


        // Deferred outputs are restored by Fabric at this execution's entry.
        // Never overwrite them from another iteration's node-wide cached result.
    }

    private func clearLandmarkOutputs() {
        self.outputLandmarks.send(nil)
        self.outputLandmarksScene.send(nil)
        self.outputSegmentationMask.send(nil)
        self.outputTrackedRegionOfInterest.send(nil)
        self.outputTrackedRotation.send(nil)
    }

    func publishLandmarks(inImage: FabricImage, insideIterator: Bool, enableSmoothing: Bool, maskImage: FabricImage?) {

        guard !self.lastLandmarks.isEmpty else {
            landmarksSmoothingFilter.reset()
            worldLandmarksSmoothingFilter.reset()
            clearLandmarkOutputs()
            outputSegmentationMask.send(maskImage)
            return
        }

        // Smooth in the raw [0,1] bottom-left + z space lastLandmarks is
        // already in, then derive both outputs from the smoothed result
        // -- not smoothing post-unitPoint(), which would put x/y in
        // different, aspect-dependent ranges.
        let world = self.lastWorldLandmarks
        let smoothedLandmarks: [simd_float3]
        let smoothedWorldLandmarks: [simd_float3]
        if enableSmoothing && !insideIterator
        {
            let imageWidthPixels = self.lastInferenceSize.x
            let imageHeightPixels = self.lastInferenceSize.y
            let cropRectSize = self.lastCropSize
            let objectScalePixels = (cropRectSize.x * imageWidthPixels + cropRectSize.y * imageHeightPixels) / 2
            let timestampNanoseconds = Int64((self.lastLandmarksTimestamp * 1e9).rounded())
            smoothedLandmarks = self.landmarksSmoothingFilter.smooth(points: self.lastLandmarks, timestampNanoseconds: timestampNanoseconds, objectScalePixels: objectScalePixels, imageWidthPixels: imageWidthPixels, imageHeightPixels: imageHeightPixels)
            smoothedWorldLandmarks = MediaPipeLandmarkSceneSpace.smoothedWorldLandmarks(world.landmarks, filter: self.worldLandmarksSmoothingFilter, timestampNanoseconds: timestampNanoseconds)
        }
        else
        {
            self.landmarksSmoothingFilter.reset()
            self.worldLandmarksSmoothingFilter.reset()
            smoothedLandmarks = self.lastLandmarks
            smoothedWorldLandmarks = world.landmarks
        }

        let aspect = self.lastInferenceSize.y / self.lastInferenceSize.x
        var points = ContiguousArray<simd_float2>()
        points.reserveCapacity(smoothedLandmarks.count)
        for landmark in smoothedLandmarks
        {
            points.append(self.unitPoint(from: landmark, aspect: aspect))
        }
        self.outputLandmarks.send(points)
        self.outputLandmarksScene.send(MediaPipeLandmarkSceneSpace.scenePoints(
            imageLandmarks: smoothedLandmarks,
            worldLandmarks: smoothedWorldLandmarks,
            weights: world.confidence,
            aspect: aspect
        ))

        if let tracked = MediaPipePoseLandmarkProjection.trackedRegion(from: self.lastAuxiliaryLandmarks, presentationSize: inImage.presentationSize)
        {
            self.outputTrackedRegionOfInterest.send(tracked.region)
            self.outputTrackedRotation.send(tracked.rotation)
        }
        else
        {
            // Presence gate failed (or too few landmarks) -- nil, not a
            // stale rect, so Detection's tracking bypass doesn't latch onto
            // an old lock once the subject is actually gone.
            self.outputTrackedRegionOfInterest.send(nil)
            self.outputTrackedRotation.send(nil)
        }

        self.outputSegmentationMask.send(maskImage)
    }


    private func outputBuffers(for tier: ModelTier, model: MediaPipeMPSGraph) throws -> [MTLBuffer]
    {

        let buffers = try model.outputBufferLengths.enumerated().map { index, length -> MTLBuffer in
            guard let buffer = self.context.device.makeBuffer(length: length, options: index == 2 ? .storageModePrivate : .storageModeShared) else
            {
                throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate MediaPipe pose landmark output buffer")
            }
            return buffer
        }
        return buffers
    }

    /// All modes encode onto Fabric's frame buffer in graph order. Per-request output storage
    /// stays immutable; the execution owner consumes results now or in a later frame.
    private func detectLandmarks(image: FabricImage, region: simd_float4, rotation: Float, tier: ModelTier, renderer: GraphRenderer, commandBuffer: MTLCommandBuffer, synchronous: Bool, insideIterator: Bool, enableSmoothing: Bool) throws
    {
        let startTime = Date()
        try self.prepareModel(for: tier, execution: self.modelExecution)
        guard let preprocessor = self.preprocessor, let model = self.model else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe pose landmark model is unavailable")
        }
        let outputBuffers = try self.outputBuffers(for: tier, model: model)

        let center = simd_float2(region.x + region.z / 2, region.y + region.w / 2)
        let size = simd_float2(region.z, region.w)

        guard let targetBuffer = commandBuffer as? MPSCommandBuffer else {
            throw GraphReadbackError.requiresRendererCommandBuffer
        }

        let inputBuffer = try MPSFrameEncoding.crop(preprocessor: preprocessor,
            texture: image.texture,
            textureTransform: image.textureTransform,
            centerNormalizedBottomLeft: center,
            sizeNormalized: size,
            rotationRadians: rotation,
            commandBuffer: targetBuffer
        )

        // Captures no `self` -- safe to call from inside a [weak self]
        // completion handler without accidentally keeping this node alive
        // via the closure. Returns values rather than assigning lastX
        // properties directly, so each call site assigns using its own
        // correctly-scoped `self` (the weakly-captured one in the async
        // branch) instead of this function silently capturing a strong
        // `self` from detectLandmarks()'s own invocation.
        try MPSFrameEncoding.encode(model: model, inputBuffer: inputBuffer,
                                    outputBuffers: outputBuffers, commandBuffer: targetBuffer)
        self.needsInference = false
        let capturedPresentationSize = simd_float2(Float(image.presentationSize.width), Float(image.presentationSize.height))
        let projector = try self.segmentationMaskProjector ?? MediaPipeSegmentationMaskProjector(device: self.context.device,
            maskWidth: MediaPipePoseLandmarkProjection.maskSize, maskHeight: MediaPipePoseLandmarkProjection.maskSize)
        self.segmentationMaskProjector = projector
        let maskImage = try renderer.newImage(withWidth: Int(image.presentationSize.width), height: Int(image.presentationSize.height))
        try projector.encode(maskBuffer: outputBuffers[2], centerNormalizedBottomLeft: center,
            sizeNormalized: size, rotationRadians: rotation, destinationTexture: maskImage.texture,
            commandBuffer: targetBuffer)
        try MPSFrameEncoding.complete(renderer: renderer, commandBuffer: targetBuffer, synchronous: synchronous) {
            // Own every request's buffers and source lease until the result is consumed or cancelled.
            withExtendedLifetime((image, model, preprocessor, inputBuffer)) {}
            let outputs = outputBuffers.enumerated().map { index, buffer -> [Float] in
                // Segmentation stays on the GPU; do not read/copy its 256×256 tensor.
                guard index != 2 else { return [] }
                return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self),
                                          count: buffer.length / MemoryLayout<Float>.stride))
            }
            MediaPipeInferenceTimingLogger.log(nodeName: Self.name, elapsed: Date().timeIntervalSince(startTime))
            let value: DecodedInferenceResult = {
                let decoded = Self.projectLandmarks(outputs: outputs, center: center, size: size, rotation: rotation)
                return (decoded.landmarks, decoded.auxiliaryLandmarks, decoded.worldLandmarks, decoded.landmarkConfidence, size)
            }()
            let recorded = RecordedInferenceResult(value: value, presentationSize: capturedPresentationSize)
            self.applyReadbackResult(recorded)
            self.publishLandmarks(inImage: image, insideIterator: insideIterator, enableSmoothing: enableSmoothing, maskImage: maskImage)
        }
    }

    /// outputs = [landmarks(195), pose flag(1), segmentation(256x256),
    /// heatmap(64x64x39), world landmarks(117)]. Segmentation remains in its GPU buffer and is not decoded here.
    private static func projectLandmarks(outputs: [[Float]], center: simd_float2, size: simd_float2, rotation: Float) -> (landmarks: [simd_float3], auxiliaryLandmarks: [simd_float3], worldLandmarks: [simd_float3], landmarkConfidence: [Float])
    {
        guard outputs.count >= 4 else { return ([], [], [], []) }
        let (landmarksRaw, presenceRaw, heatmapRaw) = (outputs[0], outputs[1], outputs[3])
        let worldLandmarksRaw = outputs.count >= 5 ? outputs[4] : []
        guard landmarksRaw.count == MediaPipePoseLandmarkProjection.decodedLandmarkCount * 5 else { return ([], [], [], []) }

        // Refine x,y for all 39 decoded points from the heatmap before
        // rotation/rect projection. z, visibility, presence pass through
        // untouched.
        var rawXY: [simd_float2] = []
        rawXY.reserveCapacity(MediaPipePoseLandmarkProjection.decodedLandmarkCount)
        for index in 0..<MediaPipePoseLandmarkProjection.decodedLandmarkCount
        {
            let base = index * 5
            rawXY.append(simd_float2(landmarksRaw[base] / MediaPipePoseLandmarkProjection.landmarkSize, landmarksRaw[base + 1] / MediaPipePoseLandmarkProjection.landmarkSize))
        }
        let refinedXY = MediaPipePoseHeatmapRefinement.refine(
            landmarks: rawXY, heatmap: heatmapRaw,
            heatmapWidth: MediaPipePoseLandmarkProjection.heatmapSize, heatmapHeight: MediaPipePoseLandmarkProjection.heatmapSize, channelCount: MediaPipePoseLandmarkProjection.decodedLandmarkCount
        )

        var refinedLandmarksRaw = landmarksRaw
        for index in 0..<MediaPipePoseLandmarkProjection.decodedLandmarkCount
        {
            let base = index * 5
            refinedLandmarksRaw[base] = refinedXY[index].x * MediaPipePoseLandmarkProjection.landmarkSize
            refinedLandmarksRaw[base + 1] = refinedXY[index].y * MediaPipePoseLandmarkProjection.landmarkSize
        }

        // `center` is bottom-left-origin; flip to top-left for the
        // projection math, then flip the result back below.
        guard let pose = MediaPipePoseLandmarkProjection.project(
            landmarksRaw: refinedLandmarksRaw,
            worldLandmarksRaw: worldLandmarksRaw,
            presenceRaw: presenceRaw.first ?? -Float.greatestFiniteMagnitude,
            rect: (cx: center.x, cy: 1 - center.y, width: size.x, height: size.y, rotation: rotation)
        ) else
        {
            return ([], [], [], [])
        }

        let flip = { (point: simd_float3) in simd_float3(point.x, 1 - point.y, point.z) }
        return (pose.landmarks.map(flip), pose.auxiliaryLandmarks.map(flip), pose.worldLandmarks, pose.landmarkConfidence)
    }

    private static func mpsGraphModel(for tier: ModelTier, execution: MPSModelExecution, commandQueue: MTLCommandQueue) throws -> MediaPipeMPSGraph
    {
        try MediaPipeSharedModels.model(named: tier.resourcePrefix, inputWidth: Int(MediaPipePoseLandmarkProjection.landmarkSize), inputHeight: Int(MediaPipePoseLandmarkProjection.landmarkSize), execution: execution, commandQueue: commandQueue)
    }

    private var selectedTier: ModelTier
    {
        ModelTier.from(self.modelSettings.modelTier.rawValue)
    }

    private func prepareModel(for tier: ModelTier, execution: MPSModelExecution) throws
    {
        guard self.model == nil || self.preparedTier != tier || self.preparedExecution != execution else { return }
        let model = try Self.mpsGraphModel(for: tier, execution: execution, commandQueue: self.context.commandQueue)
        let preprocessor = try MediaPipeCropPreprocessor(
            device: self.context.device,
            outputWidth: Int(MediaPipePoseLandmarkProjection.landmarkSize),
            outputHeight: Int(MediaPipePoseLandmarkProjection.landmarkSize)
        )
        let segmentationMaskProjector = try MediaPipeSegmentationMaskProjector(
            device: self.context.device,
            maskWidth: MediaPipePoseLandmarkProjection.maskSize,
            maskHeight: MediaPipePoseLandmarkProjection.maskSize
        )

        self.cancelPendingCompletions()
        self.needsInference = true
        self.model = model
        self.preprocessor = preprocessor
        self.segmentationMaskProjector = segmentationMaskProjector
        self.preparedTier = tier
        self.preparedExecution = execution
    }

    private func releasePreparedModel()
    {
        cancelPendingCompletions()
        needsInference = true

        self.model = nil
        self.preprocessor = nil
        self.segmentationMaskProjector = nil
        self.preparedTier = nil
        self.preparedExecution = nil
    }

    private func apply(modelSettings: MediaPipePoseLandmarkSettings)
    {
        guard modelSettings != self.modelSettings else { return }
        if self.executionEnabled
        {
            do
            {
                try self.prepareModel(for: ModelTier.from(modelSettings.modelTier.rawValue), execution: self.modelExecution)
            }
            catch
            {
                print("MediaPipePoseLandmarkNode: could not apply model settings: \(error)")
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
                try self.prepareModel(for: self.selectedTier, execution: MPSModelExecution(precision: modelPrecision, computeUnits: self.modelComputeUnits))
            }
            catch
            {
                print("MediaPipePoseLandmarkNode: could not apply precision: \(error)")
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
                try self.prepareModel(for: self.selectedTier, execution: MPSModelExecution(precision: self.modelPrecision, computeUnits: modelComputeUnits))
            }
            catch
            {
                print("MediaPipePoseLandmarkNode: could not apply compute units: \(error)")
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

    /// `landmark` is normalized full-image, bottom-left origin.
    private func unitPoint(from landmark: simd_float3, aspect: Float) -> simd_float2
    {
        simd_float2(remap(landmark.x, 0.0, 1.0, -1.0, 1.0),
                    remap(landmark.y, 0.0, 1.0, -aspect, aspect))
    }
}

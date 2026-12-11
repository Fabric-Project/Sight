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

/// The settings of a MediaPipe Pose Landmark node: the model tier, and how
/// the model runs.
public struct MediaPipePoseLandmarkSettings: NodeSettings
{
    public enum ModelTier: String, Codable, CaseIterable, Sendable
    {
        case lite = "Lite"
        case full = "Full"
        case heavy = "Heavy"
    }

    public var modelTier: ModelTier
    public var precision: MPSModelPrecision
    public var computeUnits: MPSModelComputeUnits
    public var inferenceTiming: MPSInferenceTiming

    public static let defaults = MediaPipePoseLandmarkSettings(modelTier: .lite, precision: .highQuality, computeUnits: .gpuAndNeuralEngine, inferenceTiming: .synchronous)

    public init(modelTier: ModelTier, precision: MPSModelPrecision, computeUnits: MPSModelComputeUnits, inferenceTiming: MPSInferenceTiming)
    {
        self.modelTier = modelTier
        self.precision = precision
        self.computeUnits = computeUnits
        self.inferenceTiming = inferenceTiming
    }

    var execution: MPSModelExecution
    {
        MPSModelExecution(precision: self.precision, computeUnits: self.computeUnits)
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
/// iteration. Each associated subject owns its smoothing filters; supplied crops remain authoritative.
public class MediaPipePoseLandmarkNode: Node
{
    override public class var name: String { "MediaPipe Pose Landmarks" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Runs MediaPipe's BlazePose landmark model (33 points), via MPSGraph, against a region + rotation from MediaPipe Pose Detection (test/comparison path)." }

    private typealias ModelTier = MediaPipePoseLandmarkProjection.ModelTier

    override public class func registerPorts() -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts()

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to analyze for pose landmarks")),
            ("inputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Inlet, description: "Body region as (x, y, width, height) normalized bottom-left-origin — wire in from MediaPipe Pose Detection's Region output. Defaults to the full frame when unconnected.")),
            ("inputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Inlet, description: "Optional detector subject identity. Unconnected regions are associated geometrically.")),
            ("inputRotation", NodePort<Float>(name: "Rotation", kind: .Inlet, description: "In-plane rotation in radians — wire in from MediaPipe Pose Detection's Rotation output. Defaults to 0 (no rotation) when unconnected.")),
            ("inputEnableSmoothing", ParameterPort(parameter: BoolParameter("Smoothing", true, .toggle, "Temporally smooth landmarks with a One Euro filter. Disable to see the model's raw, unsmoothed output."))),

            ("outputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Outlet, description: "Identity associated with these landmarks; not a recognition identifier.")),
            ("outputLandmarks", NodePort<ContiguousArray<simd_float2>>(name: "Landmarks", kind: .Outlet, description: "All 33 BlazePose landmarks (see mediapipe's own topology: 0 nose, 1-6 eyes, 7-8 ears, 9-10 mouth, 11-22 shoulders/elbows/wrists/hands, 23-32 hips/knees/ankles/feet), in unit coordinates")),
            ("outputLandmarksScene", NodePort<ContiguousArray<simd_float3>>(name: "3D Landmarks", kind: .Outlet, description: "All 33 BlazePose landmarks (same order as Landmarks) as the model's metric, view-independent world shape, placed in Fabric's scene space so the default perspective camera sees it on top of the image: it keeps its metric size and only its position is fit to the image landmarks (weighted by each landmark's visibility), so a body that appears larger sits nearer the camera (larger z); a body 1 m away sits on the image plane. A true 3D shape, so x/y match Landmarks only approximately. Directly comparable against MediaPipe Face/Hand Landmarks' own 3D Landmarks output, so all three can be composited in one 3D scene — not physically metric, just a consistent shared space. Empty if nothing was detected.")),
            ("outputSegmentationMask", NodePort<FabricImage>(name: "Segmentation Mask", kind: .Outlet, description: "BlazePose's per-pixel person-segmentation confidence (sigmoid-activated), reprojected to full image space. Not temporally smoothed.")),
            ("outputTrackedRegionOfInterest", NodePort<simd_float4>(name: "Tracked Region", kind: .Outlet, description: "This frame's landmarks re-expressed as a region for tracking the same body next frame, matching MediaPipe Pose Detection's Tracked Region inlet. Sent as nil (not a stale rect) whenever this frame's pose presence gate fails.")),
            ("outputTrackedRotation", NodePort<Float>(name: "Tracked Rotation", kind: .Outlet, description: "Paired with Tracked Region — wire into MediaPipe Pose Detection's Tracked Rotation inlet.")),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var inputRegionOfInterest: NodePort<simd_float4> { port(named: "inputRegionOfInterest") }
    public var inputSubjectID: NodePort<Int> { port(named: "inputSubjectID") }
    public var outputSubjectID: NodePort<Int> { port(named: "outputSubjectID") }
    public var inputRotation: NodePort<Float> { port(named: "inputRotation") }
    public var inputEnableSmoothing: ParameterPort<Bool> { port(named: "inputEnableSmoothing") }

    /// The model's shape and how it runs. Changed by apply(_:).
    public private(set) var modelSettings: MediaPipePoseLandmarkSettings = .defaults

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


    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors (landmarks, pose flag, segmentation) -- .storageModeShared so
    /// the completion handler can read them back without a CPU round-trip
    /// through submit(). Recreated when the active tier changes.
    private var segmentationMaskProjector: MediaPipeSegmentationMaskProjector?
    private let subjectTracker = MediaPipeSubjectTracker(debugLabel: "Pose")
    // Sample every subject in one frame per second, for the entire diagnostic run.
    private let poseDiagnosticsEnabled = ProcessInfo.processInfo.environment["SIGHT_POSE_DIAGNOSTICS"] == "1"
    private var nextDiagnosticTimestamp: TimeInterval = 0
    private var diagnosticFrame: Int?
    private var publishingDiagnosticRequest: MediaPipeSubjectTracker.Request?

    private var publishingSubject: MediaPipeSubjectTracker.Subject?
    private var landmarksSmoothingFilter: MediaPipeLandmarksSmoothingFilter {
        publishingSubject?.imageFilter ?? defaultLandmarksSmoothingFilter
    }
    private var worldLandmarksSmoothingFilter: MediaPipeLandmarksSmoothingFilter {
        publishingSubject?.worldFilter ?? defaultWorldLandmarksSmoothingFilter
    }
    private let defaultLandmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(debugLabel: "Pose")
    private let defaultWorldLandmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(minCutoff: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingMinCutoff, beta: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingBeta)

    public required init(context: Context)
    {
        super.init(context: context)
    }

    public init(context: Context, settings: MediaPipePoseLandmarkSettings)
    {
        self.modelSettings = settings
        super.init(context: context)
    }

    public required init(from decoder: any Decoder) throws
    {
        self.modelSettings = (try? MediaPipePoseLandmarkSettings(from: decoder)) ?? .defaults
        try super.init(from: decoder)
    }

    override public var settings: (any NodeSettings)? { self.modelSettings }

    /// While execution is enabled a change of model swaps it now, and one that
    /// fails to load leaves the old model and the settings as they were. A
    /// change of inference timing takes effect on the next frame.
    override public func apply(_ settings: any NodeSettings)
    {
        guard let settings = settings as? MediaPipePoseLandmarkSettings else { return }
        defer { self.performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        if settings != self.modelSettings
        {
            if self.executionEnabled
            {
                do
                {
                    try self.prepareModel(for: ModelTier.from(settings.modelTier.rawValue), execution: settings.execution)
                }
                catch
                {
                    print("MediaPipePoseLandmarkNode: could not apply model settings: \(error)")
                    return
                }
            }
            if settings.inferenceTiming != self.modelSettings.inferenceTiming
            {
                self.cancelPendingCompletions()
                self.subjectTracker.reset()
                self.needsInference = true
            }
            self.modelSettings = settings
            self.markDirty()
        }
        super.apply(settings)
    }

    override public func providesSettingsView() -> Bool { true }
    override public var settingsSize: SettingsViewSize { .Small }

    override public func settingsView() -> AnyView
    {
        self.performOnMainSync { AnyView(MediaPipePoseLandmarkSettingsView(model: self.settingsModel)) }
    }

    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MediaPipePoseLandmarkSettings>?

    private var settingsModel: MPSNodeSettingsModel<MediaPipePoseLandmarkSettings>
    {
        self.performOnMainSync
        {
            if let model = self.settingsModelStorage { return model }
            let model = MPSNodeSettingsModel(node: self, settings: self.modelSettings)
            self.settingsModelStorage = model
            return model
        }
    }

    override public func enableExecution(renderer: GraphRenderer) throws
    {
        try self.prepareModel(for: self.selectedTier, execution: self.modelExecution)
        self.executionEnabled = true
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
    /// Sample time captured when this inference was recorded, independent of callback delay.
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
            if executionInfo.iterationInfo == nil {
                cancelPendingCompletions()
                subjectTracker.reset()
            }
            clearLandmarkOutputs()
            return
        }
        let refreshInference = needsInference || super.isDirty
        needsInference = false

        // Subjects keep independent filters; Iterator delivery remains asynchronous.
        let insideIterator = executionInfo.iterationInfo != nil

        if (self.inputImage.valueDidChange || refreshInference), let inputImage = self.inputImage.value
        {
            let region = self.inputRegionOfInterest.value ?? Self.fullFrameRegion
            let rotation = self.inputRotation.value ?? 0
            let tier = self.selectedTier
            let synchronous = self.modelSettings.inferenceTiming == .synchronous

            try self.detectLandmarks(image: inputImage, region: region, rotation: rotation, tier: tier, renderer: renderer, commandBuffer: commandBuffer, synchronous: synchronous, insideIterator: insideIterator, enableSmoothing: self.inputEnableSmoothing.value ?? true, frameNumber: executionInfo.timing.frameNumber, timestamp: executionInfo.timing.hostMediaTime)
        }


        // Deferred outputs are restored by Fabric at this execution's entry.
        // Never overwrite them from another iteration's node-wide cached result.
    }

    private func clearLandmarkOutputs() {
        outputSubjectID.send(nil)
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
            return
        }

        // Smooth in the raw [0,1] bottom-left + z space lastLandmarks is
        // already in, then derive both outputs from the smoothed result
        // -- not smoothing post-unitPoint(), which would put x/y in
        // different, aspect-dependent ranges.
        let world = self.lastWorldLandmarks
        let smoothedLandmarks: [simd_float3]
        let smoothedWorldLandmarks: [simd_float3]
        if enableSmoothing && (!insideIterator || publishingSubject != nil)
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
        self.outputSubjectID.send(publishingSubject?.id)
        let scenePoints = MediaPipeLandmarkSceneSpace.scenePoints(
            imageLandmarks: smoothedLandmarks,
            worldLandmarks: smoothedWorldLandmarks,
            weights: world.confidence,
            aspect: aspect
        )
        self.outputLandmarksScene.send(scenePoints)
        if let request = publishingDiagnosticRequest {
            let cameraDistance = PerspectiveCameraNode.defaultPosition.z
            var errorSum: Float = 0
            var maximumError: Float = 0
            var validCount = 0
            for index in scenePoints.indices {
                let position = scenePoints[index]
                let distance = cameraDistance - position.z
                guard distance > .ulpOfOne else { continue }
                let projected = simd_float2(position.x, position.y) * cameraDistance / distance
                let errorPixels = simd_distance(projected, points[index]) * lastInferenceSize.x / 2
                guard errorPixels.isFinite else { continue }
                errorSum += errorPixels
                maximumError = max(maximumError, errorPixels)
                validCount += 1
            }
            let meanError = validCount > 0 ? errorSum / Float(validCount) : .nan
            print("SightPoseProjection frame=\(request.frame) subject=\(request.id) meanPixels=\(meanError) maxPixels=\(maximumError) joints=\(validCount) image=\(lastInferenceSize)")
        }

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
    private func detectLandmarks(image: FabricImage, region detectorRegion: simd_float4, rotation detectorRotation: Float, tier: ModelTier, renderer: GraphRenderer, commandBuffer: MTLCommandBuffer, synchronous: Bool, insideIterator: Bool, enableSmoothing: Bool, frameNumber: Int, timestamp: TimeInterval) throws
    {
        let startTime = Date()
        try self.prepareModel(for: tier, execution: self.modelExecution)
        guard let preprocessor = self.preprocessor, let model = self.model else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe pose landmark model is unavailable")
        }
        let outputBuffers = try self.outputBuffers(for: tier, model: model)

        let request = subjectTracker.request(
            region: detectorRegion, rotation: detectorRotation,
            imageSize: simd_float2(Float(image.presentationSize.width), Float(image.presentationSize.height)),
            imageIdentity: ObjectIdentifier(image), frame: frameNumber, timestamp: timestamp,
            explicitID: inputSubjectID.value)
        let region = request.crop.region
        let rotation = request.crop.rotation
        // Deferred values belong to an iteration slot; a changed subject must not inherit them.
        if insideIterator && outputSubjectID.value != request.id { clearLandmarkOutputs() }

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
            guard request.beginCompletion() else { return }
            self.publishingSubject = request.subject
            defer {
                self.publishingSubject = nil
                self.publishingDiagnosticRequest = nil
            }
            let tracked = MediaPipePoseLandmarkProjection.trackedRegion(from: value.auxiliaryLandmarks, presentationSize: image.presentationSize)
            if self.poseDiagnosticsEnabled && request.timestamp >= self.nextDiagnosticTimestamp {
                self.diagnosticFrame = request.frame
                self.nextDiagnosticTimestamp = request.timestamp + 1
            }
            if self.poseDiagnosticsEnabled && self.diagnosticFrame == request.frame {
                self.publishingDiagnosticRequest = request
                let nose = value.landmarks.first
                let hips: simd_float3? = value.landmarks.count > 24
                    ? (value.landmarks[23] + value.landmarks[24]) / 2 : nil
                print("SightPose frame=\(request.frame) subject=\(request.id) tier=\(tier.rawValue) cropSource=input presence=\(outputs[1].first ?? -1) detector=\(detectorRegion) detectorRotation=\(detectorRotation) crop=\(request.crop.region) cropRotation=\(request.crop.rotation) nose=\(String(describing: nose)) hips=\(String(describing: hips)) feedback=\(String(describing: tracked))")
            }
            self.applyReadbackResult(recorded)
            self.lastLandmarksTimestampStorage = request.timestamp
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
        subjectTracker.reset()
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
        subjectTracker.reset()
        needsInference = true

        self.model = nil
        self.preprocessor = nil
        self.segmentationMaskProjector = nil
        self.preparedTier = nil
        self.preparedExecution = nil
    }

    private var modelExecution: MPSModelExecution
    {
        self.modelSettings.execution
    }

    /// `landmark` is normalized full-image, bottom-left origin.
    private func unitPoint(from landmark: simd_float3, aspect: Float) -> simd_float2
    {
        simd_float2(remap(landmark.x, 0.0, 1.0, -1.0, 1.0),
                    remap(landmark.y, 0.0, 1.0, -aspect, aspect))
    }
}

private struct MediaPipePoseLandmarkSettingsView: View
{
    @Bindable var model: MPSNodeSettingsModel<MediaPipePoseLandmarkSettings>

    var body: some View
    {
        Form
        {
            Picker("Model Tier", selection: self.$model.settings.modelTier)
            {
                ForEach(MediaPipePoseLandmarkSettings.ModelTier.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            MPSModelExecutionPickers(precision: self.$model.settings.precision,
                                     computeUnits: self.$model.settings.computeUnits,
                                     inferenceTiming: self.$model.settings.inferenceTiming)
        }
        .padding()
    }
}

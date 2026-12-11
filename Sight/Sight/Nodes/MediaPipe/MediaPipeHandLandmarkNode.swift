//
//  MediaPipeHandLandmarkNode.swift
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

/// Runs MediaPipe's hand landmark model against a caller-supplied region +
/// rotation. Standalone comparison test against HandPoseAnalysisNode's
/// RTMPose-based pipeline — not wired into it. Wire MediaPipe Hand
/// Detection's Region/Rotation outputs into this node's matching
/// inputs.
///
/// For multiple hands (MediaPipe Hand Detection's Multi mode), this node's
/// own ports don't change — wire it inside an Iterator fed by Detection's
/// Regions/Rotations (Iterator Info + an Array Index Value node picking
/// Regions[i]/Rotations[i] per iteration; an Array Append/Queue node
/// collects each iteration's Landmarks back into an array). Running inside
/// an Iterator preserves the selected timing and bypasses
/// smoothing for that execute() call — an Iterator re-executes this same
/// node instance N times
/// sequentially within one frame, so the async path's later-arriving
/// completion and the one shared smoothing filter would both apply to the
/// wrong subject's data.
public class MediaPipeHandLandmarkNode: Node
{
    override public class var name: String { "MediaPipe Hand Landmarks" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Runs MediaPipe's hand landmark model, via MPSGraph, against a region + rotation from MediaPipe Hand Detection (test/comparison path, separate from HandPoseAnalysisNode/RTMPose). Outputs the same 21-keypoint finger groupings as Hand Pose Analysis for side-by-side comparison." }

    override public class func registerPorts() -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts()

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to analyze for hand landmarks")),
            ("inputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Inlet, description: "Hand region as (x, y, width, height) normalized bottom-left-origin — wire in from MediaPipe Hand Detection's Region output. Defaults to the full frame when unconnected.")),
            ("inputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Inlet, description: "Optional detector subject identity. Unconnected regions are associated geometrically.")),
            ("inputRotation", NodePort<Float>(name: "Rotation", kind: .Inlet, description: "In-plane rotation in radians — wire in from MediaPipe Hand Detection's Rotation output. Defaults to 0 (no rotation) when unconnected.")),
            ("inputEnableSmoothing", ParameterPort(parameter: BoolParameter("Smoothing", true, .toggle, "Temporally smooth landmarks with a One Euro filter. Disable to see the model's raw, unsmoothed output."))),

            ("outputThumb", NodePort<ContiguousArray<simd_float2>>(name: "Thumb", kind: .Outlet, description: "Thumb points ordered CMC, MP, IP, Tip in unit coordinates")),
            ("outputIndex", NodePort<ContiguousArray<simd_float2>>(name: "Index", kind: .Outlet, description: "Index finger points ordered MCP, PIP, DIP, Tip in unit coordinates")),
            ("outputMiddle", NodePort<ContiguousArray<simd_float2>>(name: "Middle", kind: .Outlet, description: "Middle finger points ordered MCP, PIP, DIP, Tip in unit coordinates")),
            ("outputRing", NodePort<ContiguousArray<simd_float2>>(name: "Ring", kind: .Outlet, description: "Ring finger points ordered MCP, PIP, DIP, Tip in unit coordinates")),
            ("outputLittle", NodePort<ContiguousArray<simd_float2>>(name: "Little", kind: .Outlet, description: "Little finger points ordered MCP, PIP, DIP, Tip in unit coordinates")),
            ("outputWrist", NodePort<simd_float2>(name: "Wrist", kind: .Outlet, description: "Position of wrist in unit coordinates")),
            ("outputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Outlet, description: "Identity associated with these landmarks; not a recognition identifier.")),
            ("outputLandmarks", NodePort<ContiguousArray<simd_float2>>(name: "Landmarks", kind: .Outlet, description: "All 21 hand landmarks (MediaPipe's own HAND_CONNECTIONS order: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=little) on the image plane, in unit coordinates (-1...1 horizontally, -aspect...aspect vertically). Same order as 3D Landmarks.")),
            ("outputLandmarksScene", NodePort<ContiguousArray<simd_float3>>(name: "3D Landmarks",kind: .Outlet, description: "All 21 hand landmarks (MediaPipe's own HAND_CONNECTIONS order: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=little) as the model's metric, view-independent world shape, placed in Fabric's scene space so the default perspective camera sees it on top of the image: it keeps its metric size and only its position is fit to the image landmarks, so a hand that appears larger sits nearer the camera (larger z); a hand 1 m away sits on the image plane. A true 3D shape, so x/y match the finger-group outputs only approximately. Directly comparable against MediaPipe Face/Pose Landmarks' own 3D Landmarks output, so all three can be composited in one 3D scene — not physically metric, just a consistent shared space. Empty if nothing was detected.")),
            ("outputTrackedRegionOfInterest", NodePort<simd_float4>(name: "Tracked Region", kind: .Outlet, description: "This frame's landmarks re-expressed as a region for tracking the same hand next frame, matching MediaPipe Hand Detection's Tracked Region inlet. Sent as nil (not a stale rect) whenever this frame's presence gate fails.")),
            ("outputTrackedRotation", NodePort<Float>(name: "Tracked Rotation", kind: .Outlet, description: "Paired with Tracked Region — wire into MediaPipe Hand Detection's Tracked Rotation inlet.")),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var inputRegionOfInterest: NodePort<simd_float4> { port(named: "inputRegionOfInterest") }
    public var inputSubjectID: NodePort<Int> { port(named: "inputSubjectID") }
    public var outputSubjectID: NodePort<Int> { port(named: "outputSubjectID") }
    public var inputRotation: NodePort<Float> { port(named: "inputRotation") }
    public var inputEnableSmoothing: ParameterPort<Bool> { port(named: "inputEnableSmoothing") }

    public var outputThumb: NodePort<ContiguousArray<simd_float2>> { port(named: "outputThumb") }
    public var outputIndex: NodePort<ContiguousArray<simd_float2>> { port(named: "outputIndex") }
    public var outputMiddle: NodePort<ContiguousArray<simd_float2>> { port(named: "outputMiddle") }
    public var outputRing: NodePort<ContiguousArray<simd_float2>> { port(named: "outputRing") }
    public var outputLittle: NodePort<ContiguousArray<simd_float2>> { port(named: "outputLittle") }
    public var outputWrist: NodePort<simd_float2> { port(named: "outputWrist") }
    public var outputLandmarks: NodePort<ContiguousArray<simd_float2>> { port(named: "outputLandmarks") }
    public var outputLandmarksScene: NodePort<ContiguousArray<simd_float3>> { port(named: "outputLandmarksScene") }
    public var outputTrackedRegionOfInterest: NodePort<simd_float4> { port(named: "outputTrackedRegionOfInterest") }
    public var outputTrackedRotation: NodePort<Float> { port(named: "outputTrackedRotation") }

    private static let fullFrameRegion = simd_float4(0, 0, 1, 1)


    private var preprocessor: MediaPipeCropPreprocessor?

    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors -- .storageModeShared so the completion handler can read them
    /// back without a CPU round-trip through submit().
    private var model: MediaPipeMPSGraph?
    private let subjectTracker = MediaPipeSubjectTracker(debugLabel: "Hand")
    private var publishingSubject: MediaPipeSubjectTracker.Subject?
    private var landmarksSmoothingFilter: MediaPipeLandmarksSmoothingFilter {
        publishingSubject?.imageFilter ?? defaultLandmarksSmoothingFilter
    }
    private var worldLandmarksSmoothingFilter: MediaPipeLandmarksSmoothingFilter {
        publishingSubject?.worldFilter ?? defaultWorldLandmarksSmoothingFilter
    }
    private let defaultLandmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(debugLabel: "Hand")
    private let defaultWorldLandmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(minCutoff: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingMinCutoff, beta: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingBeta)

    private var lastLandmarksStorage: [simd_float3] = []
    private var lastWorldLandmarksStorage: [simd_float3] = []
    private var lastLandmarksTimestampStorage: CFTimeInterval = 0
    private var lastRegionStorage: simd_float4 = MediaPipeHandLandmarkNode.fullFrameRegion

    private var preparedExecution: MPSModelExecution?

    /// How the model runs. Changed by apply(_:).
    public private(set) var modelSettings: MPSModelSettings = .defaults
    private typealias DecodedInferenceResult = (landmarks: [simd_float3], worldLandmarks: [simd_float3], region: simd_float4)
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
        self.lastWorldLandmarks = result.worldLandmarks
        self.lastRegion = result.region
    }


    public required init(context: Context)
    {
        super.init(context: context)
    }

    public init(context: Context, settings: MPSModelSettings)
    {
        self.modelSettings = settings
        super.init(context: context)
    }

    public required init(from decoder: any Decoder) throws
    {
        self.modelSettings = (try? MPSModelSettings(from: decoder)) ?? .defaults
        try super.init(from: decoder)
    }

    override public var settings: (any NodeSettings)? { self.modelSettings }

    /// A loaded model means execution is enabled: a change of model swaps
    /// it now, and one that fails to load leaves the old model and the
    /// settings as they were. A change of inference timing takes effect on
    /// the next frame.
    override public func apply(_ settings: any NodeSettings)
    {
        guard let settings = settings as? MPSModelSettings else { return }
        defer { self.performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        if settings != self.modelSettings
        {
            if self.model != nil
            {
                do
                {
                    try self.prepareModel(execution: settings.execution)
                }
                catch
                {
                    print("MediaPipeHandLandmarkNode: could not apply model settings: \(error)")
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
        self.performOnMainSync { AnyView(MPSModelSettingsView(model: self.settingsModel)) }
    }

    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MPSModelSettings>?

    private var settingsModel: MPSNodeSettingsModel<MPSModelSettings>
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
    /// The model's metric world landmarks for the same frame as
    /// lastLandmarks (same execution owner), in MediaPipe's own axes.
    private var lastWorldLandmarks: [simd_float3]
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
    /// Sample time captured when this inference was recorded, independent of callback delay.
    private var lastLandmarksTimestamp: CFTimeInterval
    {

        return self.lastLandmarksTimestampStorage
    }
    /// The region this frame's lastLandmarks were actually decoded against
    /// -- cached alongside lastLandmarks (same execution owner) so
    /// execute() can compute the smoothing filter's object-scale
    /// normalization without re-reading a possibly-since-changed inlet.
    private var lastRegion: simd_float4
    {
        get
        {
            return self.lastRegionStorage
        }
        set
        {
            self.lastRegionStorage = newValue

        }
    }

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
            let synchronous = self.modelSettings.inferenceTiming == .synchronous
            try self.detectLandmarks(image: inputImage, region: region, rotation: rotation, renderer: renderer, commandBuffer: commandBuffer, synchronous: synchronous, insideIterator: insideIterator, enableSmoothing: self.inputEnableSmoothing.value ?? true, frameNumber: executionInfo.timing.frameNumber, timestamp: executionInfo.timing.hostMediaTime)
        }


        // Deferred outputs are restored by Fabric at this execution's entry.
        // Never overwrite them from another iteration's node-wide cached result.
    }

    private func clearLandmarkOutputs() {
        outputSubjectID.send(nil)
        self.outputThumb.send(nil)
        self.outputIndex.send(nil)
        self.outputMiddle.send(nil)
        self.outputRing.send(nil)
        self.outputLittle.send(nil)
        self.outputWrist.send(nil)
        self.outputLandmarks.send(nil)
        self.outputLandmarksScene.send(nil)
        self.outputTrackedRegionOfInterest.send(nil)
        self.outputTrackedRotation.send(nil)
    }

    func publishLandmarks(inImage: FabricImage, insideIterator: Bool, enableSmoothing: Bool) {

        guard self.lastLandmarks.isEmpty == false else
        {
            clearLandmarkOutputs()
            self.landmarksSmoothingFilter.reset()
            self.worldLandmarksSmoothingFilter.reset()
            return
        }

        let smoothedLandmarks: [simd_float3]
        let smoothedWorldLandmarks: [simd_float3]
        if enableSmoothing && (!insideIterator || publishingSubject != nil)
        {
            let imageWidthPixels = self.lastInferenceSize.x
            let imageHeightPixels = self.lastInferenceSize.y
            let region = self.lastRegion
            let objectScalePixels = (region.z * imageWidthPixels + region.w * imageHeightPixels) / 2
            let timestampNanoseconds = Int64((self.lastLandmarksTimestamp * 1e9).rounded())
            smoothedLandmarks = self.landmarksSmoothingFilter.smooth(points: self.lastLandmarks, timestampNanoseconds: timestampNanoseconds, objectScalePixels: objectScalePixels, imageWidthPixels: imageWidthPixels, imageHeightPixels: imageHeightPixels)
            smoothedWorldLandmarks = MediaPipeLandmarkSceneSpace.smoothedWorldLandmarks(self.lastWorldLandmarks, filter: self.worldLandmarksSmoothingFilter, timestampNanoseconds: timestampNanoseconds)
        }
        else
        {
            self.landmarksSmoothingFilter.reset()
            self.worldLandmarksSmoothingFilter.reset()
            smoothedLandmarks = self.lastLandmarks
            smoothedWorldLandmarks = self.lastWorldLandmarks
        }

        let aspect = self.lastInferenceSize.y / self.lastInferenceSize.x

        self.outputThumb.send(self.unitPoints(from: smoothedLandmarks, at: MediaPipeHandLandmarkProjection.thumbIndices, aspect: aspect))
        self.outputIndex.send(self.unitPoints(from: smoothedLandmarks, at: MediaPipeHandLandmarkProjection.indexIndices, aspect: aspect))
        self.outputMiddle.send(self.unitPoints(from: smoothedLandmarks, at: MediaPipeHandLandmarkProjection.middleIndices, aspect: aspect))
        self.outputRing.send(self.unitPoints(from: smoothedLandmarks, at: MediaPipeHandLandmarkProjection.ringIndices, aspect: aspect))
        self.outputLittle.send(self.unitPoints(from: smoothedLandmarks, at: MediaPipeHandLandmarkProjection.littleIndices, aspect: aspect))

        if smoothedLandmarks.indices.contains(MediaPipeHandLandmarkProjection.wristIndex)
        {
            self.outputWrist.send(self.unitPoint(from: smoothedLandmarks[MediaPipeHandLandmarkProjection.wristIndex], aspect: aspect))
        }

        self.outputSubjectID.send(publishingSubject?.id)
        self.outputLandmarks.send(self.unitPoints(from: smoothedLandmarks, at: Array(smoothedLandmarks.indices), aspect: aspect))
        self.outputLandmarksScene.send(MediaPipeLandmarkSceneSpace.scenePoints(
            imageLandmarks: smoothedLandmarks,
            worldLandmarks: smoothedWorldLandmarks,
            weights: nil,
            aspect: aspect
        ))

        if let tracked = MediaPipeHandLandmarkProjection.trackedRegion(from: self.lastLandmarks, presentationSize: inImage.presentationSize)
        {
            self.outputTrackedRegionOfInterest.send(tracked.region)
            self.outputTrackedRotation.send(tracked.rotation)
        }
        else
        {
            self.outputTrackedRegionOfInterest.send(nil)
            self.outputTrackedRotation.send(nil)
        }
    }


    private func outputBuffers(for model: MediaPipeMPSGraph) throws -> [MTLBuffer]
    {

        let buffers = try model.outputBufferLengths.map { length -> MTLBuffer in
            guard let buffer = self.context.device.makeBuffer(length: length, options: .storageModeShared) else
            {
                throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate MediaPipe hand landmark output buffer")
            }
            return buffer
        }
        return buffers
    }

    /// All modes encode onto Fabric's frame buffer in graph order. Per-request output storage
    /// stays immutable; the execution owner consumes results now or in a later frame.
    private func detectLandmarks(image: FabricImage, region detectorRegion: simd_float4, rotation detectorRotation: Float, renderer: GraphRenderer, commandBuffer: MTLCommandBuffer, synchronous: Bool, insideIterator: Bool, enableSmoothing: Bool, frameNumber: Int, timestamp: TimeInterval) throws
    {
        let startTime = Date()
        try self.prepareModel(execution: self.modelExecution)
        guard let preprocessor = self.preprocessor, let model = self.model else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe hand landmark model is unavailable")
        }
        let outputBuffers = try self.outputBuffers(for: model)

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

        func projectedLandmarks(_ outputs: [[Float]]) -> (landmarks: [simd_float3], worldLandmarks: [simd_float3])
        {
            return Self.projectLandmarks(outputs: outputs, center: center, size: size, rotation: rotation)
        }

        try MPSFrameEncoding.encode(model: model, inputBuffer: inputBuffer,
                                    outputBuffers: outputBuffers, commandBuffer: targetBuffer)
        self.needsInference = false
        let capturedPresentationSize = simd_float2(Float(image.presentationSize.width), Float(image.presentationSize.height))
        try MPSFrameEncoding.complete(renderer: renderer, commandBuffer: targetBuffer, synchronous: synchronous) {
            // Own every request's buffers and source lease until the result is consumed or cancelled.
            withExtendedLifetime((image, model, preprocessor, inputBuffer)) {}
            let outputs = outputBuffers.map { buffer -> [Float] in
                Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self),
                                          count: buffer.length / MemoryLayout<Float>.stride))
            }
            MediaPipeInferenceTimingLogger.log(nodeName: Self.name, elapsed: Date().timeIntervalSince(startTime))
            let value: DecodedInferenceResult = {
                let projected = projectedLandmarks(outputs)
                return (projected.landmarks, projected.worldLandmarks, region)
            }()
            let recorded = RecordedInferenceResult(value: value, presentationSize: capturedPresentationSize)
            guard request.beginCompletion() else { return }
            self.publishingSubject = request.subject
            defer { self.publishingSubject = nil }
            self.applyReadbackResult(recorded)
            self.lastLandmarksTimestampStorage = request.timestamp
            self.publishLandmarks(inImage: image, insideIterator: insideIterator, enableSmoothing: enableSmoothing)
        }
    }

    /// outputs = [landmarks(63), presence(1), handedness(1), world_landmarks(63)].
    private static func projectLandmarks(outputs: [[Float]], center: simd_float2, size: simd_float2, rotation: Float) -> (landmarks: [simd_float3], worldLandmarks: [simd_float3])
    {
        guard outputs.count >= 4 else { return ([], []) }
        let (landmarksRaw, presenceRaw, handednessRaw, worldRaw) = (outputs[0], outputs[1], outputs[2], outputs[3])

        let presence = presenceRaw.first ?? 0
        let handedness = handednessRaw.first ?? 0

        // `center` is bottom-left-origin; flip to top-left for the
        // projection math, then flip the result back below.
        guard let hand = MediaPipeHandLandmarkProjection.project(
            landmarksRaw: landmarksRaw,
            worldLandmarksRaw: worldRaw,
            presence: presence,
            handednessRaw: handedness,
            rect: (cx: center.x, cy: 1 - center.y, width: size.x, height: size.y, rotation: rotation)
        ) else
        {
            return ([], [])
        }

        return (hand.landmarks.map { simd_float3($0.x, 1 - $0.y, $0.z) }, hand.worldLandmarks)
    }

    private static func mpsGraphModel(execution: MPSModelExecution, commandQueue: MTLCommandQueue) throws -> MediaPipeMPSGraph
    {
        try MediaPipeSharedModels.model(named: MediaPipeHandLandmarkProjection.resourcePrefix, inputWidth: Int(MediaPipeHandLandmarkProjection.landmarkSize), inputHeight: Int(MediaPipeHandLandmarkProjection.landmarkSize), execution: execution, commandQueue: commandQueue)
    }

    private func prepareModel(execution: MPSModelExecution) throws
    {
        guard self.model == nil || self.preparedExecution != execution else { return }
        let model = try Self.mpsGraphModel(execution: execution, commandQueue: self.context.commandQueue)
        self.preprocessor = try MediaPipeCropPreprocessor(
            device: self.context.device,
            outputWidth: Int(MediaPipeHandLandmarkProjection.landmarkSize),
            outputHeight: Int(MediaPipeHandLandmarkProjection.landmarkSize)
        )
        self.cancelPendingCompletions()
        subjectTracker.reset()
        self.needsInference = true
        self.model = model
        self.preparedExecution = execution
    }

    private func unitPoints(from landmarks: [simd_float3], at indices: [Int], aspect: Float) -> ContiguousArray<simd_float2>
    {
        var points = ContiguousArray<simd_float2>()
        points.reserveCapacity(indices.count)

        for index in indices where landmarks.indices.contains(index)
        {
            points.append(self.unitPoint(from: landmarks[index], aspect: aspect))
        }

        return points
    }

    /// `landmark` is normalized full-image, bottom-left origin.
    private func unitPoint(from landmark: simd_float3, aspect: Float) -> simd_float2
    {
        simd_float2(remap(landmark.x, 0.0, 1.0, -1.0, 1.0),
                    remap(landmark.y, 0.0, 1.0, -aspect, aspect))
    }
}

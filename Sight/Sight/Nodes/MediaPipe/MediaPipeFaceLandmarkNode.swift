//
//  MediaPipeFaceLandmarkNode.swift
//  Fabric
//

import Fabric
import Foundation
import Metal
import MetalPerformanceShaders
import Satin
import SwiftUI
import QuartzCore
import simd
import MPSMediaPipe

#if SWIFT_PACKAGE
import SatinCore
#endif

/// The settings of a MediaPipe Face Landmark node: which optional outputs
/// (Geometry, Transform) are present, and how the model runs. The outputs
/// reshape the node's port count, so they live in Settings rather than as
/// runtime values. Both default to off: most graphs only want 2D/Scene-Space
/// landmarks, and neither output is free to compute (a Procrustes solve
/// against the canonical face model).
public struct MediaPipeFaceLandmarkSettings: NodeSettings
{
    public var enableGeometry: Bool
    public var enableTransform: Bool
    public var precision: MPSModelPrecision
    public var computeUnits: MPSModelComputeUnits
    public var inferenceTiming: MPSInferenceTiming

    public static let defaults = MediaPipeFaceLandmarkSettings(enableGeometry: false, enableTransform: false, model: .defaults)

    public init(enableGeometry: Bool, enableTransform: Bool, model: MPSModelSettings)
    {
        self.enableGeometry = enableGeometry
        self.enableTransform = enableTransform
        self.precision = model.precision
        self.computeUnits = model.computeUnits
        self.inferenceTiming = model.inferenceTiming
    }

    public var model: MPSModelSettings
    {
        MPSModelSettings(precision: self.precision, computeUnits: self.computeUnits, inferenceTiming: self.inferenceTiming)
    }
}

/// Runs MediaPipe's FaceMesh landmark model (468 points, non-attention
/// variant — no iris refinement) against a caller-supplied region +
/// rotation. Standalone comparison path, mirroring
/// MediaPipeHandLandmarkNode's structure. Wire MediaPipe Face Detection's
/// Region/Rotation outputs into this node's matching inputs.
///
/// Unlike hand's 21 points (which map cleanly onto 5 named finger groups),
/// FaceMesh's 468-point topology has no equivalent small named grouping, so
/// this exposes the full landmark array rather than per-region ports.
///
/// Geometry and Transform are fit against the canonical face model
/// (FaceGeometrySolver, formerly the separate FaceGeometryNode/
/// FaceTransformNode — folded in here since both need the same raw
/// landmarks this node already holds). Each is a Settings toggle (Output
/// Settings), off by default: enabling one adds that port and starts
/// computing it every frame a face is present; disabling removes the port.
/// This is Settings-gated rather than connection-gated because the port's
/// very existence — not just whether its value gets computed — is what's
/// opt-in here, per the port-count-changes-only-via-Settings rule. Wire
/// Transform as Geometry's own placement transform; Transform matches
/// apparent size against whichever camera the graph is actually rendering
/// with (see Transform's own port description for the derivation), so it
/// stays correct under a custom camera, not just Fabric's default.
///
/// For multiple faces (MediaPipe Face Detection's Multi mode), this node's
/// own ports don't change — wire it inside an Iterator fed by Detection's
/// Regions/Rotations (Iterator Info + an Array Index Value node picking
/// Regions[i]/Rotations[i] per iteration; an Array Append/Queue node
/// collects each iteration's Landmarks back into an array). Running inside
/// an Iterator preserves the selected timing and bypasses
/// smoothing for that execute() call — an Iterator re-executes this same
/// node instance N times sequentially within one frame, so the async
/// path's later-arriving completion and the one shared smoothing filter
/// would both apply to the wrong subject's data.
public class MediaPipeFaceLandmarkNode: Node
{
    override public class var name: String { "MediaPipe Face Landmarks" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Runs MediaPipe's FaceMesh landmark model (468 points), via MPSGraph, against a region + rotation from MediaPipe Face Detection (test/comparison path, separate from FacePoseAnalysisNode/RTMPose)." }

    override public class func registerPorts() -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts()

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to analyze for face landmarks")),
            ("inputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Inlet, description: "Face region as (x, y, width, height) normalized bottom-left-origin — wire in from MediaPipe Face Detection's Region output. Defaults to the full frame when unconnected.")),
            ("inputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Inlet, description: "Optional detector subject identity. Unconnected regions are associated geometrically.")),
            ("inputRotation", NodePort<Float>(name: "Rotation", kind: .Inlet, description: "In-plane rotation in radians — wire in from MediaPipe Face Detection's Rotation output. Defaults to 0 (no rotation) when unconnected.")),
            ("inputEnableSmoothing", ParameterPort(parameter: BoolParameter("Smoothing", true, .toggle, "Temporally smooth landmarks with a One Euro filter. Disable to see the model's raw, unsmoothed output."))),

            ("outputSubjectID", NodePort<Int>(name: "Subject ID", kind: .Outlet, description: "Identity associated with these landmarks; not a recognition identifier.")),
            ("outputLandmarks", NodePort<ContiguousArray<simd_float2>>(name: "Landmarks", kind: .Outlet, description: "All 468 FaceMesh landmarks, in FaceMesh's own canonical index order, in unit coordinates")),
            ("outputLandmarksScene", NodePort<ContiguousArray<simd_float3>>(name: "3D Landmarks", kind: .Outlet, description: "All 468 FaceMesh landmarks (same order as Landmarks) as the canonical face model fit to this frame, placed in Fabric's scene space so the default perspective camera sees it on top of the image: it keeps its metric size and only its position is fit to the image landmarks, so a face that appears larger sits nearer the camera (larger z); a face 1 m away sits on the image plane. A true 3D shape, so x/y match Landmarks only approximately. Directly comparable against MediaPipe Hand/Pose Landmarks' own 3D Landmarks output, so all three can be composited in one 3D scene — not physically metric, just a consistent shared space. Empty if nothing was detected.")),
            ("outputTrackedRegionOfInterest", NodePort<simd_float4>(name: "Tracked Region", kind: .Outlet, description: "This frame's landmarks re-expressed as a region for tracking the same face next frame, matching MediaPipe Face Detection's Tracked Region inlet. Sent as nil (not a stale rect) whenever this frame's presence gate fails.")),
            ("outputTrackedRotation", NodePort<Float>(name: "Tracked Rotation", kind: .Outlet, description: "Paired with Tracked Region — wire into MediaPipe Face Detection's Tracked Rotation inlet.")),
        ]
    }

    /// Geometry/Transform port descriptions, shared between the dynamic-port
    /// registration in rebuildOptionalPorts(for:) and anyone wanting the
    /// exact wording without re-deriving it.
    private static let geometryPortName = "outputGeometry"
    private static let transformPortName = "outputTransform"

    private static func makeGeometryPort() -> Fabric.Port
    {
        NodePort<Geometry>(name: "Geometry", kind: .Outlet, description: "MediaPipe's canonical face model fit to this frame's landmarks (Procrustes solve): 468-vertex/898-triangle topology and UVs, vertex positions in centimeters with head pose normalized out — expression only, not rotation/translation. Wire Transform as this mesh's own placement. Not updated (retains its last value) when no face is present this frame.")
    }

    private static func makeTransformPort() -> Fabric.Port
    {
        NodePort<simd_float4x4>(name: "Transform", kind: .Outlet, description: "Rigid placement transform (uniform scale + rotation + translation, head pose only) mapping Geometry's centimeters onto 3D Landmarks: the same metric size and camera-fit position, already in Fabric's world units. Not updated (retains its last value) when no face is present this frame.")
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var inputRegionOfInterest: NodePort<simd_float4> { port(named: "inputRegionOfInterest") }
    public var inputSubjectID: NodePort<Int> { port(named: "inputSubjectID") }
    public var outputSubjectID: NodePort<Int> { port(named: "outputSubjectID") }
    public var inputRotation: NodePort<Float> { port(named: "inputRotation") }
    public var inputEnableSmoothing: ParameterPort<Bool> { port(named: "inputEnableSmoothing") }

    public var outputLandmarks: NodePort<ContiguousArray<simd_float2>> { port(named: "outputLandmarks") }
    public var outputLandmarksScene: NodePort<ContiguousArray<simd_float3>> { port(named: "outputLandmarksScene") }
    public var outputTrackedRegionOfInterest: NodePort<simd_float4> { port(named: "outputTrackedRegionOfInterest") }
    public var outputTrackedRotation: NodePort<Float> { port(named: "outputTrackedRotation") }

    /// Present only when Settings enables them -- see modelSettings.
    public var outputGeometry: NodePort<Geometry>? { findPort(named: Self.geometryPortName) }
    public var outputTransform: NodePort<simd_float4x4>? { findPort(named: Self.transformPortName) }

    // MARK: - Settings

    /// Which optional outputs are present and how the model runs. Changed by apply(_:).
    public private(set) var modelSettings: MediaPipeFaceLandmarkSettings = .defaults
    private typealias DecodedInferenceResult = (landmarks: [simd_float3], region: simd_float4)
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
        self.lastRegion = result.region
    }

    private var preparedExecution: MPSModelExecution?

    public required init(from decoder: any Decoder) throws
    {
        self.modelSettings = (try? MediaPipeFaceLandmarkSettings(from: decoder)) ?? .defaults

        try super.init(from: decoder)

        // Rebuild from the restored settings, evicting any dynamic port left
        // over from whatever settings the document was saved with.
        self.rebuildOptionalPorts(for: self.modelSettings)
    }

    public required init(context: Context)
    {
        super.init(context: context)
        self.rebuildOptionalPorts(for: self.modelSettings)
    }

    public init(context: Context, settings: MediaPipeFaceLandmarkSettings)
    {
        self.modelSettings = settings
        super.init(context: context)
        self.rebuildOptionalPorts(for: self.modelSettings)
    }

    override public var settings: (any NodeSettings)? { self.modelSettings }

    /// A loaded model means execution is enabled: a change of model swaps it
    /// now, and one that fails to load leaves the old model and the settings
    /// as they were. A change of inference timing takes effect on the next
    /// frame.
    override public func apply(_ settings: any NodeSettings)
    {
        guard let settings = settings as? MediaPipeFaceLandmarkSettings else { return }
        defer { self.performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        let previous = self.modelSettings
        if settings.model != previous.model
        {
            if self.model != nil
            {
                do
                {
                    try self.prepareModel(execution: settings.model.execution)
                }
                catch
                {
                    print("MediaPipeFaceLandmarkNode: could not apply model settings: \(error)")
                    return
                }
            }
            if settings.inferenceTiming != previous.inferenceTiming
            {
                self.cancelPendingCompletions()
                self.subjectTracker.reset()
                self.needsInference = true
            }
            self.markDirty()
        }
        self.modelSettings = settings
        if settings.enableGeometry != previous.enableGeometry || settings.enableTransform != previous.enableTransform
        {
            // A removed port registers its own undo; recordSettingsChange records the step.
            if let graph
            {
                graph.withoutUndoRegistration { self.rebuildOptionalPorts(for: settings) }
            }
            else
            {
                self.rebuildOptionalPorts(for: settings)
            }
        }
        super.apply(settings)
    }

    /// A change of optional outputs is an undo step. See Node.recordSettingsChange(from:).
    override public func recordSettingsChange(from previous: any NodeSettings)
    {
        guard let graph,
              let previous = previous as? MediaPipeFaceLandmarkSettings,
              previous.enableGeometry != self.modelSettings.enableGeometry || previous.enableTransform != self.modelSettings.enableTransform
        else { return }
        graph.undoManager?.registerUndo(withTarget: self) { node in
            node.setSettings(previous)
        }
        graph.undoManager?.setActionName("Change Face Landmark Output Settings")
    }

    private func rebuildOptionalPorts(for settings: MediaPipeFaceLandmarkSettings)
    {
        if settings.enableGeometry
        {
            if findPort(named: Self.geometryPortName) == nil
            {
                addDynamicPort(Self.makeGeometryPort(), name: Self.geometryPortName)
            }
        }
        else if let existing = findPort(named: Self.geometryPortName)
        {
            removePort(existing)
        }

        if settings.enableTransform
        {
            if findPort(named: Self.transformPortName) == nil
            {
                addDynamicPort(Self.makeTransformPort(), name: Self.transformPortName)
            }
        }
        else if let existing = findPort(named: Self.transformPortName)
        {
            removePort(existing)
        }
    }

    // MARK: - Settings View

    override public func providesSettingsView() -> Bool { true }
    override public var settingsSize: SettingsViewSize { .Small }

    override public func settingsView() -> AnyView
    {
        self.performOnMainSync { AnyView(MediaPipeFaceLandmarkSettingsView(model: self.settingsModel)) }
    }

    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MediaPipeFaceLandmarkSettings>?

    private var settingsModel: MPSNodeSettingsModel<MediaPipeFaceLandmarkSettings>
    {
        self.performOnMainSync
        {
            if let model = self.settingsModelStorage { return model }
            let model = MPSNodeSettingsModel(node: self, settings: self.modelSettings)
            self.settingsModelStorage = model
            return model
        }
    }

    private var modelExecution: MPSModelExecution
    {
        self.modelSettings.model.execution
    }

    private static let fullFrameRegion = simd_float4(0, 0, 1, 1)



    private var preprocessor: MediaPipeCropPreprocessor?

    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors -- .storageModeShared so the completion handler can read them
    /// back without a CPU round-trip through submit().
    private var model: MediaPipeMPSGraph?
    private let subjectTracker = MediaPipeSubjectTracker(debugLabel: "Face")
    private var publishingSubject: MediaPipeSubjectTracker.Subject?
    private var landmarksSmoothingFilter: MediaPipeLandmarksSmoothingFilter {
        publishingSubject?.imageFilter ?? defaultLandmarksSmoothingFilter
    }
    private let defaultLandmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(debugLabel: "Face")
    private var faceMeshGeometry: FaceMeshGeometry?

    private var lastLandmarksStorage: [simd_float3] = []
    private var lastLandmarksTimestampStorage: CFTimeInterval = 0
    private var lastRegionStorage: simd_float4 = MediaPipeFaceLandmarkNode.fullFrameRegion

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
        self.outputLandmarks.send(nil)
        self.outputLandmarksScene.send(nil)
        self.outputTrackedRegionOfInterest.send(nil)
        self.outputTrackedRotation.send(nil)
        self.outputGeometry?.send(nil)
        self.outputTransform?.send(nil)
    }

    func publishLandmarks(inImage: FabricImage, insideIterator: Bool, enableSmoothing: Bool) {

        guard self.lastLandmarks.isEmpty == false else
        {
            clearLandmarkOutputs()
            self.landmarksSmoothingFilter.reset()
            return
        }

        let smoothedLandmarks: [simd_float3]
        if enableSmoothing && (!insideIterator || publishingSubject != nil)
        {
            let imageWidthPixels = self.lastInferenceSize.x
            let imageHeightPixels = self.lastInferenceSize.y
            let region = self.lastRegion
            let objectScalePixels = (region.z * imageWidthPixels + region.w * imageHeightPixels) / 2
            let timestampNanoseconds = Int64((self.lastLandmarksTimestamp * 1e9).rounded())
            smoothedLandmarks = self.landmarksSmoothingFilter.smooth(points: self.lastLandmarks, timestampNanoseconds: timestampNanoseconds, objectScalePixels: objectScalePixels, imageWidthPixels: imageWidthPixels, imageHeightPixels: imageHeightPixels)
        }
        else
        {
            self.landmarksSmoothingFilter.reset()
            smoothedLandmarks = self.lastLandmarks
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

        // 3D Landmarks, Geometry and Transform all come from one placement:
        // the canonical face model at its metric size, positioned -- depth
        // included -- so the default perspective camera sees it on top of
        // the image (see MediaPipeLandmarkSceneSpace.facePlacement).
        // Transform maps Geometry's canonical-model centimeters onto the
        // 3D Landmarks.
        if let placement = MediaPipeLandmarkSceneSpace.facePlacement(imageLandmarks: smoothedLandmarks, aspect: aspect)
        {
            self.outputLandmarksScene.send(placement.scenePoints)
            if let outputGeometry = self.outputGeometry
            {
                if self.faceMeshGeometry?.metricLandmarks != placement.metricLandmarks {
                    let geometry = FaceMeshGeometry(context: self.context)
                    geometry.metricLandmarks = placement.metricLandmarks
                    geometry.update()
                    self.faceMeshGeometry = geometry
                }
                outputGeometry.send(self.faceMeshGeometry)
            }
            if let outputTransform = self.outputTransform
            {
                outputTransform.send(placement.poseTransform)
            }
        }
        else
        {
            outputGeometry?.send(nil)
            outputTransform?.send(nil)
            // No placement: each landmark's own 2.5D position.
            self.outputLandmarksScene.send(ContiguousArray(smoothedLandmarks.map { MediaPipeLandmarkSceneSpace.scenePoint(from: $0, aspect: aspect) }))
        }

        if let tracked = MediaPipeFaceLandmarkProjection.trackedRegion(from: self.lastLandmarks, presentationSize: inImage.presentationSize)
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
                throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate MediaPipe face landmark output buffer")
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
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe face landmark model is unavailable")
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

        func projectedLandmarks(_ outputs: [[Float]]) -> [simd_float3]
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
                return (projectedLandmarks(outputs), region)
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

    /// outputs[0] = landmarks (1404 floats), outputs[1] = presence.
    private static func projectLandmarks(outputs: [[Float]], center: simd_float2, size: simd_float2, rotation: Float) -> [simd_float3]
    {
        guard outputs.count >= 2 else { return [] }
        let (landmarksRaw, presenceRaw) = (outputs[0], outputs[1])

        // `center` is bottom-left-origin; flip to top-left for the
        // projection math, then flip the result back below.
        guard let face = MediaPipeFaceLandmarkProjection.project(
            landmarksRaw: landmarksRaw,
            presenceRaw: presenceRaw.first ?? -Float.greatestFiniteMagnitude,
            rect: (cx: center.x, cy: 1 - center.y, width: size.x, height: size.y, rotation: rotation)
        ) else
        {
            // Most likely cause when Region/Rotation are left
            // unconnected: the model is fed the whole frame stretched into a
            // square, an out-of-distribution input for FaceMesh. Wire in
            // MediaPipe Face Detection's Region/Rotation outputs.
            return []
        }

        return face.landmarks.map { simd_float3($0.x, 1 - $0.y, $0.z) }
    }

    private static func mpsGraphModel(execution: MPSModelExecution, commandQueue: MTLCommandQueue) throws -> MediaPipeMPSGraph
    {
        try MediaPipeSharedModels.model(named: MediaPipeFaceLandmarkProjection.resourcePrefix, inputWidth: Int(MediaPipeFaceLandmarkProjection.landmarkSize), inputHeight: Int(MediaPipeFaceLandmarkProjection.landmarkSize), execution: execution, commandQueue: commandQueue)
    }

    private func prepareModel(execution: MPSModelExecution) throws
    {
        guard self.model == nil || self.preparedExecution != execution else { return }
        let model = try Self.mpsGraphModel(execution: execution, commandQueue: self.context.commandQueue)
        self.preprocessor = try MediaPipeCropPreprocessor(
            device: self.context.device,
            outputWidth: Int(MediaPipeFaceLandmarkProjection.landmarkSize),
            outputHeight: Int(MediaPipeFaceLandmarkProjection.landmarkSize)
        )
        self.cancelPendingCompletions()
        subjectTracker.reset()
        self.needsInference = true
        self.model = model
        self.preparedExecution = execution
    }

    /// `landmark` is normalized full-image, bottom-left origin.
    private func unitPoint(from landmark: simd_float3, aspect: Float) -> simd_float2
    {
        simd_float2(remap(landmark.x, 0.0, 1.0, -1.0, 1.0),
                    remap(landmark.y, 0.0, 1.0, -aspect, aspect))
    }


}

/// Satin geometry sharing FaceGeometrySolver's canonical topology/UVs, with
/// per-frame-updated vertex positions and recomputed smooth normals.
/// Vertex/index buffers must be allocated with plain `malloc` (not Swift's
/// `UnsafeMutablePointer.allocate`) since SatinGeometry frees them with `free`.
private final class FaceMeshGeometry: SatinGeometry
{
    var metricLandmarks: [simd_float3] = FaceGeometrySolver.canonicalPositions
    {
        didSet { self._updateData = true }
    }

    override func generateGeometryData() -> GeometryData
    {
        let positions = self.metricLandmarks
        let uvs = FaceGeometrySolver.canonicalUVs
        let triangles = FaceGeometrySolver.canonicalTriangles
        let vertexCount = positions.count
        let indexCount = triangles.count

        guard
            vertexCount == uvs.count, vertexCount > 0, indexCount > 0,
            let vertexRaw = malloc(vertexCount * MemoryLayout<SatinVertex>.stride),
            let indexRaw = malloc(indexCount * MemoryLayout<TriangleIndices>.stride)
        else
        {
            return createGeometryData()
        }

        let vertexPointer = vertexRaw.bindMemory(to: SatinVertex.self, capacity: vertexCount)
        let indexPointer = indexRaw.bindMemory(to: TriangleIndices.self, capacity: indexCount)

        let normals = Self.computeSmoothNormals(positions: positions, triangles: triangles)
        for index in 0..<vertexCount
        {
            vertexPointer[index] = SatinVertex(position: positions[index], normal: normals[index], uv: uvs[index])
        }
        for (index, triangle) in triangles.enumerated()
        {
            indexPointer[index] = TriangleIndices(i0: triangle.0, i1: triangle.1, i2: triangle.2)
        }

        return GeometryData(vertexCount: Int32(vertexCount), vertexData: vertexPointer, indexCount: Int32(indexCount), indexData: indexPointer)
    }

    private static func computeSmoothNormals(positions: [simd_float3], triangles: [(UInt32, UInt32, UInt32)]) -> [simd_float3]
    {
        var normals = [simd_float3](repeating: .zero, count: positions.count)
        for triangle in triangles
        {
            let i0 = Int(triangle.0), i1 = Int(triangle.1), i2 = Int(triangle.2)
            let faceNormal = simd_cross(positions[i1] - positions[i0], positions[i2] - positions[i0])
            normals[i0] += faceNormal
            normals[i1] += faceNormal
            normals[i2] += faceNormal
        }
        return normals.map { simd_length($0) > 1e-12 ? simd_normalize($0) : simd_float3(0, 0, 1) }
    }
}

private struct MediaPipeFaceLandmarkSettingsView: View
{
    @Bindable var model: MPSNodeSettingsModel<MediaPipeFaceLandmarkSettings>

    var body: some View
    {
        Form
        {
            Toggle("Geometry Output", isOn: self.$model.settings.enableGeometry)
            Toggle("Transform Output", isOn: self.$model.settings.enableTransform)
            MPSModelExecutionPickers(precision: self.$model.settings.precision,
                                     computeUnits: self.$model.settings.computeUnits,
                                     inferenceTiming: self.$model.settings.inferenceTiming)
        }
        .padding()
    }
}

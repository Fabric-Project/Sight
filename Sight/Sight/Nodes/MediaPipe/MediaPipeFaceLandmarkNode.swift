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

/// Which of MediaPipeFaceLandmarkNode's optional outputs (Geometry,
/// Transform) are present -- reshapes the node's port count, so it lives in
/// Settings rather than as a runtime value. Both default to off: most graphs
/// only want 2D/Scene-Space landmarks, and neither output is free to compute
/// (a Procrustes solve against the canonical face model).
public struct MediaPipeFaceLandmarkOutputSettings: Codable, Equatable
{
    public var enableGeometry: Bool
    public var enableTransform: Bool

    public init(enableGeometry: Bool = false, enableTransform: Bool = false)
    {
        self.enableGeometry = enableGeometry
        self.enableTransform = enableTransform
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

    override public class func registerPorts(context: Context) -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts(context: context)

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to analyze for face landmarks")),
            ("inputRegionOfInterest", NodePort<simd_float4>(name: "Region", kind: .Inlet, description: "Face region as (x, y, width, height) normalized bottom-left-origin — wire in from MediaPipe Face Detection's Region output. Defaults to the full frame when unconnected.")),
            ("inputRotation", NodePort<Float>(name: "Rotation", kind: .Inlet, description: "In-plane rotation in radians — wire in from MediaPipe Face Detection's Rotation output. Defaults to 0 (no rotation) when unconnected.")),
            ("inputEnableSmoothing", ParameterPort(parameter: BoolParameter("Smoothing", true, .toggle, "Temporally smooth landmarks with a One Euro filter. Disable to see the model's raw, unsmoothed output."))),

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
    public var inputRotation: NodePort<Float> { port(named: "inputRotation") }
    public var inputEnableSmoothing: ParameterPort<Bool> { port(named: "inputEnableSmoothing") }

    public var outputLandmarks: NodePort<ContiguousArray<simd_float2>> { port(named: "outputLandmarks") }
    public var outputLandmarksScene: NodePort<ContiguousArray<simd_float3>> { port(named: "outputLandmarksScene") }
    public var outputTrackedRegionOfInterest: NodePort<simd_float4> { port(named: "outputTrackedRegionOfInterest") }
    public var outputTrackedRotation: NodePort<Float> { port(named: "outputTrackedRotation") }

    /// Present only when Output Settings enables them -- see outputSettings.
    public var outputGeometry: NodePort<Geometry>? { findPort(named: Self.geometryPortName) }
    public var outputTransform: NodePort<simd_float4x4>? { findPort(named: Self.transformPortName) }

    // MARK: - Output Settings (Geometry/Transform port presence)

    var outputSettings: MediaPipeFaceLandmarkOutputSettings
    {
        didSet
        {
            guard oldValue != outputSettings else { return }
            let previous = oldValue

            if let graph
            {
                graph.withoutUndoRegistration {
                    self.rebuildOptionalPorts(for: self.outputSettings)
                }
                graph.undoManager?.registerUndo(withTarget: self) { node in
                    node.outputSettings = previous
                }
                graph.undoManager?.setActionName("Change Face Landmark Output Settings")
            }
            else
            {
                self.rebuildOptionalPorts(for: self.outputSettings)
            }
        }
    }

    public private(set) var modelPrecision: MPSModelPrecision = .highQuality
    public private(set) var modelComputeUnits: MPSModelComputeUnits = .gpuAndNeuralEngine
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

    public private(set) var inferenceTiming: MPSInferenceTiming = .synchronous
    private var preparedExecution: MPSModelExecution?

    private enum OutputSettingsCodingKeys: String, CodingKey
    {
        case outputSettings
        case modelPrecision
        case modelComputeUnits
        case inferenceTiming
    }

    public required init(from decoder: any Decoder) throws
    {
        let container = try decoder.container(keyedBy: OutputSettingsCodingKeys.self)
        let decoded = try container.decodeIfPresent(MediaPipeFaceLandmarkOutputSettings.self, forKey: .outputSettings)

        // Initializing assignment -- didSet does not fire here, matching the
        // plain-creation path (ports are (re)built by rebuildOptionalPorts below).
        self.outputSettings = decoded ?? MediaPipeFaceLandmarkOutputSettings()
        self.modelPrecision = try container.decodeIfPresent(MPSModelPrecision.self, forKey: .modelPrecision) ?? .highQuality
        self.modelComputeUnits = try container.decodeIfPresent(MPSModelComputeUnits.self, forKey: .modelComputeUnits) ?? .gpuAndNeuralEngine
        self.inferenceTiming = try container.decodeIfPresent(MPSInferenceTiming.self, forKey: .inferenceTiming) ?? .synchronous

        try super.init(from: decoder)

        // Rebuild from the restored settings, evicting any dynamic port left
        // over from whatever settings the document was saved with.
        self.rebuildOptionalPorts(for: self.outputSettings)
    }

    public override func encode(to encoder: Encoder) throws
    {
        try super.encode(to: encoder)

        var container = encoder.container(keyedBy: OutputSettingsCodingKeys.self)
        try container.encode(self.outputSettings, forKey: .outputSettings)
        try container.encode(self.modelPrecision, forKey: .modelPrecision)
        try container.encode(self.modelComputeUnits, forKey: .modelComputeUnits)
        try container.encode(self.inferenceTiming, forKey: .inferenceTiming)
    }

    public required init(context: Context)
    {
        self.outputSettings = MediaPipeFaceLandmarkOutputSettings()
        super.init(context: context)
        self.rebuildOptionalPorts(for: self.outputSettings)
    }

    /// Designated init for programmatic construction with specific initial output settings.
    public init(context: Context, outputSettings: MediaPipeFaceLandmarkOutputSettings, modelPrecision: MPSModelPrecision = .highQuality, modelComputeUnits: MPSModelComputeUnits = .gpuAndNeuralEngine, inferenceTiming: MPSInferenceTiming = .synchronous)
    {
        self.outputSettings = outputSettings
        self.modelPrecision = modelPrecision
        self.modelComputeUnits = modelComputeUnits
        self.inferenceTiming = inferenceTiming
        super.init(context: context)
        self.rebuildOptionalPorts(for: self.outputSettings)
    }

    private func rebuildOptionalPorts(for settings: MediaPipeFaceLandmarkOutputSettings)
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
        AnyView(MediaPipeFaceLandmarkOutputSettingsView(
            model: self.outputSettingsModel,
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

    private func apply(modelPrecision: MPSModelPrecision)
    {
        guard modelPrecision != self.modelPrecision else { return }
        // A loaded model means execution is enabled: swap it now, keeping the
        // old one if the new precision fails to load.
        if self.model != nil
        {
            do
            {
                try self.prepareModel(execution: MPSModelExecution(precision: modelPrecision, computeUnits: self.modelComputeUnits))
            }
            catch
            {
                print("MediaPipeFaceLandmarkNode: could not apply precision: \(error)")
                return
            }
        }
        self.modelPrecision = modelPrecision
        self.markDirty()
    }

    private func apply(modelComputeUnits: MPSModelComputeUnits)
    {
        guard modelComputeUnits != self.modelComputeUnits else { return }
        // A loaded model means execution is enabled: swap it now, keeping the
        // old one if the new compute units fail to load.
        if self.model != nil
        {
            do
            {
                try self.prepareModel(execution: MPSModelExecution(precision: self.modelPrecision, computeUnits: modelComputeUnits))
            }
            catch
            {
                print("MediaPipeFaceLandmarkNode: could not apply compute units: \(error)")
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

    private lazy var outputSettingsModel = OutputSettingsModel(node: self)

    @Observable final class OutputSettingsModel
    {
        var enableGeometry: Bool
        {
            didSet
            {
                guard let node, enableGeometry != node.outputSettings.enableGeometry else { return }
                node.outputSettings.enableGeometry = enableGeometry
            }
        }
        var enableTransform: Bool
        {
            didSet
            {
                guard let node, enableTransform != node.outputSettings.enableTransform else { return }
                node.outputSettings.enableTransform = enableTransform
            }
        }

        private weak var node: MediaPipeFaceLandmarkNode?

        init(node: MediaPipeFaceLandmarkNode)
        {
            self.node = node
            self.enableGeometry = node.outputSettings.enableGeometry
            self.enableTransform = node.outputSettings.enableTransform
        }
    }

    private static let fullFrameRegion = simd_float4(0, 0, 1, 1)



    private var preprocessor: MediaPipeCropPreprocessor?

    /// GPU-resident destinations for MediaPipeMPSGraph.encode()'s output
    /// tensors -- .storageModeShared so the completion handler can read them
    /// back without a CPU round-trip through submit().
    private var model: MediaPipeMPSGraph?
    private let landmarksSmoothingFilter = MediaPipeLandmarksSmoothingFilter(debugLabel: "Face")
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
            let synchronous = self.inferenceTiming == .synchronous

            try self.detectLandmarks(image: inputImage, region: region, rotation: rotation, renderer: renderer, commandBuffer: commandBuffer, synchronous: synchronous, insideIterator: insideIterator, enableSmoothing: self.inputEnableSmoothing.value ?? true)
        }


        // Deferred outputs are restored by Fabric at this execution's entry.
        // Never overwrite them from another iteration's node-wide cached result.
    }

    private func clearLandmarkOutputs() {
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
        if enableSmoothing && !insideIterator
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
    private func detectLandmarks(image: FabricImage, region: simd_float4, rotation: Float, renderer: GraphRenderer, commandBuffer: MTLCommandBuffer, synchronous: Bool, insideIterator: Bool, enableSmoothing: Bool) throws
    {
        let startTime = Date()
        try self.prepareModel(execution: self.modelExecution)
        guard let preprocessor = self.preprocessor, let model = self.model else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe face landmark model is unavailable")
        }
        let outputBuffers = try self.outputBuffers(for: model)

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
            self.applyReadbackResult(recorded)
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

private struct MediaPipeFaceLandmarkOutputSettingsView: View
{
    @Bindable var model: MediaPipeFaceLandmarkNode.OutputSettingsModel
    let precision: Binding<String>
    let computeUnits: Binding<String>
    let inferenceTiming: Binding<String>

    var body: some View
    {
        Form
        {
            Toggle("Geometry Output", isOn: $model.enableGeometry)
            Toggle("Transform Output", isOn: $model.enableTransform)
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

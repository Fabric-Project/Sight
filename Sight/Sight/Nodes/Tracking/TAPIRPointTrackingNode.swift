//
//  TAPIRPointTrackingNode.swift
//  Fabric
//

import Fabric
import Foundation
import Metal
import MetalPerformanceShaders
import MPSMediaPipe
import MPSTAPNextPlusPlus
import Satin
import simd
import SwiftUI

/// The settings of a TAPIR Point Tracking node: the model's point capacity
/// and refinement passes, and how the model runs.
public struct TAPIRPointTrackingSettings: NodeSettings
{
    public var pointCapacity: Int
    public var refinementCount: Int
    public var precision: MPSModelPrecision
    public var computeUnits: MPSModelComputeUnits
    public var inferenceTiming: MPSInferenceTiming

    public static let defaults = TAPIRPointTrackingSettings(pointCapacity: 32, refinementCount: 1, precision: .highQuality, computeUnits: .gpuAndNeuralEngine, inferenceTiming: .synchronous)

    public init(pointCapacity: Int, refinementCount: Int, precision: MPSModelPrecision, computeUnits: MPSModelComputeUnits, inferenceTiming: MPSInferenceTiming)
    {
        self.pointCapacity = pointCapacity
        self.refinementCount = refinementCount
        self.precision = precision
        self.computeUnits = computeUnits
        self.inferenceTiming = inferenceTiming
    }

    var execution: MPSModelExecution
    {
        MPSModelExecution(precision: self.precision, computeUnits: self.computeUnits)
    }
}

/// Tracks caller-supplied points through a video stream using DeepMind's
/// causal BootsTAPIR model. Synchronous (the default Inference setting):
/// preprocessing, inference, recurrent-state updates and result copies go on
/// the node's own command buffer, which it commits and waits on, so results
/// belong to the current frame. Asynchronous: the same work is encoded onto
/// Fabric's shared MPSCommandBuffer, the node never commits or waits, and
/// numerical outputs are published after GPU completion, so they lag the
/// image stream.
public final class TAPIRPointTrackingNode: Node
{
    override public class var name: String { "TAPIR Point Tracking" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String {
        "Tracks points with the 256×256 causal BootsTAPIR model. Asynchronous inference encodes on Fabric's shared MPS command buffer and results lag a frame; Synchronous waits for them in the same frame. Point changes or Reset initialize a new tracking sequence."
    }

    private static let modelSize: Float = 256
    fileprivate static let pointCapacityOptions = ["1", "8", "16", "32", "64", "128", "256"]
    fileprivate static let refinementOptions = ["1", "2", "3", "4"]

    override public class func registerPorts() -> [(name: String, port: Fabric.Port)]
    {
        super.registerPorts() + [
            ("inputImage", NodePort<FabricImage>(
                name: "Image",
                kind: .Inlet,
                description: "Video frame to track, stretched to TAPIR's fixed 256×256 input"
            )),
            ("inputQueryPoints", NodePort<ContiguousArray<simd_float2>>(
                name: "Query Points",
                kind: .Inlet,
                description: "Points to initialize in Fabric unit coordinates (-1...1 horizontally, aspect-scaled vertically). Changing the array starts a new tracking sequence."
            )),
            ("inputReset", ParameterPort(parameter: BoolParameter(
                "Reset",
                false,
                .button,
                "Reinitialize the current query points on the next image"
            ))),
            ("outputTrackedPoints", NodePort<ContiguousArray<simd_float2>>(
                name: "Points",
                kind: .Outlet,
                description: "Latest completed tracks in Fabric unit coordinates, index-aligned with Query Points"
            )),
            ("outputVisible", NodePort<ContiguousArray<Bool>>(
                name: "Visible",
                kind: .Outlet,
                description: "Per-point TAPIR visibility classification"
            )),
            ("outputVisibilityConfidence", NodePort<ContiguousArray<Float>>(
                name: "Confidence",
                kind: .Outlet,
                description: "Per-point sigmoid(-occlusion) × sigmoid(-expected-distance) confidence"
            )),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var inputQueryPoints: NodePort<ContiguousArray<simd_float2>> { port(named: "inputQueryPoints") }
    public var inputReset: ParameterPort<Bool> { port(named: "inputReset") }
    public var outputTrackedPoints: NodePort<ContiguousArray<simd_float2>> { port(named: "outputTrackedPoints") }
    public var outputVisible: NodePort<ContiguousArray<Bool>> { port(named: "outputVisible") }
    public var outputVisibilityConfidence: NodePort<ContiguousArray<Float>> { port(named: "outputVisibilityConfidence") }

    private struct PreparedConfiguration: Equatable
    {
        let pointCapacity: Int
        let refinementCount: Int
        let computePrecision: TAPIRComputePrecision
        let computeUnits: TAPIRComputeUnits
    }

    private struct CompletedResult
    {
        let points: ContiguousArray<simd_float2>
        let visible: ContiguousArray<Bool>
        let visibilityConfidence: ContiguousArray<Float>
    }

    private var preparedConfiguration: PreparedConfiguration?
    private var preprocessor: MediaPipeCropPreprocessor?
    private var model: TAPIROnlineModel?
    private var sequenceInputs: TAPIRSequenceInputs?
    private var currentState: TAPIRCausalState?
    private var activeQueryPoints: ContiguousArray<simd_float2> = []
    private var activePresentationAspect: Float?
    private var lastResetValue = false


    /// The model's shape and how it runs. Changed by apply(_:).
    public private(set) var modelSettings: TAPIRPointTrackingSettings = .defaults
    private var executionEnabled = false

    public required init(context: Context)
    {
        super.init(context: context)
    }

    public init(context: Context, settings: TAPIRPointTrackingSettings)
    {
        self.modelSettings = settings
        super.init(context: context)
    }

    public required init(from decoder: any Decoder) throws
    {
        self.modelSettings = (try? TAPIRPointTrackingSettings(from: decoder)) ?? .defaults
        try super.init(from: decoder)
    }

    override public var settings: (any NodeSettings)? { self.modelSettings }

    /// While execution is enabled a change of model swaps it now, and one that
    /// fails to load leaves the old model and the settings as they were. A
    /// change of inference timing takes effect on the next frame.
    override public func apply(_ settings: any NodeSettings)
    {
        guard let settings = settings as? TAPIRPointTrackingSettings else { return }
        defer { self.performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        if settings != self.modelSettings
        {
            if self.executionEnabled
            {
                do
                {
                    try self.prepareModel(self.requestedConfiguration(for: settings))
                }
                catch
                {
                    print("TAPIRPointTrackingNode: could not apply model settings: \(error)")
                    return
                }
            }
            if settings.inferenceTiming != self.modelSettings.inferenceTiming
            {
                self.cancelPendingCompletions()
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
        self.performOnMainSync { AnyView(TAPIRPointTrackingSettingsView(model: self.settingsModel)) }
    }

    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<TAPIRPointTrackingSettings>?

    private var settingsModel: MPSNodeSettingsModel<TAPIRPointTrackingSettings>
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
        try self.prepareModel(self.requestedConfiguration(for: self.modelSettings))
        self.executionEnabled = true
        try super.enableExecution(renderer: renderer)
    }

    override public func disableExecution(renderer: GraphRenderer) throws
    {
        self.executionEnabled = false
        self.invalidatePreparedModel()
        self.clearPublishedResults()
        try super.disableExecution(renderer: renderer)
    }

    override public func stopExecution(renderer: GraphRenderer) throws
    {
        self.resetSequence()
        self.clearPublishedResults()
        try super.stopExecution(renderer: renderer)
    }

    override public func execute(
        renderer: GraphRenderer,
        executionInfo: GraphExecutionInfo,
        renderPassDescriptor: MTLRenderPassDescriptor,
        commandBuffer: MTLCommandBuffer
    ) throws
    {
        if self.inputImage.value == nil { self.resetSequence(cancelDelivery: executionInfo.iterationInfo == nil) }
        let resetValue = self.inputReset.value ?? false
        let resetTriggered = resetValue && !self.lastResetValue
        self.lastResetValue = resetValue

        guard self.inputImage.valueDidChange || self.inputQueryPoints.valueDidChange || resetTriggered || super.isDirty else { return }
        guard let image = self.inputImage.value else
        {
            self.clearPublishedResults()
            return
        }

        let queryPoints = self.inputQueryPoints.value ?? []
        guard !queryPoints.isEmpty else
        {
            self.resetSequence(cancelDelivery: executionInfo.iterationInfo == nil)
            self.clearPublishedResults()
            return
        }

        let configuration = self.requestedConfiguration(for: self.modelSettings)
        try self.prepareModel(configuration)
        guard let model, let preprocessor else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "TAPIR model is unavailable")
        }
        let synchronous = self.modelSettings.inferenceTiming == .synchronous
        guard let targetBuffer = commandBuffer as? MPSCommandBuffer else {
            throw GraphReadbackError.requiresRendererCommandBuffer
        }

        let boundedPoints = ContiguousArray(queryPoints.prefix(configuration.pointCapacity))
        let presentationAspect = Float(image.presentationSize.height / image.presentationSize.width)
        let mustResetSequence = resetTriggered
            || self.sequenceInputs == nil
            || boundedPoints != self.activeQueryPoints
            || presentationAspect != self.activePresentationAspect
        if mustResetSequence
        {
            try self.beginSequence(points: boundedPoints, image: image, model: model, pointCapacity: configuration.pointCapacity)
        }

        guard let sequenceInputs, let currentState else { return }
        let output = try model.makeOutput()
        let resetBuffer = mustResetSequence ? sequenceInputs.resetValueBuffer : sequenceInputs.continueValueBuffer

        commandBuffer.pushDebugGroup("MPS TAPIR Point Tracking")
        defer { commandBuffer.popDebugGroup() }

        let inputBuffer = try MPSFrameEncoding.crop(preprocessor: preprocessor,
            texture: image.texture,
            textureTransform: image.textureTransform,
            centerNormalizedBottomLeft: simd_float2(repeating: 0.5),
            sizeNormalized: simd_float2(repeating: 1),
            rotationRadians: 0,
            commandBuffer: targetBuffer
        )

        try model.encode(
            imageBuffer: inputBuffer,
            sequenceInputs: sequenceInputs,
            resetValueBuffer: resetBuffer,
            state: currentState,
            output: output,
            commandBuffer: targetBuffer
        )
        self.currentState = output.state

        let readbackLength = configuration.pointCapacity * 4 * MemoryLayout<Float>.stride
        guard let readbackBuffer = context.device.makeBuffer(length: readbackLength, options: .storageModeShared),
              let blitEncoder = targetBuffer.makeBlitCommandEncoder() else {
            throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate TAPIR result readback")
        }
        let floatStride = MemoryLayout<Float>.stride
        let pointCapacity = configuration.pointCapacity
        blitEncoder.label = "TAPIR result readback"
        blitEncoder.copy(from: output.tracksBuffer, sourceOffset: 0, to: readbackBuffer, destinationOffset: 0, size: pointCapacity * 2 * floatStride)
        blitEncoder.copy(from: output.occlusionLogitsBuffer, sourceOffset: 0, to: readbackBuffer, destinationOffset: pointCapacity * 2 * floatStride, size: pointCapacity * floatStride)
        blitEncoder.copy(from: output.expectedDistanceLogitsBuffer, sourceOffset: 0, to: readbackBuffer, destinationOffset: pointCapacity * 3 * floatStride, size: pointCapacity * floatStride)
        blitEncoder.endEncoding()

        let activePointCount = boundedPoints.count
        let aspect = presentationAspect

        try MPSFrameEncoding.complete(renderer: renderer, commandBuffer: targetBuffer, synchronous: synchronous) {
            withExtendedLifetime((image, model, sequenceInputs, output)) {}
            let result = Self.decodeResult(buffer: readbackBuffer, activePointCount: activePointCount,
                                          pointCapacity: pointCapacity, aspect: aspect)
            self.outputTrackedPoints.send(result.points)
            self.outputVisible.send(result.visible)
            self.outputVisibilityConfidence.send(result.visibilityConfidence)
        }

    }

    private func requestedConfiguration(for settings: TAPIRPointTrackingSettings) -> PreparedConfiguration
    {
        return PreparedConfiguration(
            pointCapacity: Self.pointCapacityOptions.compactMap(Int.init).contains(settings.pointCapacity) ? settings.pointCapacity : 32,
            refinementCount: Self.refinementOptions.compactMap(Int.init).contains(settings.refinementCount) ? settings.refinementCount : 1,
            computePrecision: settings.precision.tapir,
            computeUnits: settings.computeUnits.tapir
        )
    }

    private var modelExecution: MPSModelExecution
    {
        self.modelSettings.execution
    }

    private func prepareModel(_ requested: PreparedConfiguration) throws
    {
        guard self.preparedConfiguration != requested || self.model == nil else { return }
        let modelConfiguration = TAPIRConfiguration(
            maximumPointCount: requested.pointCapacity,
            refinementCount: requested.refinementCount,
            computePrecision: requested.computePrecision,
            computeUnits: requested.computeUnits
        )
        let model = try TAPIRSharedModels.model(
            configuration: modelConfiguration,
            commandQueue: self.context.commandQueue
        )
        let preprocessor = try MediaPipeCropPreprocessor(
            device: self.context.device,
            outputWidth: 256,
            outputHeight: 256,
            outputPixelRange: (-1, 1),
            maxFramesInFlight: SharedModelCapacity.framesInFlight
        )
        self.invalidatePreparedModel()
        self.model = model
        self.preprocessor = preprocessor
        self.preparedConfiguration = requested
    }

    private func beginSequence(points: ContiguousArray<simd_float2>, image: FabricImage, model: TAPIROnlineModel, pointCapacity: Int) throws
    {

        let aspect = Float(image.presentationSize.height / image.presentationSize.width)
        let rasterPoints = Self.paddedRasterPoints(from: points, aspect: aspect, capacity: pointCapacity)
        self.sequenceInputs = try model.makeSequenceInputs(queryPoints: rasterPoints.map { TAPIRPoint(x: $0.x, y: $0.y) })
        self.currentState = try model.makeCausalState()
        self.activeQueryPoints = points
        self.activePresentationAspect = aspect
    }

    private func resetSequence(cancelDelivery: Bool = true)
    {
        if cancelDelivery { cancelPendingCompletions() }
        self.sequenceInputs = nil
        self.currentState = nil
        self.activeQueryPoints = []
        self.activePresentationAspect = nil
    }

    private func invalidatePreparedModel()
    {
        self.resetSequence()
        self.preparedConfiguration = nil
        self.preprocessor = nil
        self.model = nil
    }


    private func clearPublishedResults()
    {
        self.outputTrackedPoints.send([])
        self.outputVisible.send([])
        self.outputVisibilityConfidence.send([])
    }

    static func paddedRasterPoints(from points: ContiguousArray<simd_float2>, aspect: Float, capacity: Int) -> [simd_float2]
    {
        guard capacity > 0 else { return [] }
        let bounded = points.prefix(capacity).map { self.rasterPoint(from: $0, aspect: aspect) }
        let paddingPoint = bounded.last ?? simd_float2(repeating: Self.modelSize / 2)
        return bounded + Array(repeating: paddingPoint, count: capacity - bounded.count)
    }

    static func rasterPoint(from unitPoint: simd_float2, aspect: Float) -> simd_float2
    {
        let safeAspect = max(aspect, Float.ulpOfOne)
        let normalizedX = (unitPoint.x + 1) / 2
        let normalizedBottomY = (unitPoint.y / safeAspect + 1) / 2
        return simd_float2(
            min(max(normalizedX * Self.modelSize, 0), Self.modelSize - Float.ulpOfOne),
            min(max((1 - normalizedBottomY) * Self.modelSize, 0), Self.modelSize - Float.ulpOfOne)
        )
    }

    static func unitPoint(from rasterPoint: simd_float2, aspect: Float) -> simd_float2
    {
        let normalizedX = rasterPoint.x / Self.modelSize
        let normalizedBottomY = 1 - rasterPoint.y / Self.modelSize
        return simd_float2(normalizedX * 2 - 1, (normalizedBottomY * 2 - 1) * aspect)
    }

    private static func decodeResult(buffer: MTLBuffer, activePointCount: Int, pointCapacity: Int, aspect: Float) -> CompletedResult
    {
        let values = buffer.contents().assumingMemoryBound(to: Float.self)
        var points = ContiguousArray<simd_float2>()
        var visible = ContiguousArray<Bool>()
        var confidence = ContiguousArray<Float>()
        points.reserveCapacity(activePointCount)
        visible.reserveCapacity(activePointCount)
        confidence.reserveCapacity(activePointCount)

        for index in 0..<activePointCount
        {
            points.append(Self.unitPoint(from: simd_float2(values[index * 2], values[index * 2 + 1]), aspect: aspect))
            let occlusionLogit = values[pointCapacity * 2 + index]
            let expectedDistanceLogit = values[pointCapacity * 3 + index]
            let visibilityConfidence = Self.sigmoid(-occlusionLogit) * Self.sigmoid(-expectedDistanceLogit)
            confidence.append(visibilityConfidence)
            visible.append(visibilityConfidence > 0.5)
        }
        return CompletedResult(
            points: points,
            visible: visible,
            visibilityConfidence: confidence
        )
    }

    private static func sigmoid(_ value: Float) -> Float
    {
        1 / (1 + exp(-value))
    }
}

private struct TAPIRPointTrackingSettingsView: View
{
    @Bindable var model: MPSNodeSettingsModel<TAPIRPointTrackingSettings>

    var body: some View
    {
        Form
        {
            Picker("Point Capacity", selection: self.$model.settings.pointCapacity)
            {
                ForEach(TAPIRPointTrackingNode.pointCapacityOptions.compactMap(Int.init), id: \.self) { Text(String($0)).tag($0) }
            }
            Picker("Refinement Passes", selection: self.$model.settings.refinementCount)
            {
                ForEach(TAPIRPointTrackingNode.refinementOptions.compactMap(Int.init), id: \.self) { Text(String($0)).tag($0) }
            }
            MPSModelExecutionPickers(precision: self.$model.settings.precision,
                                     computeUnits: self.$model.settings.computeUnits,
                                     inferenceTiming: self.$model.settings.inferenceTiming)
        }
        .padding()
    }
}

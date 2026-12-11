//
//  MediaPipeSelfieSegmentationNode.swift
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

/// The settings of a MediaPipe Selfie Segmentation node: the model variant,
/// and how the model runs. The mask stays on the GPU, so there is no
/// inference timing.
public struct MediaPipeSelfieSegmentationSettings: NodeSettings
{
    public enum ModelVariant: String, Codable, CaseIterable, Sendable
    {
        case general = "General"
        case landscape = "Landscape"
    }

    public var modelVariant: ModelVariant
    public var precision: MPSModelPrecision
    public var computeUnits: MPSModelComputeUnits

    public static let defaults = MediaPipeSelfieSegmentationSettings(modelVariant: .general, precision: .highQuality, computeUnits: .gpuAndNeuralEngine)

    public init(modelVariant: ModelVariant, precision: MPSModelPrecision, computeUnits: MPSModelComputeUnits)
    {
        self.modelVariant = modelVariant
        self.precision = precision
        self.computeUnits = computeUnits
    }

    var execution: MPSModelExecution
    {
        MPSModelExecution(precision: self.precision, computeUnits: self.computeUnits)
    }
}

/// Runs MediaPipe's Selfie Segmentation model (person-vs-background mask).
/// Standalone comparison path.
///
/// Unlike Face/Hand/Pose, there is no detector, no region, and no aspect-
/// preserving crop -- the whole frame is stretched into the tensor.
///
/// Two model variants: General (256x256), Landscape (256x144), selected in
/// Node Settings because switching variants reloads weights.
///
/// Image in, image out, entirely on the GPU, and structured exactly like
/// ZipDepthNode, the other image-only MPS node: crop-and-normalize, MPSGraph
/// inference and the mask projection are all encoded, in that order, onto
/// Fabric's own shared per-frame command buffer, never a second,
/// independently committed one. `MPSGraphExecutable.encode(to:)` never commits
/// anything on its own -- that's always the caller's explicit choice -- so as
/// long as this node never calls either, its work just sits encoded, in order,
/// alongside everything else, until whoever owns the shared buffer commits it
/// at the end of the frame. That also makes ordering against whatever upstream
/// node most recently wrote `inputImage`'s texture this same frame trivial:
/// same buffer, sequential encode order, no cross-buffer commit-order reasoning
/// needed at all. The mask is read from the model's output buffer by the
/// projection kernel directly, so there is no CPU readback and the result is
/// available downstream in the same frame it was produced. Having no numerical
/// port outputs, it has no synchronous path. See `MediaPipeMPSGraph.encode(...)`.
public class MediaPipeSelfieSegmentationNode: Node
{
    override public class var name: String { "MediaPipe Selfie Segmentation" }
    override public class var nodeType: Node.NodeType { .Image(imageType: .Analysis) }
    override public class var nodeExecutionMode: Node.ExecutionMode { .Processor }
    override public class var nodeTimeMode: Node.TimeMode { .None }
    override public class var nodeDescription: String { "Segments the prominent person in frame using MediaPipe's Selfie Segmentation model, via MPSGraph (test/comparison path). No detector or region — the whole frame is stretched directly into the model." }

    private typealias ModelVariant = MediaPipeSelfieSegmentation.Variant

    override public class func registerPorts() -> [(name: String, port: Fabric.Port)]
    {
        let ports = super.registerPorts()

        return ports +
        [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet, description: "Input image to segment")),
            ("outputSegmentationMask", NodePort<FabricImage>(name: "Segmentation Mask", kind: .Outlet, description: "Per-pixel person-segmentation confidence (sigmoid-activated), full image space, RGB-replicated with alpha 1. Not temporally smoothed.")),
        ]
    }

    public var inputImage: NodePort<FabricImage> { port(named: "inputImage") }
    public var outputSegmentationMask: NodePort<FabricImage> { port(named: "outputSegmentationMask") }

    /// The model's shape and how it runs. Changed by apply(_:).
    public private(set) var modelSettings: MediaPipeSelfieSegmentationSettings = .defaults

    /// Everything below is built for one variant's resolution and rebuilt
    /// together when the variant changes -- see `prepareModel`.
    private var preparedVariant: ModelVariant?
    private var preprocessor: MediaPipeCropPreprocessor?
    private var maskProjector: MediaPipeSegmentationMaskProjector?
    private var model: MediaPipeMPSGraph?

    /// GPU-only destination for MediaPipeMPSGraph.encode()'s output, read by
    /// the mask projection kernel on the same command buffer. Private, as
    /// nothing on the CPU ever reads it. Reused every frame: the next frame's
    /// write is ordered after this frame's projection by command buffer order.
    private var maskOutputBuffer: MTLBuffer?
    private var preparedExecution: MPSModelExecution?
    private var executionEnabled = false


    public required init(context: Context)
    {
        super.init(context: context)
    }

    public init(context: Context, settings: MediaPipeSelfieSegmentationSettings)
    {
        self.modelSettings = settings
        super.init(context: context)
    }

    public required init(from decoder: any Decoder) throws
    {
        self.modelSettings = (try? MediaPipeSelfieSegmentationSettings(from: decoder)) ?? .defaults
        try super.init(from: decoder)
    }

    override public var settings: (any NodeSettings)? { self.modelSettings }

    /// While execution is enabled a change of model swaps it now, and one that
    /// fails to load leaves the old model and the settings as they were.
    override public func apply(_ settings: any NodeSettings)
    {
        guard let settings = settings as? MediaPipeSelfieSegmentationSettings else { return }
        defer { self.performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        if settings != self.modelSettings
        {
            if self.executionEnabled
            {
                do
                {
                    try self.prepareModel(for: ModelVariant.from(settings.modelVariant.rawValue), execution: settings.execution)
                }
                catch
                {
                    print("MediaPipeSelfieSegmentationNode: could not apply model settings: \(error)")
                    return
                }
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
        self.performOnMainSync { AnyView(MediaPipeSelfieSegmentationSettingsView(model: self.settingsModel)) }
    }

    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MediaPipeSelfieSegmentationSettings>?

    private var settingsModel: MPSNodeSettingsModel<MediaPipeSelfieSegmentationSettings>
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
        try self.prepareModel(for: self.selectedVariant, execution: self.modelExecution)
        self.executionEnabled = true
        try super.enableExecution(renderer: renderer)
    }

    override public func disableExecution(renderer: GraphRenderer) throws
    {
        self.executionEnabled = false
        self.releasePreparedModel()
        try super.disableExecution(renderer: renderer)
    }

    override public func stopExecution(renderer: GraphRenderer) throws
    {
        self.outputSegmentationMask.send(nil)
        try super.stopExecution(renderer: renderer)
    }

    private func releasePreparedModel()
    {
        self.preparedVariant = nil
        self.preparedExecution = nil
        self.preprocessor = nil
        self.maskProjector = nil
        self.model = nil
        self.maskOutputBuffer = nil
    }

    public override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo, renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws
    {
        guard self.inputImage.valueDidChange || self.isDirty else { return }

        guard let inputImage = self.inputImage.value else
        {
            self.outputSegmentationMask.send(nil)
            return
        }

        let variant = self.selectedVariant
        try self.prepareModel(for: variant, execution: self.modelExecution)

        guard let preprocessor, let maskProjector, let model, let maskOutputBuffer else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe Selfie Segmentation model is unavailable")
        }

        let startTime = Date()
        let presentationSize = inputImage.presentationSize
        let outputImage = try renderer.newImage(withWidth: Int(presentationSize.width), height: Int(presentationSize.height))
        outputImage.texture.label = "MediaPipe Selfie Segmentation Mask"

        commandBuffer.pushDebugGroup("MediaPipe Selfie Segmentation")
        defer { commandBuffer.popDebugGroup() }

        let cropBuffer = try MPSFrameEncoding.crop(preprocessor: preprocessor,
            texture: inputImage.texture,
            textureTransform: inputImage.textureTransform,
            centerNormalizedBottomLeft: MediaPipeSelfieSegmentation.fullFrameCenter,
            sizeNormalized: MediaPipeSelfieSegmentation.fullFrameSize,
            rotationRadians: MediaPipeSelfieSegmentation.noRotation,
            commandBuffer: commandBuffer
        )

        guard let frameCommandBuffer = commandBuffer as? MPSCommandBuffer else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "MediaPipe Selfie Segmentation requires Fabric's per-frame MPSCommandBuffer")
        }
        guard try model.encode(inputBuffer: cropBuffer, outputBuffers: [maskOutputBuffer], commandBuffer: frameCommandBuffer) else
        {
            throw FabricError(.execution(.gpu), severity: .recoverable, message: "Model did not encode the requested invocation")
        }

        try maskProjector.encode(
            maskBuffer: maskOutputBuffer,
            applySigmoid: MediaPipeSelfieSegmentation.applySigmoid,
            centerNormalizedBottomLeft: MediaPipeSelfieSegmentation.fullFrameCenter,
            sizeNormalized: MediaPipeSelfieSegmentation.fullFrameSize,
            rotationRadians: MediaPipeSelfieSegmentation.noRotation,
            destinationTexture: outputImage.texture,
            commandBuffer: commandBuffer
        )

        // `commandBuffer` is Fabric's shared per-frame buffer -- this node never
        // waits on it, so it's still in flight when execute() returns.
        // GraphRendererTextureCache recycles a managed FabricImage's texture the
        // instant its last Swift reference drops, with no regard for whether the
        // GPU is still using it, so the images must stay alive until this
        // buffer's GPU work actually completes. The model and buffers need the
        // same treatment: `prepareModel` can reassign them on a later frame (a
        // variant change) while this frame's work is still in flight.
        commandBuffer.addCompletedHandler { [inputImage, outputImage, model, cropBuffer, maskOutputBuffer, maskProjector] _ in
            withExtendedLifetime((inputImage, outputImage, model, cropBuffer, maskOutputBuffer, maskProjector)) {}
            MediaPipeInferenceTimingLogger.log(nodeName: Self.name, elapsed: Date().timeIntervalSince(startTime))
        }

        self.outputSegmentationMask.send(outputImage)
    }

    private func prepareModel(for variant: ModelVariant, execution: MPSModelExecution) throws
    {
        guard self.preparedVariant != variant || self.preparedExecution != execution || self.model == nil else { return }

        let model = try Self.mpsGraphModel(for: variant, execution: execution, commandQueue: self.context.commandQueue)
        guard let length = model.outputBufferLengths.first,
              let maskOutputBuffer = self.context.device.makeBuffer(length: length, options: .storageModePrivate)
        else
        {
            throw FabricError(.execution(.outOfMemory), severity: .recoverable, message: "Could not allocate MediaPipe selfie segmentation mask output buffer")
        }
        maskOutputBuffer.label = "MediaPipe Selfie Segmentation Mask Output"

        let preprocessor = try MediaPipeCropPreprocessor(device: self.context.device, outputWidth: variant.inputWidth, outputHeight: variant.inputHeight)
        // The GPU-resident projection never uses the projector's per-slot CPU
        // scratch buffers, so one is enough.
        let maskProjector = try MediaPipeSegmentationMaskProjector(device: self.context.device, maskWidth: variant.inputWidth, maskHeight: variant.inputHeight, maxFramesInFlight: 1)

        self.preprocessor = preprocessor
        self.maskProjector = maskProjector
        self.model = model
        self.maskOutputBuffer = maskOutputBuffer
        self.preparedVariant = variant
        self.preparedExecution = execution
    }

    private static func mpsGraphModel(for variant: ModelVariant, execution: MPSModelExecution, commandQueue: MTLCommandQueue) throws -> MediaPipeMPSGraph
    {
        try MediaPipeSharedModels.model(named: variant.resourcePrefix, inputWidth: variant.inputWidth, inputHeight: variant.inputHeight, execution: execution, commandQueue: commandQueue)
    }

    private var selectedVariant: ModelVariant
    {
        ModelVariant.from(self.modelSettings.modelVariant.rawValue)
    }

    private var modelExecution: MPSModelExecution
    {
        self.modelSettings.execution
    }
}

private struct MediaPipeSelfieSegmentationSettingsView: View
{
    @Bindable var model: MPSNodeSettingsModel<MediaPipeSelfieSegmentationSettings>

    var body: some View
    {
        Form
        {
            Picker("Model Variant", selection: self.$model.settings.modelVariant)
            {
                ForEach(MediaPipeSelfieSegmentationSettings.ModelVariant.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            MPSModelExecutionPickers(precision: self.$model.settings.precision,
                                     computeUnits: self.$model.settings.computeUnits,
                                     inferenceTiming: nil)
        }
        .padding()
    }
}

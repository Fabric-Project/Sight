import Fabric
import Foundation
import Metal
import MPSRTMPose
import Satin
import simd
import SwiftUI

/// Shared top-down landmark preparation, configuration and result projection.
public class RTMPoseLandmarkNode: Node {
    public class var landmarkModel: RTMPoseGraphModel { .bodyTiny }
    public class var modelName: String { "Body Tiny" }
    public class var landmarkSchemaDescription: String { "COCO-17 body joints in Fabric image units." }
    public override class var name: String { "RTMPose Landmarks" }
    public override class var nodeType: NodeType { .Image(imageType: .Analysis) }
    public override class var nodeExecutionMode: ExecutionMode { .Processor }
    public override class var nodeTimeMode: TimeMode { .None }
    public override class var nodeDescription: String {
        "Top-down landmarks using MPSGraph. " + landmarkSchemaDescription + " Confidence is index-aligned; no metric 3D is inferred."
    }
    public override class func registerPorts() -> [(name: String, port: Fabric.Port)] {
        super.registerPorts() + [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet)),
            ("inputRegion", NodePort<simd_float4>(name: "Region", kind: .Inlet,
                description: "Region as normalized bottom-left xywh. The model's aspect/padding is applied once here.")),
            ("outputLandmarks", NodePort<ContiguousArray<simd_float2>>(name: "Landmarks", kind: .Outlet,
                description: landmarkSchemaDescription)),
            ("outputConfidence", NodePort<ContiguousArray<Float>>(name: "Confidence", kind: .Outlet))
        ]
    }
    public private(set) lazy var inputImage: NodePort<FabricImage> = port(named: "inputImage")
    public private(set) lazy var inputRegion: NodePort<simd_float4> = port(named: "inputRegion")
    public private(set) lazy var outputLandmarks: NodePort<ContiguousArray<simd_float2>> = port(named: "outputLandmarks")
    public private(set) lazy var outputConfidence: NodePort<ContiguousArray<Float>> = port(named: "outputConfidence")
    private var inference: RTMInferenceController
    public var modelSettings: MPSModelSettings { inference.settings }
    private var modelStatuses: [NodeStatus] = []

    public required init(context: Context) {
        inference = RTMInferenceController(family: .landmarks(Self.landmarkModel), settings: .defaults)
        super.init(context: context)
    }
    public init(context: Context, settings: MPSModelSettings) {
        inference = RTMInferenceController(family: .landmarks(Self.landmarkModel), settings: settings)
        super.init(context: context)
    }
    public required init(from decoder: Decoder) throws {
        inference = RTMInferenceController(family: .landmarks(Self.landmarkModel),
            settings: (try? MPSModelSettings(from: decoder)) ?? .defaults)
        try super.init(from: decoder)
    }
    public override var settings: (any NodeSettings)? { modelSettings }
    /// A model that fails to load leaves the active one, and the settings, as they were.
    public override func apply(_ settings: any NodeSettings) {
        guard let settings = settings as? MPSModelSettings else { return }
        defer { performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        guard settings != modelSettings else { return super.apply(settings) }
        do { try inference.apply(settings, context: context) }
        catch {
            modelStatuses = [.error(String(describing: error))]
            return
        }
        cancelPendingCompletions()
        modelStatuses = []
        markDirty()
        super.apply(settings)
    }
    public override func deriveStatuses() -> [NodeStatus] { modelStatuses }
    public override func providesSettingsView() -> Bool { true }
    public override var settingsSize: SettingsViewSize { .Small }
    public override func settingsView() -> AnyView {
        performOnMainSync { AnyView(RTMConfigurationSettingsView(modelName: Self.modelName, model: settingsModel)) }
    }
    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MPSModelSettings>?
    private var settingsModel: MPSNodeSettingsModel<MPSModelSettings> {
        performOnMainSync {
            if let model = settingsModelStorage { return model }
            let model = MPSNodeSettingsModel(node: self, settings: modelSettings)
            settingsModelStorage = model
            return model
        }
    }
    public override func enableExecution(renderer: GraphRenderer) throws {
        try inference.enable(context: context)
        try super.enableExecution(renderer: renderer)
    }
    public override func stopExecution(renderer: GraphRenderer) throws {
        cancelPendingCompletions()
        try super.stopExecution(renderer: renderer)
    }
    public override func disableExecution(renderer: GraphRenderer) throws {
        inference.disable()
        try super.disableExecution(renderer: renderer)
    }
    public override func execute(renderer: GraphRenderer, executionInfo: GraphExecutionInfo,
                                 renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws {
        guard let image = inputImage.value else {
            outputLandmarks.send(nil)
            outputConfidence.send(nil)
            return
        }
        let inputSize = CGSize(width: Self.landmarkModel.inputWidth, height: Self.landmarkModel.inputHeight)
        let region = RTMPoseGeometry.topDownCroppedRegion(
            regionOfInterest: inputRegion.value ?? simd_float4(0, 0, 1, 1),
            presentationSize: image.presentationSize, modelInputSize: inputSize)
        let aspect = Float(image.presentationSize.height / image.presentationSize.width)
        let landmarks = outputLandmarks
        let confidence = outputConfidence
        try inference.infer(image: image, region: region, renderer: renderer, commandBuffer: commandBuffer) { result in
            guard case let .landmarks(decoded) = result else { return }
            let points = RTMPoseGeometry.remapToFullImage(decoded, regionOfInterest: region, modelInputSize: inputSize)
            landmarks.send(ContiguousArray(points.map { simd_float2($0.x * 2 - 1, ($0.y * 2 - 1) * aspect) }))
            confidence.send(ContiguousArray(decoded.map(\.confidence)))
        }
    }
}

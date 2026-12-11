import Fabric
import Foundation
import Metal
import MPSRTMPose
import Satin
import simd
import SwiftUI

public enum RTMDetectionMode: String, CaseIterable, NodeStrategyOption {
    case single = "Single"
    case multi = "Multi"
}

public final class RTMDetPersonDetectionNode: StrategyNode {
    public override class var name: String { "RTMDet Person Detection" }
    public override class var nodeType: NodeType { .Image(imageType: .Analysis) }
    public override class var nodeExecutionMode: ExecutionMode { .Processor }
    public override class var nodeTimeMode: TimeMode { .None }
    public override class var nodeDescription: String {
        "RTMDet Nano person boxes with MPSGraph. Single/Multi is a setting. Regions are normalized bottom-left xywh, ordered by confidence, not persistent identity."
    }
    public override class var strategyOptions: [any NodeStrategyOption] { RTMDetectionMode.allCases }
    public override func deriveSubtitle() -> String? { nil }
    public override class func registerPorts() -> [(name: String, port: Fabric.Port)] {
        super.registerPorts() + [
            ("inputImage", NodePort<FabricImage>(name: "Image", kind: .Inlet)),
            ("inputDetectionConfidence", ParameterPort(parameter: FloatParameter("Detection Confidence", 0.4, 0, 1, .slider))),
            ("outputCount", NodePort<Int>(name: "Count", kind: .Outlet))
        ]
    }
    public private(set) lazy var inputImage: NodePort<FabricImage> = port(named: "inputImage")
    public private(set) lazy var inputDetectionConfidence: ParameterPort<Float> = port(named: "inputDetectionConfidence")
    public private(set) lazy var outputCount: NodePort<Int> = port(named: "outputCount")
    public private(set) var inputMaxDetections: ParameterPort<Int>?
    public private(set) var outputRegion: NodePort<simd_float4>?
    public private(set) var outputRegions: NodePort<ContiguousArray<simd_float4>>?
    public private(set) var outputConfidence: NodePort<Float>?
    public private(set) var outputConfidences: NodePort<ContiguousArray<Float>>?

    public override func rebuildPorts(forStrategy strategy: (any NodeStrategyOption)?) {
        cancelPendingCompletions()
        super.rebuildPorts(forStrategy: strategy)
        let mode = strategy as? RTMDetectionMode ?? .single
        let wanted: [(name: String, port: Fabric.Port)]
        if mode == .single {
            wanted = [
                ("outputRegion", NodePort<simd_float4>(name: "Region", kind: .Outlet)),
                ("outputConfidence", NodePort<Float>(name: "Confidence", kind: .Outlet))
            ]
        } else {
            wanted = [
                ("inputMaxDetections", ParameterPort(parameter: IntParameter("Max Detections", 8, 1, 64, .inputfield))),
                ("outputRegions", NodePort<ContiguousArray<simd_float4>>(name: "Regions", kind: .Outlet)),
                ("outputConfidences", NodePort<ContiguousArray<Float>>(name: "Confidence", kind: .Outlet))
            ]
        }
        for name in ["inputMaxDetections", "outputRegion", "outputConfidence", "outputRegions", "outputConfidences"]
            where !wanted.contains(where: { $0.name == name }) {
            if let port = findPort(named: name) { removePort(port) }
        }
        for (name, port) in wanted where findPort(named: name) == nil { addDynamicPort(port, name: name) }
        let order = ["inputImage", "inputDetectionConfidence"] + wanted.map(\.name) + ["outputCount"]
        reorderPorts(order.compactMap { findPort(named: $0) })
        inputMaxDetections = findPort(named: "inputMaxDetections")
        outputRegion = findPort(named: "outputRegion")
        outputRegions = findPort(named: "outputRegions")
        outputConfidence = findPort(named: "outputConfidence")
        outputConfidences = findPort(named: "outputConfidences")
    }
    private var inference = RTMInferenceController(family: .person, settings: .defaults)
    public var modelSettings: MPSModelSettings { inference.settings }
    private var modelStatuses: [NodeStatus] = []

    public required init(context: Context) { super.init(context: context) }
    public init(context: Context, settings: MPSDetectionSettings) {
        inference = RTMInferenceController(family: .person, settings: settings.model)
        super.init(context: context, initialStrategy: settings.strategy)
    }
    public required init(from decoder: Decoder) throws {
        inference = RTMInferenceController(family: .person, settings: (try? MPSModelSettings(from: decoder)) ?? .defaults)
        try super.init(from: decoder)
    }
    public override var settings: (any NodeSettings)? { MPSDetectionSettings(strategy: strategyName, model: modelSettings) }
    /// A model that fails to load leaves the active one, and the settings, as they were.
    public override func apply(_ settings: any NodeSettings) {
        guard let settings = settings as? MPSDetectionSettings else { return }
        defer { performOnMainAsync { [weak self] in self?.settingsModelStorage?.refreshFromNode() } }
        if settings.model != modelSettings {
            do { try inference.apply(settings.model, context: context) }
            catch {
                modelStatuses = [.error(String(describing: error))]
                return
            }
            cancelPendingCompletions()
            modelStatuses = []
            markDirty()
        }
        super.apply(settings)
    }
    public override func deriveStatuses() -> [NodeStatus] { modelStatuses }
    public override func providesSettingsView() -> Bool { true }
    public override var settingsSize: SettingsViewSize { .Small }
    public override func settingsView() -> AnyView {
        performOnMainSync { AnyView(MPSDetectionSettingsView(strategyModel: strategySettingsModel, model: settingsModel)) }
    }
    /// Nil until a settings view asks for it.
    private var settingsModelStorage: MPSNodeSettingsModel<MPSDetectionSettings>?
    private var settingsModel: MPSNodeSettingsModel<MPSDetectionSettings> {
        performOnMainSync {
            if let model = settingsModelStorage { return model }
            let model = MPSNodeSettingsModel(node: self, settings: MPSDetectionSettings(strategy: strategyName, model: modelSettings))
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
            outputRegion?.send(nil)
            outputConfidence?.send(nil)
            outputRegions?.send([])
            outputConfidences?.send([])
            outputCount.send(0)
            return
        }
        let regionPort = outputRegion
        let regionsPort = outputRegions
        let confidencePort = outputConfidence
        let confidencesPort = outputConfidences
        let countPort = outputCount
        try inference.infer(image: image, scoreThreshold: inputDetectionConfidence.value ?? 0.4,
                            maxDetections: inputMaxDetections?.value ?? 1,
                            renderer: renderer, commandBuffer: commandBuffer) { result in
            guard case let .detections(detections) = result else { return }
            func region(_ detection: RTMDetDecoder.Detection) -> simd_float4 {
                let rect = detection.rect
                return simd_float4(Float(rect.origin.x), Float(rect.origin.y), Float(rect.width), Float(rect.height))
            }
            regionPort?.send(detections.first.map(region))
            confidencePort?.send(detections.first?.confidence)
            regionsPort?.send(ContiguousArray(detections.map(region)))
            confidencesPort?.send(ContiguousArray(detections.map(\.confidence)))
            countPort.send(detections.count)
        }
    }
}

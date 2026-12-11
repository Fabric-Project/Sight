import Fabric
import SwiftUI

/// The settings of an MPS model node with no other model choice: how the
/// model runs and when its results arrive. Model choices live in settings
/// rather than on ports so graph data cannot trigger a synchronous weight load
/// or graph compilation during frame execution.
public struct MPSModelSettings: NodeSettings
{
    public var precision: MPSModelPrecision
    public var computeUnits: MPSModelComputeUnits
    public var inferenceTiming: MPSInferenceTiming

    public static let defaults = MPSModelSettings(precision: .highQuality, computeUnits: .gpuAndNeuralEngine, inferenceTiming: .synchronous)

    public init(precision: MPSModelPrecision, computeUnits: MPSModelComputeUnits, inferenceTiming: MPSInferenceTiming)
    {
        self.precision = precision
        self.computeUnits = computeUnits
        self.inferenceTiming = inferenceTiming
    }

    var execution: MPSModelExecution
    {
        MPSModelExecution(precision: self.precision, computeUnits: self.computeUnits)
    }
}

/// The settings of a Single/Multi detection node with no other model choice:
/// the mode, as the strategy, and how the model runs.
public struct MPSDetectionSettings: StrategySettings
{
    public var strategy: String
    public var precision: MPSModelPrecision
    public var computeUnits: MPSModelComputeUnits
    public var inferenceTiming: MPSInferenceTiming

    public init(strategy: String, model: MPSModelSettings)
    {
        self.strategy = strategy
        self.precision = model.precision
        self.computeUnits = model.computeUnits
        self.inferenceTiming = model.inferenceTiming
    }

    public var model: MPSModelSettings
    {
        MPSModelSettings(precision: self.precision, computeUnits: self.computeUnits, inferenceTiming: self.inferenceTiming)
    }
}

/// A settings view's copy of its node's settings value. A change writes
/// through `setSettings(_:)`; the node refreshes the copy from `apply(_:)`
/// through `performOnMainAsync`, so the view follows undo and procedural
/// changes, and snaps back from a change the node could not apply.
@MainActor
@Observable final class MPSNodeSettingsModel<Value: NodeSettings>
{
    var settings: Value
    {
        didSet
        {
            guard let node, (node.settings as? Value) != settings else { return }
            node.setSettings(settings)
        }
    }
    private weak var node: Node?

    init(node: Node, settings: Value)
    {
        self.node = node
        self.settings = settings
    }

    func refreshFromNode()
    {
        guard let current = node?.settings as? Value, current != settings else { return }
        settings = current
    }
}

/// The precision, compute and, for a node that reads results back,
/// inference pickers every MPS model node shows.
struct MPSModelExecutionPickers: View
{
    let precision: Binding<MPSModelPrecision>
    let computeUnits: Binding<MPSModelComputeUnits>
    let inferenceTiming: Binding<MPSInferenceTiming>?

    var body: some View
    {
        Picker("Precision", selection: self.precision)
        {
            ForEach(MPSModelPrecision.allCases, id: \.self) { Text($0.label).tag($0) }
        }
        Picker("Compute", selection: self.computeUnits)
        {
            ForEach(MPSModelComputeUnits.allCases, id: \.self) { Text($0.label).tag($0) }
        }
        if let inferenceTiming
        {
            Picker("Inference", selection: inferenceTiming)
            {
                ForEach(MPSInferenceTiming.allCases, id: \.self) { Text($0.label).tag($0) }
            }
        }
    }
}

/// The settings view of a Single/Multi detection node with no other model choice.
struct MPSDetectionSettingsView: View
{
    let strategyModel: StrategyNode.SettingsModel
    @Bindable var model: MPSNodeSettingsModel<MPSDetectionSettings>

    var body: some View
    {
        Form
        {
            StrategyPickerView(model: self.strategyModel)
            MPSModelExecutionPickers(precision: self.$model.settings.precision,
                                     computeUnits: self.$model.settings.computeUnits,
                                     inferenceTiming: self.$model.settings.inferenceTiming)
        }
        .padding()
    }
}

/// The settings view of a node whose only settings are how its model runs.
struct MPSModelSettingsView: View
{
    @Bindable var model: MPSNodeSettingsModel<MPSModelSettings>

    var body: some View
    {
        Form
        {
            MPSModelExecutionPickers(precision: self.$model.settings.precision,
                                     computeUnits: self.$model.settings.computeUnits,
                                     inferenceTiming: self.$model.settings.inferenceTiming)
        }
        .padding()
    }
}

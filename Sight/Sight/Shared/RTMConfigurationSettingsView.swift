import Fabric
import SwiftUI

/// Shared MPS placement and inference settings for the RTM nodes.
struct RTMConfigurationSettingsView: View {
    let modelName: String
    @Bindable var model: MPSNodeSettingsModel<MPSModelSettings>

    var body: some View {
        Form {
            LabeledContent("Model", value: modelName)
            MPSModelExecutionPickers(precision: $model.settings.precision,
                                     computeUnits: $model.settings.computeUnits,
                                     inferenceTiming: $model.settings.inferenceTiming)
        }
        .padding()
    }
}

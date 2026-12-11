import Fabric
import MPSRTMPose

/// Model choices are settings, never runtime ports. Precision changes rebuild the network once, outside inference.
extension MPSModelSettings {
    var graphPrecision: RTMGraphPrecision {
        switch precision {
        case .highQuality: .float32
        case .balanced: .mixedFloat16
        case .fast: .float16
        }
    }

    var graphComputeUnits: RTMGraphComputeUnits {
        computeUnits == .gpuOnly ? .gpuOnly : .gpuAndNeuralEngine
    }

    func usesSameModel(as other: Self) -> Bool {
        precision == other.precision && computeUnits == other.computeUnits
    }
}

import Fabric

/// When an MPS model node's results arrive, one Setting shared by the MPS
/// nodes that read numbers back from the GPU. The raw values are the
/// serialized form.
public enum MPSInferenceTiming: String, Codable, CaseIterable, Sendable
{
    /// Inference is encoded onto Fabric's frame command buffer and results are
    /// consumed on a later execution after the GPU finishes. Never waits.
    case asynchronous
    /// Inference runs in graph order on Fabric's frame command buffer. The execution
    /// owner submits the current segment and waits, then continues the same logical frame.
    /// The default for every MPS node.
    case synchronous

    public var label: String
    {
        switch self
        {
        case .asynchronous: "Asynchronous"
        case .synchronous: "Synchronous"
        }
    }

    public var resultDeliveryMode: GPUResultDeliveryMode {
        self == .synchronous ? .sameFrame : .nextFrame
    }

    static var labels: [String] { Self.allCases.map(\.label) }

    init?(label: String)
    {
        guard let match = Self.allCases.first(where: { $0.label == label }) else { return nil }
        self = match
    }
}

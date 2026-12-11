import Fabric
import Satin

/// The same user control and request-time validation for every MediaPipe detector.
enum MediaPipeDetectionConfidence {
    static func makePort() -> ParameterPort<Float> {
        ParameterPort(parameter: FloatParameter("Detection Confidence", 0.5, 0.0, 1.0, .slider,
            "Minimum confidence for a detection. Lower values admit weaker detections, including more false positives. Applies when running the detector, not when passing through a tracked region."))
    }

    static func value(from port: ParameterPort<Float>) -> Float {
        let requested = port.value ?? 0.5
        return requested.isFinite ? min(max(requested, 0), 1) : 0.5
    }
}

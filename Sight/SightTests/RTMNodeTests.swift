import Fabric
import MPSRTMPose
import Foundation
import Satin
import Testing

@Suite("RTM node contracts")
struct RTMNodeTests {
    @Test("MPS placement and inference choices survive serialization without changing ports", arguments: ["body", "face", "wholeBody"])
    func landmarkSettingsRoundTrip(family: String) throws {
        let harness = try #require(GraphExecutionTestHarness())
        let settings = MPSModelSettings(precision: .highQuality, computeUnits: .gpuOnly,
                                        inferenceTiming: .asynchronous)
        let node: RTMPoseLandmarkNode
        let expected: RTMPoseGraphModel
        switch family {
        case "face":
            node = RTMPoseFaceLandmarkNode(context: harness.context, settings: settings)
            expected = .faceTiny
        case "wholeBody":
            node = RTMPoseWholeBodyLandmarkNode(context: harness.context, settings: settings)
            expected = .wholeBodyMedium
        default:
            node = RTMPoseBodyLandmarkNode(context: harness.context, settings: settings)
            expected = .bodyTiny
        }
        #expect(type(of: node).landmarkModel == expected)
        let data = try JSONEncoder().encode(node)
        let decoder = JSONDecoder()
        decoder.context = DecoderContext(documentContext: harness.context)
        let restored = try decoder.decode(type(of: node), from: data)
        #expect(restored.modelSettings == settings)
        #expect(type(of: restored).landmarkModel == expected)
        #expect(restored.outputLandmarks.id == node.outputLandmarks.id)
        #expect(restored.outputConfidence.id == node.outputConfidence.id)
        restored.setSettings(MPSModelSettings(precision: .highQuality, computeUnits: .gpuAndNeuralEngine,
                                              inferenceTiming: .asynchronous))
        #expect(restored.outputLandmarks.id == node.outputLandmarks.id)
    }

    @Test("Detector mode changes only its registered dynamic surface", arguments: [RTMDetectionMode.single, .multi])
    func detectorModes(mode: RTMDetectionMode) throws {
        let harness = try #require(GraphExecutionTestHarness())
        let node = RTMDetPersonDetectionNode(context: harness.context,
            settings: MPSDetectionSettings(strategy: mode.rawValue, model: .defaults))
        #expect(node.inputDetectionConfidence.value == 0.4)
        #expect((node.outputRegion != nil) == (mode == .single))
        #expect((node.outputRegions != nil) == (mode == .multi))
        #expect((node.inputMaxDetections != nil) == (mode == .multi))
        let parameter = try #require(node.inputDetectionConfidence.parameter as? FloatParameter)
        parameter.value = 0.2
        #expect(node.inputDetectionConfidence.value == 0.2)
        let data = try JSONEncoder().encode(node)
        let decoder = JSONDecoder()
        decoder.context = DecoderContext(documentContext: harness.context)
        let restored = try decoder.decode(RTMDetPersonDetectionNode.self, from: data)
        #expect(restored.inputDetectionConfidence.value == 0.2)
        #expect(restored.outputRegions?.id == node.outputRegions?.id)
        #expect(restored.outputRegion?.id == node.outputRegion?.id)
    }
}

private final class RTMRequestProbe {}

extension RTMNodeTests {
    @Test("Invocation storage is reused only after the last reader releases it")
    func requestPoolOwnership() throws {
        let pool = RTMRequestPool { RTMRequestProbe() }
        var first: RTMRequestProbe? = try pool.acquire()
        let identity = ObjectIdentifier(try #require(first))
        let pending = try pool.acquire()
        #expect(ObjectIdentifier(pending) != identity)
        first = nil
        let reused = try pool.acquire()
        #expect(ObjectIdentifier(reused) == identity)
        withExtendedLifetime(pending) {}
    }

    @Test("Inference timing does not rebuild the prepared network")
    func timingIsNotModelConfiguration() {
        let synchronous = MPSModelSettings.defaults
        var asynchronous = synchronous
        asynchronous.inferenceTiming = .asynchronous
        #expect(synchronous.usesSameModel(as: asynchronous))
        asynchronous.computeUnits = .gpuOnly
        #expect(!synchronous.usesSameModel(as: asynchronous))
    }
}


extension RTMNodeTests {
    @Test("Precision is model configuration and survives encoding")
    func precisionIsModelConfiguration() throws {
        let settings = MPSModelSettings.defaults
        var changed = settings
        changed.precision = .balanced
        #expect(!settings.usesSameModel(as: changed))
        #expect(try JSONDecoder().decode(MPSModelSettings.self,
            from: JSONEncoder().encode(changed)) == changed)
    }
}

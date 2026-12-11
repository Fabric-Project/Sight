import Foundation
import MPSMediaPipe
import simd

/// A detector result stays paired through association and ordering.
struct MediaPipeSubjectDetection {
    var region: simd_float4
    var rotation: Float
    let score: Float
    let keypoints: [simd_float2]
    var subjectID: Int = -1
}

/// Execution-owner state, local to one node. Geometric association is continuity, not recognition.
/// Idle subjects retain identity briefly, but never generate a detection or an output on their own.
/// Crop inputs are authoritative: association and smoothing never replace a caller's Region/Rotation.
final class MediaPipeSubjectTracker {
    struct Crop {
        let region: simd_float4
        let rotation: Float
    }

    final class Subject {
        let id: Int
        let explicitID: Int?
        let debugLabel: String
        var active = true
        var inputCrop: Crop
        var imageSize: simd_float2
        var lastFrame: Int
        var lastTimestamp: TimeInterval
        var imageIdentity: ObjectIdentifier
        var completedSerial: UInt64 = 0
        private var storedImageFilter: MediaPipeLandmarksSmoothingFilter?
        private var storedWorldFilter: MediaPipeLandmarksSmoothingFilter?

        var imageFilter: MediaPipeLandmarksSmoothingFilter {
            if let storedImageFilter { return storedImageFilter }
            let filter = MediaPipeLandmarksSmoothingFilter(debugLabel: debugLabel)
            storedImageFilter = filter
            return filter
        }

        var worldFilter: MediaPipeLandmarksSmoothingFilter {
            if let storedWorldFilter { return storedWorldFilter }
            let filter = MediaPipeLandmarksSmoothingFilter(
                minCutoff: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingMinCutoff,
                beta: MediaPipeLandmarkSceneSpace.worldLandmarksSmoothingBeta)
            storedWorldFilter = filter
            return filter
        }

        init(id: Int, explicitID: Int?, crop: Crop, imageSize: simd_float2,
             frame: Int, timestamp: TimeInterval, imageIdentity: ObjectIdentifier, debugLabel: String) {
            self.id = id
            self.explicitID = explicitID
            self.inputCrop = crop
            self.imageSize = imageSize
            self.lastFrame = frame
            self.lastTimestamp = timestamp
            self.imageIdentity = imageIdentity
            self.debugLabel = debugLabel
        }

        func resetFilters() {
            storedImageFilter?.reset()
            storedWorldFilter?.reset()
        }
    }

    /// Immutable per-invocation input; a later iteration cannot change an earlier crop.
    struct Request {
        let subject: Subject
        let crop: Crop
        let serial: UInt64
        let frame: Int
        let timestamp: TimeInterval

        var id: Int { subject.id }

        /// Called on the graph owner, before decoding publishes or updates this subject's filters.
        func beginCompletion() -> Bool {
            guard subject.active, serial > subject.completedSerial else { return false }
            subject.completedSerial = serial
            return true
        }

    }

    private let debugLabel: String
    private var subjects: [Subject] = []
    private var nextID = 0
    private var nextSerial: UInt64 = 0
    private static let idleFrameLimit = 30
    private static let idleTimeLimit: TimeInterval = 0.75

    init(debugLabel: String) { self.debugLabel = debugLabel }

    func reset() {
        for subject in subjects { subject.active = false }
        subjects.removeAll(keepingCapacity: true)
        // IDs and request serials never alias requests still retained by a submitted command buffer.
    }

    func request(region: simd_float4, rotation: Float, imageSize: simd_float2,
                 imageIdentity: ObjectIdentifier, frame: Int, timestamp: TimeInterval,
                 explicitID: Int? = nil) -> Request {
        subjects.removeAll { subject in
            let expired = frame < subject.lastFrame
                || frame - subject.lastFrame > Self.idleFrameLimit
                || timestamp - subject.lastTimestamp > Self.idleTimeLimit
                || subject.imageSize != imageSize
            if expired { subject.active = false }
            return expired
        }

        let inputCrop = Crop(region: region, rotation: rotation)
        var match: Subject?
        var bestCost = Float.greatestFiniteMagnitude
        for subject in subjects {
            if let explicitID {
                if subject.explicitID == explicitID { match = subject; break }
                continue
            }
            guard subject.explicitID == nil else { continue }
            if subject.lastFrame == frame {
                // Repeated draws of precisely the same input may share identity. Distinct
                // subjects in the same image cannot claim a subject already reserved this frame.
                if subject.imageIdentity == imageIdentity,
                   subject.inputCrop.region == region,
                   subject.inputCrop.rotation == rotation {
                    match = subject
                    break
                }
                continue
            }
            guard let cost = Self.matchingCost(subject.inputCrop.region, region), cost < bestCost else { continue }
            match = subject
            bestCost = cost
        }

        let subject: Subject
        if let match { subject = match }
        else {
            let id = explicitID ?? nextID
            if explicitID == nil { nextID += 1 }
            subject = Subject(id: id, explicitID: explicitID, crop: inputCrop, imageSize: imageSize,
                              frame: frame, timestamp: timestamp, imageIdentity: imageIdentity, debugLabel: debugLabel)
            subjects.append(subject)
        }

        // A large jump, including a reused explicit ID after a cut, resets smoothing history.
        if Self.matchingCost(subject.inputCrop.region, region) == nil { subject.resetFilters() }
        subject.inputCrop = inputCrop
        subject.lastFrame = frame
        subject.lastTimestamp = timestamp
        subject.imageIdentity = imageIdentity

        nextSerial &+= 1
        return Request(subject: subject, crop: inputCrop, serial: nextSerial, frame: frame,
                       timestamp: timestamp)
    }

    private static func valid(region: simd_float4, rotation: Float) -> Bool {
        region.x.isFinite && region.y.isFinite && region.z.isFinite && region.w.isFinite
            && region.z > 0 && region.w > 0 && rotation.isFinite
    }

    private static func matchingCost(_ previous: simd_float4, _ current: simd_float4) -> Float? {
        guard valid(region: previous, rotation: 0), valid(region: current, rotation: 0) else { return nil }
        let previousSize = simd_float2(previous.z, previous.w)
        let currentSize = simd_float2(current.z, current.w)
        let ratio = simd_max(previousSize / currentSize, currentSize / previousSize)
        guard ratio.x < 2.5, ratio.y < 2.5 else { return nil }
        let previousCenter = simd_float2(previous.x, previous.y) + previousSize / 2
        let currentCenter = simd_float2(current.x, current.y) + currentSize / 2
        let distance = simd_length((previousCenter - currentCenter) / ((previousSize + currentSize) / 2))
        guard distance < 0.65 else { return nil }
        return distance + 0.15 * (log(ratio.x) + log(ratio.y))
    }
}

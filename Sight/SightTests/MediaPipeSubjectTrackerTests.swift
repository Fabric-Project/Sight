import Foundation
import Testing
import simd

@Suite("MediaPipe subject continuity")
struct MediaPipeSubjectTrackerTests {
    private func request(_ tracker: MediaPipeSubjectTracker, _ region: simd_float4,
                         frame: Int, image: NSObject, explicitID: Int? = nil) -> MediaPipeSubjectTracker.Request {
        tracker.request(region: region, rotation: 0, imageSize: simd_float2(1920, 1080),
                        imageIdentity: ObjectIdentifier(image), frame: frame,
                        timestamp: Double(frame) / 60, explicitID: explicitID)
    }

    @Test("Detection order changes do not exchange spatially distinct subjects")
    func reorderedSubjects() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let left = simd_float4(0.05, 0.2, 0.3, 0.6)
        let right = simd_float4(0.6, 0.2, 0.3, 0.6)
        let firstLeft = request(tracker, left, frame: 1, image: image)
        let firstRight = request(tracker, right, frame: 1, image: image)
        let nextRight = request(tracker, right, frame: 2, image: image)
        let nextLeft = request(tracker, left, frame: 2, image: image)
        #expect(nextLeft.id == firstLeft.id)
        #expect(nextRight.id == firstRight.id)
        #expect(nextLeft.subject.imageFilter !== nextRight.subject.imageFilter)
        #expect(nextLeft.subject.worldFilter !== nextRight.subject.worldFilter)
    }

    @Test("Repeated static-image requests always use the supplied region and rotation")
    func staticInputCropIsAuthoritative() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let region = simd_float4(0.2, 0.1, 0.4, 0.7)
        let first = request(tracker, region, frame: 1, image: image)
        for frame in 2...100 {
            let next = request(tracker, region, frame: frame, image: image)
            #expect(next.id == first.id)
            #expect(next.crop.region == region)
            #expect(next.crop.rotation == 0)
            #expect(next.beginCompletion())
        }
    }

    @Test("A late completion and a reset cannot overwrite newer subject state")
    func staleCompletion() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let region = simd_float4(0.2, 0.1, 0.4, 0.7)
        let older = request(tracker, region, frame: 1, image: image)
        let newer = request(tracker, region, frame: 2, image: image)
        #expect(newer.beginCompletion())
        #expect(!older.beginCompletion())
        tracker.reset()
        #expect(!newer.beginCompletion())
        let replacement = request(tracker, region, frame: 3, image: image)
        #expect(replacement.id != newer.id)
    }

    @Test("Brief absence preserves identity; expired subjects get a fresh identity")
    func absence() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let region = simd_float4(0.2, 0.1, 0.4, 0.7)
        let first = request(tracker, region, frame: 1, image: image)
        let returned = request(tracker, region, frame: 10, image: image)
        #expect(returned.id == first.id)
        let expired = request(tracker, region, frame: 50, image: image)
        #expect(expired.id != first.id)
        #expect(!first.subject.active)
    }

    @Test("Explicit IDs keep overlapping subjects separate")
    func explicitIdentity() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let region = simd_float4(0.2, 0.1, 0.4, 0.7)
        let first = request(tracker, region, frame: 1, image: image, explicitID: 10)
        let second = request(tracker, region, frame: 1, image: image, explicitID: 11)
        #expect(first.id == 10)
        #expect(second.id == 11)
        #expect(first.subject !== second.subject)
        #expect(request(tracker, region, frame: 2, image: image, explicitID: 11).subject === second.subject)
    }
    @Test("A nearby second subject cannot reuse the first subject in the same frame")
    func sameFrameReservation() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let first = request(tracker, simd_float4(0.2, 0.1, 0.4, 0.7), frame: 1, image: image)
        let second = request(tracker, simd_float4(0.21, 0.1, 0.4, 0.7), frame: 1, image: image)
        #expect(first.subject !== second.subject)
    }

    @Test("A new input crop is honored without changing a previously recorded crop")
    func inputCropSnapshot() {
        let tracker = MediaPipeSubjectTracker(debugLabel: "Test")
        let image = NSObject()
        let original = simd_float4(0.2, 0.1, 0.4, 0.7)
        let changed = simd_float4(0.21, 0.11, 0.42, 0.72)
        let first = request(tracker, original, frame: 1, image: image)
        let next = tracker.request(region: changed, rotation: 0.2,
            imageSize: simd_float2(1920, 1080), imageIdentity: ObjectIdentifier(image),
            frame: 2, timestamp: 2.0 / 60)
        #expect(first.id == next.id)
        #expect(first.crop.region == original)
        #expect(first.crop.rotation == 0)
        #expect(next.crop.region == changed)
        #expect(next.crop.rotation == 0.2)
    }
}

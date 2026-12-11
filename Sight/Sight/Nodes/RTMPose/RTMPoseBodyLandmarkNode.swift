import MPSRTMPose

public final class RTMPoseBodyLandmarkNode: RTMPoseLandmarkNode {
    public override class var name: String { "RTMPose Body Landmarks" }
    public override class var landmarkModel: RTMPoseGraphModel { .bodyTiny }
    public override class var modelName: String { "Body Tiny" }
    public override class var landmarkSchemaDescription: String {
        "COCO-17 order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles. Fabric image units."
    }
}

import MPSRTMPose

public final class RTMPoseWholeBodyLandmarkNode: RTMPoseLandmarkNode {
    public override class var name: String { "RTMPose Whole Body Landmarks" }
    public override class var landmarkModel: RTMPoseGraphModel { .wholeBodyMedium }
    public override class var modelName: String { "Whole Body Medium" }
    public override class var landmarkSchemaDescription: String {
        "COCO WholeBody-133: body 0–16, feet 17–22, face 23–90, left hand 91–111, right hand 112–132. Fabric image units."
    }
}

import MPSRTMPose

public final class RTMPoseFaceLandmarkNode: RTMPoseLandmarkNode {
    public override class var name: String { "RTMPose Face Landmarks" }
    public override class var landmarkModel: RTMPoseGraphModel { .faceTiny }
    public override class var modelName: String { "Face Tiny" }
    public override class var landmarkSchemaDescription: String {
        "106 face landmarks in the checkpoint’s Face6 order, in Fabric image units. This differs from MediaPipe’s topology."
    }
}

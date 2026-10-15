//
//  SightPlugin.swift
//  Sight
//

import Fabric
import Foundation

public final class SightPlugin: NSObject, FabricPlugin
{
    public static func additionalNodeClasses() -> [Node.Type]
    {
        [
            MediaPipeHandDetectionNode.self,
            MediaPipeHandLandmarkNode.self,
            MediaPipeFaceDetectionNode.self,
            MediaPipeFaceLandmarkNode.self,
            MediaPipePoseDetectionNode.self,
            MediaPipePoseLandmarkNode.self,
            MediaPipeSelfieSegmentationNode.self,
            TAPIRPointTrackingNode.self,
            EfficientTAMTrackerNode.self,
            ZipDepthNode.self,
            DepthCalibrationNode.self,
            MPSGuidedFilterNode.self,
        ]
    }
}

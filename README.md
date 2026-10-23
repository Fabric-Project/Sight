# Sight

Computer vision plugin for Fabric. Sight runs on-device vision models on Metal Performance Shaders: MediaPipe face, hand and pose detection and landmarks, selfie segmentation, depth, and point and object tracking.

## Nodes

- MediaPipe Hand Detection and Hand Landmark
- MediaPipe Face Detection and Face Landmark. Face Landmark also exposes Geometry and Transform outputs, enabled in its settings, fitted to the canonical face model.
- MediaPipe Pose Detection and Pose Landmark: BlazePose, 33 keypoints
- MediaPipe Selfie Segmentation: person-vs-background mask, General and Landscape variants
- TAPIR Point Tracking
- EfficientTAM Tracker: video object tracking from a point prompt; forward-only, single object
- Zip Depth: monocular relative depth
- Depth Calibration: relative depth to reverse-Z scene depth
- Guided Filter: edge-aware mask refinement with `MPSImageGuidedFilter`

## Workspace layout

```text
Fabric/
MPS-MediaPipe/
MPS-ZipDepth/
MPS-EfficientTAM/
MPS-TAPNextPlusPlus/
Sight/
  Sight/
    Sight.xcodeproj   the plugin target, its tests, and the install target
    Sight/            node sources, SightPlugin.swift, Info.plist
    Compute/          Metal shaders, copied as a folder into the bundle's Resources
    SightTests/       tests
```

The project references `../../Fabric` and the four `MPS-*` packages by sibling path. Each `MPS-*` package bundles its own model weights as resources, and they use Git LFS: run `git lfs install` before cloning them.

Satin comes in through Fabric's dynamic framework. Don't add it as a direct dependency.

Nodes load their shaders with `Bundle(for: <NodeClass>.self)`, from `Compute/` in the plugin's Resources. `SightTests` compiles the same `Sight/` sources and copies `Compute/` itself, so the same lookups resolve inside the test bundle.

## Build and install

1. Open `Sight/Sight.xcodeproj`.
2. Build **Sight** to produce `Sight.fabricplugin`.
3. Build **Install Sight** to also copy it into `~/Library/Application Support/Fabric/Plugins/`.

The bundle must be signed by the same team as the Fabric host (`SHG3AW6YV7`). Fabric Editor runs with the hardened runtime and library validation, so it won't load a bundle signed by any other team.

The weights ship inside the bundle as the packages' resource bundles in `Contents/Resources/`, about 520 MB in total. Xcode's generated resource lookup falls back to the build folder, so a missing resource bundle still works on the machine that built it. Check a build after moving DerivedData away, or on another Mac.

Sight is macOS only: Fabric loads plugin bundles from Application Support on macOS only.

## Test

Run the **Sight** scheme's tests in Xcode, or:

```sh
xcodebuild test -project Sight/Sight.xcodeproj -scheme Sight -destination 'platform=macOS'
```

## Command buffers

Fabric hands every node an `MPSCommandBuffer`, wrapped once by the renderer. Nodes encode MPSGraph work on it, and never re-wrap or commit it. See [MLArchitecture.md](MLArchitecture.md) for the rules every MPS package and node follows.

## Frame-contract branch

`feature/frame-contract-correctness` uses the sibling Fabric checkout on the matching branch, including Fabric's Satin submodule. These are local Swift package references, not independent plugin submodule pins. Use the matching branches of MPS-MediaPipe, MPS-EfficientTAM and MPS-ZipDepth as well; their caller-owned encoding paths no longer impose per-model invocation limits.

Nodes encode preprocessing, models and readback in graph order on the supplied frame buffer. Explicit synchronous inference uses the renderer's continuation/readback boundary. Async inference registers `try commandBuffer.addCompletion { output.send(result) }` through the shared timing adapter. Fabric decodes on the execution owner and publishes at the next matching node/iteration execution; Metal callbacks never mutate ports or node state. Saved timing values remain `synchronous` / `asynchronous`.

Iterator preserves that setting. Each deferred invocation owns its crop, numerical output/readback and captured configuration. Nested iterations restore independent outputs; nil inputs do not cancel other iterations. Landmark smoothing is bypassed across iterated subjects. Trackers remain stateful ordered sequences, not automatically independent tracking sessions for every iteration. Changing model/timing settings or stopping execution cancels old delivery. Logical frame admission is supplied by Fabric; standalone package run/submit APIs retain their own bounded admission.

Published face geometry is versioned when metric landmarks change, and absent detections clear previous points/geometry. Pose-mask projection stays on the GPU before the completion callback and travels with its matching landmarks. Depth Calibration fits coefficients on the GPU per invocation before remapping: no shared one-frame-delayed CPU coefficient cache and no readback wait.

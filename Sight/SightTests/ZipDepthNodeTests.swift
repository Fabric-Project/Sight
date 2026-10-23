import Testing
import Metal
@testable import Fabric

private func publish(_ port: Fabric.Port, in graph: Graph)
{
    port.published = true
    graph.rebuildPublishedParameterGroup()
}

private func requireValue<T>(_ value: T?, _ message: String) throws -> T
{
    guard let value else { throw GraphExecutionTestFailure(message) }
    return value
}

@Suite("Zip Depth")
struct ZipDepthNodeTests
{
    @Test("Zip Depth node produces a Float32 depth image at its native model resolution")
    func zipDepthNodeProducesDepthImage() throws
    {
        guard let harness = GraphExecutionTestHarness() else { return }

        let graph = Graph(context: harness.context)
        let node = ZipDepthNode(context: harness.context)
        node.inputImage.value = try harness.makeImage(
            width: 32,
            height: 32,
            pixelFormat: harness.context.colorPixelFormat
        )
        graph.addNode(node)
        publish(node.outputDepthImage, in: graph)

        let executionContext = harness.makeExecutionContext(time: 0, deltaTime: 0, frameNumber: 0)
        let graphRenderer = harness.graphRenderer(for: graph)
        try graphRenderer.startExecution()
        defer { try? graphRenderer.stopExecution() }
        try harness.render(graph: graph, executionInfo: executionContext, drawScene: false)

        // ZipDepthNode outputs at the fixed model resolution selected in Node
        // Settings and leaves upsampling to a downstream node. The default is 384x384.
        let outputImage = try requireValue(node.outputDepthImage.value, "Expected Zip Depth output image")
        #expect(outputImage.texture.width == 384)
        #expect(outputImage.texture.height == 384)
        #expect(outputImage.texture.pixelFormat == .r32Float)
    }
}

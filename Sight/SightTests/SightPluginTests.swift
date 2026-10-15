import Testing
import Fabric

@Suite("Sight plugin")
struct SightPluginTests
{
    @Test("Zip Depth node is one of the classes Sight registers")
    func zipDepthNodeIsRegistered()
    {
        #expect(SightPlugin.additionalNodeClasses().contains { $0 == ZipDepthNode.self })
    }

    @Test("Every Sight node registers under a unique name")
    func nodeNamesAreUnique()
    {
        let names = SightPlugin.additionalNodeClasses().map { $0.name }
        #expect(Set(names).count == names.count)
    }
}

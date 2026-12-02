@preconcurrency import ColorSync
import Testing
import PrismColorApple

@Test func localizedDescriptionComesFromColorSync() throws {
    let generic = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let description = try #require(generic.localizedDescription)
    #expect(!description.isEmpty)
}

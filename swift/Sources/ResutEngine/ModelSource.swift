import Foundation
import ResutContracts

// The daemon keeps a shared store lease while a private conversion is in use.
// Isolate private inputs as well, so external edits cannot invalidate a mapping.
package struct ModelFiles {
  package let catalog: Catalog
  package let converted: Bool
  package let isolate: (String) throws -> IsolatedFile
  package init() throws {
    let store = try ModelStore(root: nil, readOnly: true, operation: Operation())
    catalog = store.catalog
    if let entry = try store.privateEntry(Dir.root(store.root)),
      let name = try entry.slots().first(where: { $0.1 == .bf16 })?.0
    {
      let response = try store.run("inspect")
      guard let conversion = response.reply.manifest?.conversion else {
        throw Failure("missing BF16 manifest")
      }
      let runtime = try entry.child("original") == nil ? "runtime" : "original"
      converted = true
      isolate = { path in
        let config = path == "tokenizer/tokenizer.json"
        let relative = (config ? runtime : name) + "/" + path
        let hash =
          config
          ? store.catalog.assets.first { $0.path == path }?.sha256
          : conversion.files.first { $0.path == relative }?.sha256
        guard let hash else { throw Failure("missing asset") }
        let isolated = try IsolatedFile(entry.file(relative), path)
        guard try isolated.hash() == hash else { throw corrupt(path, "SHA-256 mismatch") }
        return isolated
      }
    } else {
      let snapshot = try store.shared()
      converted = false
      isolate = { try snapshot.isolate($0) }
    }
  }
}

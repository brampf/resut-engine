import Foundation
import ResutContracts

extension ModelProfile {
  package static func fluxThree(
    counter: @escaping @Sendable (Data) throws -> Counter,
    _ factory: @escaping @Sendable (ModelFiles) throws -> any Generator
  ) throws
    -> Self
  {
    let b = BundleSpec.fluxThree
    let catalog = try Catalog(b)
    // Keep the Rust 0.5.1 admission ceiling even with staged mappings.
    return Self(
      discovery: b.capability, cursor: b.pipeline, catalog: catalog,
      validate: { try EffectiveSettings.reference($0, b) },
      plan: { w, h, budget, source in
        let weights = source == .converted ? 17_192_561_420 : 17_192_461_452
        return try Plan.fit(weights, (13 << 30) + w * h * 3584, budget)
      }, make: factory,
      tokenizer: counter, worstPromptBytes: 8192 * (512 << 10), allocatorReserve: 384 << 20)
  }
}

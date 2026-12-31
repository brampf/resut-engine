import Foundation
import ResutContracts

extension ModelProfile {
  package static func fluxThree(counter: @escaping @Sendable (Data) throws -> Counter) throws
    -> Self
  {
    let b = BundleSpec.fluxThree
    let catalog = try Catalog(b)
    // Rust 0.5.1 ceiling until the mapped implementation is measured.
    return Self(
      discovery: b.capability, cursor: b.pipeline, catalog: catalog,
      validate: { request in
        _ = try EffectiveSettings.reference(request, b)
        throw StructuredError(.unavailable, "FLUX 3 inference is not qualified")
      },
      plan: { w, h, budget, source in
        let weights = source == .converted ? 17_192_561_420 : 17_192_461_452
        return try Plan.fit(weights, (13 << 30) + (384 << 20) + w * h * 3584, budget)
      }, make: { _ in throw Failure("FLUX 3 inference is not qualified") },
      tokenizer: counter, worstPromptBytes: 8192 * (512 << 10))
  }
}

import Foundation
import ResutContracts

package struct Tokenizer {
  private struct Config: Decodable {
    struct Added: Decodable {
      let content: String, id: Int64, single_word: Bool, lstrip: Bool, rstrip: Bool,
        normalized: Bool
    }
    struct Normalizer: Decodable { let type: String }
    struct Split: Decodable {
      let type: String, pattern: [String: String]?, behavior: String?, invert: Bool?,
        use_regex: Bool?, add_prefix_space: Bool?
    }
    struct Sequence: Decodable { let pretokenizers: [Split] }
    struct Model: Decodable {
      let vocab: [String: Int64], ranks: [UInt64: (Int, Int64)]
      enum Key: CodingKey { case vocab, merges }
      init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Key.self)
        let v = try c.decode([String: Int64].self, forKey: .vocab)
        vocab = v
        guard v.values.allSatisfy({ (0..<151936).contains($0) }) else {
          throw Failure("invalid vocabulary")
        }
        var pairs = try c.nestedUnkeyedContainer(forKey: .merges)
        // Decode one merge at a time. Each file uses either pairs or space-separated strings.
        var probe = pairs
        let nested = (try? probe.nestedUnkeyedContainer()) != nil
        var table = [UInt64: (Int, Int64)](minimumCapacity: pairs.count ?? 0)
        while !pairs.isAtEnd {
          let i = pairs.currentIndex
          let left, right: String
          if nested {
            var pair = try pairs.nestedUnkeyedContainer()
            left = try pair.decode(String.self)
            right = try pair.decode(String.self)
            guard pair.isAtEnd else { throw Failure("invalid merge") }
          } else {
            let pair = try pairs.decode(String.self).split(
              separator: " ", omittingEmptySubsequences: false)
            guard pair.count == 2 else { throw Failure("invalid merge") }
            left = String(pair[0])
            right = String(pair[1])
          }
          guard let a = v[left], let b = v[right], let id = v[left + right] else {
            throw Failure("invalid merge")
          }
          table[Tokenizer.pair(a, b)] = (i, id)
        }
        ranks = table
      }
    }
    let added_tokens: [Added], normalizer: Normalizer?, pre_tokenizer: Sequence, model: Model
  }
  let split: NSRegularExpression, special: NSRegularExpression
  let added: [String: Int64], ranks: [UInt64: (Int, Int64)], alphabet: [Int64], nfc: Bool
  package let pad: Int64
  static func pair(_ a: Int64, _ b: Int64) -> UInt64 { UInt64(a) << 32 | UInt64(b) }
  let thinking: Bool
  package let qwen: Bool
  package init(data: Data, thinking: Bool = false, qwen: Bool = false) throws {
    self.qwen = qwen
    self.thinking = thinking
    let c = try JSONDecoder().decode(Config.self, from: uniqueJSON(data))
    let parts = c.pre_tokenizer.pretokenizers
    guard parts.count == 2, parts[0].type == "Split", parts[0].behavior == "Isolated",
      parts[0].invert == false, let regex = parts[0].pattern?["Regex"],
      parts[1].type == "ByteLevel", parts[1].use_regex == false, parts[1].add_prefix_space == false,
      c.normalizer == nil || c.normalizer?.type == "NFC"
    else { throw Failure("unsupported tokenizer configuration") }
    nfc = c.normalizer != nil
    split = try NSRegularExpression(pattern: regex)
    var extras = [String: Int64]()
    for t in c.added_tokens {
      guard !t.single_word && !t.lstrip && !t.rstrip && !t.normalized, !t.content.isEmpty,
        (0..<151936).contains(t.id), extras.updateValue(t.id, forKey: t.content) == nil
      else { throw Failure("unsupported added token") }
    }
    guard let padding = extras["<|endoftext|>"] else { throw Failure("missing padding token") }
    pad = padding
    added = extras
    special = try NSRegularExpression(
      pattern: extras.keys.sorted { $0.utf8.count > $1.utf8.count }.map(
        NSRegularExpression.escapedPattern(for:)
      ).joined(separator: "|"))
    let v = c.model.vocab
    var next = 256
    alphabet = try (0...255).map { i in
      let visible = (33...126).contains(i) || (161...172).contains(i) || (174...255).contains(i)
      defer { if !visible { next += 1 } }
      guard let scalar = Unicode.Scalar(visible ? i : next), let id = v[String(scalar)] else {
        throw Failure("incomplete byte alphabet")
      }
      return id
    }
    ranks = c.model.ranks
  }
  package func bpe(_ word: String) -> [Int64] {
    var ids = word.utf8.map { alphabet[Int($0)] }
    while ids.count > 1 {
      var best = Int.max
      var key: UInt64 = 0
      var merged: Int64 = 0
      for i in 1..<ids.count {
        let k = Self.pair(ids[i - 1], ids[i])
        if let (rank, id) = ranks[k], rank < best {
          best = rank
          key = k
          merged = id
        }
      }
      if best == Int.max { break }
      var i = 0
      var result = [Int64]()
      while i < ids.count {
        if i + 1 < ids.count && Self.pair(ids[i], ids[i + 1]) == key {
          result.append(merged)
          i += 2
        } else {
          result.append(ids[i])
          i += 1
        }
      }
      ids = result
    }
    return ids
  }
  package static func count(_ prompt: String, data: Data, bundle: BundleSpec) throws -> PromptCount {
    let tokenizer = try Tokenizer(data: data, thinking: bundle == .z, qwen: bundle.qwen)
    // The space substituted for an empty Qwen caption during generation is not formatting.
    let fixed = tokenizer.render("", flux3: bundle.flux3).count
    let rendered = tokenizer.render(prompt, flux3: bundle.flux3).count
    return PromptCount(bundle, rendered: rendered, fixed: fixed)
  }

  package func render(_ prompt: String, flux3: Bool, limit: Int = .max) -> [Int64] {
    let rendered =
      ((qwen ? "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n" : "")
      + "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
      + (thinking || qwen || flux3 ? "" : "<think>\n\n</think>\n\n"))
      as NSString
    var ids = [Int64]()
    var start = 0
    func ordinary(_ range: NSRange) {
      let s = rendered.substring(with: range)
      let normalized = (nfc ? s.precomposedStringWithCanonicalMapping : s) as NSString
      // ICU ranges are UTF-16 offsets and can split an extended grapheme cluster.
      for match in split.matches(
        in: normalized as String, range: NSRange(location: 0, length: normalized.length))
      {
        if ids.count > limit { break }
        ids += bpe(normalized.substring(with: match.range))
      }
    }
    for m in special.matches(
      in: rendered as String, range: NSRange(location: 0, length: rendered.length))
    {
      if ids.count > limit { break }
      ordinary(NSRange(location: start, length: m.range.location - start))
      if let id = added[rendered.substring(with: m.range)] { ids.append(id) }
      start = NSMaxRange(m.range)
    }
    if ids.count <= limit { ordinary(NSRange(location: start, length: rendered.length - start)) }
    return ids
  }
}

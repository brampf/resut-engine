import CryptoKit
import Foundation
import ResutMetal

func digest(_ data: Data) -> String {
  SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
func bytes<T>(_ a: [T]) -> Data { a.withUnsafeBytes { Data($0) } }
func bf(_ f: Float) -> UInt16 {
  let x = f.bitPattern
  return UInt16(truncatingIfNeeded: (x &+ 0x7fff &+ ((x >> 16) & 1)) >> 16)
}
func wide(_ b: UInt16) -> Float { Float(bitPattern: UInt32(b) << 16) }
func rounded(_ f: Float) -> Float { wide(bf(f)) }

struct Geometry {
  let width: Int, height: Int
  var h: Int { height / 16 }
  var w: Int { width / 16 }
  var n: Int { h * w }
  init(_ width: Int, _ height: Int) throws {
    guard width > 0, height > 0, width % 16 == 0, height % 16 == 0,
      width <= Int(Int32.max) / height, width * height <= Int(Int32.max) / 256
    else { throw Failure("invalid image dimensions") }
    self.width = width
    self.height = height
  }
  var image: [Int64] { (0..<n).flatMap { [0, Int64($0 / w), Int64($0 % w), 0] } }
  var text: [Int64] { (0..<512).flatMap { [0, 0, 0, Int64($0)] } }
}
struct Schedule {
  let sigmas: [Float], times: [Float]
  init(_ g: Geometry, _ steps: Int, z: Bool = false, qwen: Bool = false) throws {
    if qwen {
      guard steps == 8 || steps == 40 else { throw Failure("invalid Qwen steps") }
      if steps == 8 {
        sigmas = [1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0]
      } else {
        let shift = Float(exp(0.5 + Double(g.n - 256) * 0.4 / 7936))
        let raw = (0..<40).map { i -> Float in
          let u = Float(1 - Double(i) / 40)
          return shift / (shift + (1 / u - 1))
        }
        let stretch = (1 - raw[39]) / 0.98
        sigmas = raw.map { 1 - (1 - $0) / stretch } + [0]
      }
      times = sigmas.dropLast().map { $0 * 1000 }
      return
    }
    if z {
      guard (2...50).contains(steps) else { throw Failure("invalid Z-Image schedule") }
      let values = (0..<steps).reversed().map { i -> Float in
        let s = Float(i) / Float(steps - 1)
        return 3 * s / (1 + 2 * s)
      }
      times = values.map { $0 * 1000 }
      sigmas = values + [0]
      return
    }
    guard (1...65535).contains(steps) else { throw Failure("invalid step count") }
    let n = Double(g.n)
    let a = 0.0000873809524 * n + 1.89833333
    let b = 0.00016927 * n + 0.45666666
    let shift = Float(exp(n <= 4300 ? a + (b - a) * (Double(steps) - 10) / 190 : b))
    var values = [Float]()
    for i in 0..<steps {
      let raw = 1 - Float(i) / Float(steps)
      values.append(shift / (shift + (1 / raw - 1)))
    }
    times = values.map { $0 * 1000 }
    sigmas = values + [0]
  }
  // P8 keeps the published count but skips the terminal equal-sigma interval.
  var evaluations: Int { times.count - (sigmas[times.count - 1] == sigmas[times.count] ? 1 : 0) }
  func qTime(_ i: Int) -> Float { times[i] / 1000 }
  func modelTime(_ i: Int) -> UInt16 { bf(rounded(times[i]) / 1000) }
}

struct Tokens {
  let ids: [Int64], mask: [Int64]
  var warnings: [String] = []
}
struct Tokenizer {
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
      let vocab: [String: Int64], merges: [[String]]
      enum Key: CodingKey { case vocab, merges }
      init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Key.self)
        vocab = try c.decode([String: Int64].self, forKey: .vocab)
        if let pairs = try? c.decode([[String]].self, forKey: .merges) {
          merges = pairs
        } else {
          merges = try c.decode([String].self, forKey: .merges).map { $0.components(separatedBy: " ") }
        }
      }
    }
    let added_tokens: [Added], normalizer: Normalizer?, pre_tokenizer: Sequence, model: Model
  }
  let split: NSRegularExpression, special: NSRegularExpression
  let added: [String: Int64], ranks: [UInt64: (Int, Int64)], alphabet: [Int64], pad: Int64,
    nfc: Bool
  static func pair(_ a: Int64, _ b: Int64) -> UInt64 { UInt64(a) << 32 | UInt64(b) }
  let thinking, qwen: Bool
  init(data: Data, thinking: Bool = false, qwen: Bool = false) throws {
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
    guard v.values.allSatisfy({ (0..<151936).contains($0) }) else {
      throw Failure("invalid vocabulary")
    }
    var next = 256
    alphabet = try (0...255).map { i in
      let visible = (33...126).contains(i) || (161...172).contains(i) || (174...255).contains(i)
      defer { if !visible { next += 1 } }
      guard let scalar = Unicode.Scalar(visible ? i : next), let id = v[String(scalar)] else {
        throw Failure("incomplete byte alphabet")
      }
      return id
    }
    var table = [UInt64: (Int, Int64)]()
    for (i, p) in c.model.merges.enumerated() {
      guard p.count == 2, let a = v[p[0]], let b = v[p[1]], let id = v[p[0] + p[1]] else {
        throw Failure("invalid merge")
      }
      table[Self.pair(a, b)] = (i, id)
    }
    ranks = table
  }
  func bpe(_ word: String) -> [Int64] {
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
  func encode(_ prompt: String, flux3: Bool = false) -> Tokens {
    // Stop only after seeing a token beyond the limit. An exact fit is not truncated.
    let limit = (qwen || flux3) ? Int.max : 512
    let prompt = qwen && prompt.isEmpty ? " " : prompt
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
    if qwen || flux3 { return Tokens(ids: ids, mask: Array(repeating: 1, count: ids.count)) }
    let valid = min(ids.count, limit)
    return Tokens(
      ids: Array(ids.prefix(limit)) + Array(repeating: pad, count: limit - valid),
      mask: (0..<limit).map { $0 < valid ? 1 : 0 },
      warnings: ids.count > limit
        ? ["prompt_truncated: This model reads only the first 512 tokens of a description. The rest was ignored."] : [])
  }
}

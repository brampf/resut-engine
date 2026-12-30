import Foundation

@main
struct Spike {
  static func main() {
    do {
      let args = Array(CommandLine.arguments.dropFirst())
      let options = try Options(args.filter { $0.hasPrefix("--") })
      let pos = args.filter { !$0.hasPrefix("--") }
      if pos == ["selftest"] {
        var testOptions = options
        testOptions.chunk = min(options.chunk, 48)
        let gpu = try GPU(testOptions)
        try selftest { name, design in
          if name == "mmap" || name == "pread" {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
              UUID().uuidString)
            let bytes = Data((0..<300013).map { UInt8(truncatingIfNeeded: $0) })
            try bytes.write(to: url, options: .withoutOverwriting)
            defer { try? FileManager.default.removeItem(at: url) }
            try load(gpu, name, url.path, expected: bytes.reduce(UInt64(0)) { $0 + UInt64($1) })
          } else {
            try bench(gpu, Shape(name, 0, small: true), small: true, design: design)
          }
        }
      } else if pos.count == 3 && pos[0] == "load" {
        try load(GPU(options), pos[1], pos[2])
      } else if pos.count == 2, let size = Int(pos[1]) {
        let s = try Shape(pos[0], size)
        try bench(GPU(options), s, small: false, design: options.attention)
      } else {
        throw Failure(
          "usage: spike selftest | up|down|attention|text|conv SIZE | load mmap|pread FILE [--attention=slab|online] [--encoder=serial|concurrent] [--tm=64 --tn=64 --sg=4 --cw=8 --ch=8 --chunk=256 --relax=0] [--library=FILE | --archive=FILE]"
        )
      }
    } catch {
      FileHandle.standardError.write(Data("spike: \(error)\n".utf8))
      exit(1)
    }
  }
}

func selftest(_ run: (String, Attention) throws -> Void) throws {
  var failures = [String]()
  for name in ["mmap", "pread", "up", "down", "conv", "text", "attention"] {
    let designs = ["text", "attention"].contains(name) ? Attention.allCases : [.slab]
    for design in designs {
      do { try autoreleasepool { try run(name, design) } } catch {
        let label = designs.count == 1 ? name : "\(name)/\(design.rawValue)"
        failures.append("\(label): \(error)")
      }
    }
  }
  if !failures.isEmpty { throw Failure(failures.joined(separator: "\n")) }
}

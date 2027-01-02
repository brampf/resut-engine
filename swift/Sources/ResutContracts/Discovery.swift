import CryptoKit
import Foundation

extension BuildIdentity {
  #if Diagnostics
    package static let buildVariant = BuildVariant.research
    static let builtFeatures: [Feature] = [.telemetry, .profiling, .diagnostics]
  #elseif Profiling
    package static let buildVariant = BuildVariant.observable
    static let builtFeatures: [Feature] = [.telemetry, .profiling]
  #elseif Telemetry
    package static let buildVariant = BuildVariant.standard
    static let builtFeatures: [Feature] = [.telemetry]
  #else
    package static let buildVariant = BuildVariant.minimal
    static let builtFeatures: [Feature] = []
  #endif
  package static func current() throws -> Self {
    guard let binary = Bundle.main.executableURL else { throw WireError("missing executable") }
    let file = binary.deletingLastPathComponent().appendingPathComponent("resut.build-info")
    let info = try String(contentsOf: file, encoding: .utf8).split(separator: "\n").map(String.init)
    guard info.count == 4 else { throw WireError("missing build identity") }
    let hash = try SHA256.hash(data: Data(contentsOf: binary)).map { String(format: "%02x", $0) }
      .joined()
    return Self(
      engine_version: "0.7.1", git_commit: info[0], dirty: info[1] == "dirty",
      target: "aarch64-apple-darwin", toolchain: info[2], cargo_lock_sha256: info[3],
      profile: "release",
      variant: buildVariant, features: builtFeatures, compiler_flags: [], binary_sha256: hash)
  }
}

extension DaemonStatus {
  package static func stopped() throws -> Self {
    try Self(state: .stopped, engine: .current(), waiting_jobs: 0, maintenance_locked: false)
  }
}

package struct BundleSpec: Sendable, Equatable {
  package let model, pin, pipeline, assets, scheduler: String
  package let minSteps, steps, guidance, conversion: Int
  package var maxSteps = 50
  package var fp32Weights: Set<String> = []
  package var fp32Arithmetic: Set<String> = ["scheduler", "pixels"]
  package var fp32Conditioning = false
  package var castComponent: String? = nil
  package var tokenizer = "tokenizer/tokenizer.json"
  package var extraRuntime: [String] = []
  package var localOnly = false
  package var flux3: Bool { scheduler == "flux3_flow_map" }
  package var importHelp: String {
    if flux3 {
      return
        "Review and accept the terms yourself at https://huggingface.co/\(model) and obtain revision \(pin). A complete authorized Hugging Face cache snapshot works directly. Check it with resut model download \(model) --offline --precision bf16 or use resut model import \(model) --revision \(pin) --directory PATH for loose files. "
        + license
    }
    if qwen {
      let intro =
        steps == 8
        ? "\(model) is the recommended Qwen model (8 fixed steps). The Engine requires 18 pinned files (32,451,624,677 bytes). "
        : "The Engine requires 27 pinned files from \(model) (33,131,616,761 bytes). The full download also includes assets/qr.png, which the Engine ignores. "
      let exclude = steps == 8 ? " --exclude 'assets/*'" : ""
      return intro + license
        + " Review the terms before use. If authorized, use the Hugging Face client.\nhf download \(model) --revision \(pin)\(exclude)\nThe Engine reads the cache directly. For local files use resut model import \(model) --revision \(pin) --directory PATH."
    }
    return license + ". For local files use resut model import " + model + " --revision " + pin
      + " --directory PATH."
  }
  package var license = "Apache-2.0"
  package var repository: String { "models--" + model.replacingOccurrences(of: "/", with: "--") }
  package static let klein = Self(
    model: GenerationRequest.klein, pin: GenerationRequest.pin, pipeline: "flux2-klein-4b",
    assets: "flux", scheduler: "flux2_euler", minSteps: 1, steps: 4, guidance: 1, conversion: 1,
    fp32Arithmetic: ["text_encoder", "scheduler", "pixels"])
  package static let z = Self(
    model: "Tongyi-MAI/Z-Image-Turbo", pin: "f332072aa78be7aecdf3ee76d5c247082da564a6",
    pipeline: "z-image-turbo", assets: "z-image", scheduler: "z_image_euler", minSteps: 2, steps: 9,
    guidance: 0, conversion: 2, castComponent: "transformer")
  package var fp32Text: Bool { fp32Arithmetic.contains("text_encoder") }
  package var qwen: Bool { scheduler == "qwen_image_euler" }
  package static func image(_ turbo: Bool) -> Self {
    let model = "Qwen/Qwen-Image-2.1" + (turbo ? "-Turbo" : "")
    let pin =
      turbo
      ? "fc13ba1986fcb905854dc8de2f52eee395f49b5b" : "d26bb61231c349cf6b7896fa83353113880e1ba3"
    let count = turbo ? 8 : 40
    let processor =
      turbo
      ? ["processor_config.json"]
      : [
        "added_tokens.json", "merges.txt", "preprocessor_config.json", "special_tokens_map.json",
        "video_preprocessor_config.json", "vocab.json",
      ]
    return Self(
      model: model, pin: pin, pipeline: String(model.dropFirst(5)).lowercased(),
      assets: turbo ? "qwen-image-turbo" : "qwen-image", scheduler: "qwen_image_euler",
      minSteps: count, steps: count, guidance: 0, conversion: 3, maxSteps: count,
      fp32Weights: turbo ? ["pixels"] : ["vae", "pixels"],
      fp32Arithmetic: ["text_encoder", "scheduler", "vae", "pixels"], fp32Conditioning: !turbo,
      tokenizer: "processor/tokenizer.json",
      extraRuntime: [
        "LICENSE", "README.md", "model_index.json", "processor/chat_template.jinja",
        "processor/tokenizer_config.json", "scheduler/scheduler_config.json",
        "text_encoder/config.json", "text_encoder/generation_config.json",
        "transformer/config.json", "vae/config.json",
      ] + processor.map { "processor/" + $0 }, localOnly: true,
      license:
        "Qwen Research License Agreement (Hangzhou Tongyi Laboratory Technology Co., Ltd.). Research and evaluation use only. https://huggingface.co/\(model)/blob/\(pin)/LICENSE"
    )
  }
  package static let fluxThree = Self(
    model: "black-forest-labs/flux-3-image-klein", pin: "3b767ff9b5261d71645e2ec49d87d298d955238d",
    pipeline: "flux3-image-klein", assets: "flux3", scheduler: "flux3_flow_map",
    minSteps: 16, steps: 16, guidance: 0, conversion: 3, maxSteps: 16,
    fp32Weights: ["scheduler", "vae", "pixels"],
    fp32Arithmetic: ["text_encoder", "denoiser", "scheduler", "vae", "pixels"],
    fp32Conditioning: true, tokenizer: "text_encoder/tokenizer.json",
    extraRuntime: [
      "config.json", "text_encoder/config.json", "text_encoder/tokenizer_config.json",
      "transformer/config.json", "vae/config.json", "LICENSE.md", "NOTICE.md", "README.md",
      "text_encoder/LICENSE", "text_encoder/README.md",
    ],
    localOnly: true,
    license: "FLUX Kommunity License v1.0 (Black Forest Labs, gated, local import only) "
      + "https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md "
      + "Limited non-commercial use. Commercial output generation only for qualifying users below "
      + "USD 5 million gross annualized revenue including affiliates, subject to section 2(e) "
      + "review/filtering and disclosure conditions. Text encoder and tokenizer under Apache-2.0. "
      + "Notice https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/NOTICE.md "
      + "Acceptable Use Policy https://bfl.ai/legal/usage-policy")
  package static let all = [klein, z, fluxThree, image(true), image(false)]
  package var capability: ModelCapability {
    let size = DimensionLimit(min: 256, max: 2560, multiple_of: qwen ? 32 : 16)
    return ModelCapability(
      model: model, revision: pin, state: .absent,
      tasks: [.text_to_image], profiles: [.reference], precision: [.bf16],
      schedulers: [scheduler],
      optimizations: [], width: size, height: size, steps: .init(min: minSteps, max: maxSteps),
      admissible_max_square: 0, cache_bytes: 0,
      guidance: qwen || flux3 ? nil : .init(min: Double(guidance), max: Double(guidance)),
      installed_precisions: [], license: qwen ? license : nil, max_image_area: 4_194_304,
      max_prompt_tokens: qwen ? 8205 : flux3 ? 8192 : nil,
      original_bytes: 0, partial_bytes: 0, store_bytes: 0)
  }
}
extension Capabilities {
  package static var klein: ModelCapability { BundleSpec.klein.capability }
  package static func offline() throws -> Self {
    return try Self(
      discovery_revision: 1, engine: .current(),
      interfaces: .init(cli: [1], ipc: [1], evidence_bundle: [1, 2], mcp_tools: []),
      models: BundleSpec.all.map(\.capability), limits: .defaults)
  }
}

extension IpcResponse {
  package static func hardware() throws -> Self {
    func name(_ key: String) throws -> String {
      var buffer = [CChar](repeating: 0, count: 128)
      var count = buffer.count
      guard sysctlbyname(key, &buffer, &count, nil, 0) == 0,
        let result = String(
          bytes: buffer.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, encoding: .utf8)
      else { throw WireError("cannot read " + key) }
      return result
    }
    let environment = try Environment(
      os: "macos", os_version: name("kern.osproductversion"),
      architecture: "aarch64", hardware: name("machdep.cpu.brand_string"),
      memory_bytes: Int(ProcessInfo.processInfo.physicalMemory))
    return Self(ipc_revision: 1, reply: .init(kind: .hardware, environment: environment))
  }
}

extension GenerationRequest {
  package static let klein = "black-forest-labs/FLUX.2-klein-4B"
  package static let pin = "e7b7dc27f91deacad38e78976d1f2b499d76a294"

  package static func read(_ path: String) throws -> Self {
    guard validPath(path) else {
      throw StructuredError(.invalid_input, "--request must be an absolute UTF-8 path")
    }
    func failure(_ code: Int32) -> StructuredError {
      StructuredError(
        code == ENOENT ? .not_found : .invalid_input,
        "cannot read request file: \(String(cString: strerror(code))) (os error \(code))")
    }
    let fd = open(path, O_RDONLY | O_CLOEXEC)
    guard fd >= 0 else { throw failure(errno) }
    defer { close(fd) }
    let limit = ProtocolLimits.defaults.request_bytes
    var data = Data(count: limit + 1)
    let used = try data.withUnsafeMutableBytes { raw in
      var count = 0
      while count < raw.count {
        let n = Darwin.read(fd, raw.baseAddress?.advanced(by: count), raw.count - count)
        if n == 0 { break }
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else { throw failure(errno) }
        count += n
      }
      return count
    }
    guard used <= limit else {
      throw StructuredError(.size_limit_exceeded, "request file exceeds 65536 bytes")
    }
    data.count = used
    do { return try Wire.decode(Self.self, data) } catch let error as WireError {
      throw StructuredError(
        error.description.hasPrefix("unknown field") ? .unsupported_field : .invalid_input,
        error.description)
    } catch let error as StructuredError { throw error }
    catch { throw StructuredError(.invalid_input, "invalid JSON request") }
  }
}

extension Command {
  package init(_ operation: Tag) { self.init(op: operation) }
}

extension Page {
  package init(_ size: Int, after cursor: String?) { self.init(limit: size, cursor: cursor) }
}

package func validPath(_ path: String) -> Bool {
  path.range(of: #"^/[^/\x00\r\n][^\x00\r\n]*\z"#, options: .regularExpression) != nil
    && path.unicodeScalars.count <= 1024
}

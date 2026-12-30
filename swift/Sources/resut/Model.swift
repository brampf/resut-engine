import Foundation
import ResutContracts
import ResutEngine

private func validID(_ s: String) -> Bool {
  s.count <= 256
    && s.range(
      of: #"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\z"#, options: .regularExpression)
      != nil
}
private func resolve(_ source: String) throws -> (BundleSpec, Bool) {
  let bad = StructuredError(
    .invalid_input, "expected owner/name or an https://huggingface.co model URL", field: "/source")
  let prefix = "https://huggingface.co/"
  let url = source.hasPrefix(prefix)
  var path = url ? String(source.dropFirst(prefix.count).prefix { $0 != "?" && $0 != "#" }) : source
  if url && path.hasSuffix("/") { path.removeLast() }
  let parts = path.components(separatedBy: "/")
  guard parts.count >= 2,
    parts.allSatisfy({
      $0 != "." && $0 != ".."
        && $0.range(of: #"^[A-Za-z0-9_.-]+\z"#, options: .regularExpression) != nil
    })
  else { throw bad }
  let model = parts.prefix(2).joined(separator: "/")
  guard validID(model),
    parts.count == 2
      || (url
        && ((parts.count == 4 && parts[2] == "tree")
          || (parts.count >= 5 && ["blob", "resolve"].contains(parts[2]))))
  else { throw bad }
  let defaulted = parts.count == 2 || parts[3] == "main"
  guard let bundle = BundleSpec.all.first(where: { $0.model == model && !$0.localOnly }),
    defaulted || parts[3] == bundle.pin
  else {
    var e = StructuredError(
      .unsupported_capability, "repository or revision is outside the pinned model catalog",
      field: "/source")
    e.context.supported_models = BundleSpec.all.filter { !$0.localOnly }.map {
      .init($0.model, $0.pin)
    }
    throw e
  }
  return (bundle, defaulted)
}

private func execute(_ words: [String], _ op: ResutEngine.Operation) throws -> ModelOutput {
  var args = words.makeIterator()
  guard let action = args.next() else { throw invalid("missing model operation") }
  let source = action == "list" ? "" : args.next()
  guard let source else { throw invalid("missing model or source") }
  let download = action == "download"
  let remove = action == "remove"
  let read = ["list", "inspect"].contains(action)
  var flags = [String: String]()
  var precisions = [DType]()
  var removal = Removal.all
  while let k = args.next() {
    let fresh = flags[k] == nil
    if fresh
      && (k == "--json" || (read && k == "--rehash")
        || (download && ["--plan", "--offline"].contains(k)))
    {
      flags[k] = ""
      continue
    }
    if fresh && k == "--events" {
      guard args.next() == "jsonl" else { throw invalid("--events requires jsonl") }
      flags[k] = "jsonl"
      continue
    }
    if remove && removal == .all && precisions.isEmpty && ["--originals", "--partial"].contains(k) {
      removal = k == "--originals" ? .originals : .partial
      continue
    }
    if k == "--precision" && (download || remove || action == "convert") {
      guard let arg = args.next() else { throw invalid("missing precision") }
      let type: DType
      if arg == "bf16" {
        type = .bf16
      } else if arg == "u8" || (remove && ["q8", "8-bit"].contains(arg)) {
        type = .u8
      } else if arg == "u4" || (remove && ["q4", "4-bit"].contains(arg)) {
        type = .u4
      } else {
        throw invalid(remove ? "precision must be bf16, u8 or u4" : "precision must be bf16")
      }
      guard removal == .all, !precisions.contains(type), download || precisions.isEmpty else {
        throw invalid("duplicate or conflicting precision or removal")
      }
      precisions.append(type)
      continue
    }
    guard
      k == "--store-root" || (k == "--revision" && !download && action != "list")
        || (action == "import" && k == "--directory")
        || (action == "list" && ["--limit", "--cursor"].contains(k))
    else { throw invalid("unknown, duplicate or misplaced option; see resut --help") }
    guard fresh else { throw invalid("duplicate option") }
    guard let value = args.next(), !value.hasPrefix("--") else {
      throw invalid("missing option value")
    }
    flags[k] = value
  }
  if flags["--json"] != nil && flags["--events"] != nil {
    throw invalid("--json and --events are mutually exclusive")
  }
  let plan = flags["--plan"] != nil
  let offline = flags["--offline"] != nil
  if plan && offline { throw invalid("--plan and --offline are mutually exclusive") }
  let live =
    read && flags["--events"] == nil && flags["--rehash"] == nil && flags["--store-root"] == nil
    ? try? Client.connect() : nil
  var defaulted = false
  var bundle = BundleSpec.klein
  if download {
    (bundle, defaulted) = try resolve(source)
  } else if action == "list" {
    guard let n = UInt64(flags["--limit"] ?? "25"), n > 0 else {
      throw invalid("--limit must be an integer from 1 to 100")
    }
    let cursor = flags["--cursor"]
    if let cursor,
      cursor.range(of: #"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\z"#, options: .regularExpression) == nil
    {
      throw invalid("invalid --cursor")
    }
    guard
      live != nil
        || (n <= 100 && (cursor == nil || BundleSpec.all.contains { $0.pipeline == cursor }))
    else {
      throw invalid("model list requires a limit from 1 to 100 and a cursor issued by this store")
    }
  } else {
    guard validID(source) else { throw invalid("invalid model ID") }
    guard let revision = flags["--revision"] else { throw invalid("missing --revision") }
    guard revision.range(of: #"^[0-9a-f]{40}\z"#, options: .regularExpression) != nil else {
      throw invalid("--revision must be a lowercase 40-digit Git hash")
    }
    guard ["inspect", "convert", "import", "remove"].contains(action) else {
      throw invalid("unknown model operation; see resut --help")
    }
    if action == "import" {
      guard let dir = flags["--directory"] else { throw invalid("missing --directory") }
      guard validPath(dir) else { throw invalid("--directory must be an absolute path") }
    }
    let found = BundleSpec.all.first { $0.model == source && $0.pin == revision }
    if let found { bundle = found }
    guard live != nil || found != nil
    else {
      throw StructuredError(
        .unsupported_capability, "model and revision are not a pinned bundle; use resut model list")
    }
  }
  if remove, let type = precisions.first { removal = .precision(type) }
  if !remove, let type = precisions.first(where: { $0 != .bf16 }) {
    throw StructuredError(
      .unsupported_capability,
      bundle.model + " does not support precision " + type.rawValue.uppercased(),
      field: "/precision")
  }
  if let client = live {
    var command = Command(action == "list" ? .model_list : .model_inspect)
    if action == "list" {
      command.page = Page(Int(flags["--limit"] ?? "25") ?? Int.max, after: flags["--cursor"])
    } else {
      command.model = source
      command.revision = flags["--revision"]
    }
    return try .model(client.call(command))
  }
  func make(_ b: BundleSpec) throws -> ModelStore {
    try ModelStore(root: flags["--store-root"], readOnly: read, operation: op, catalog: Catalog(b))
  }
  if action == "list" {
    let start = BundleSpec.all.firstIndex { $0.pipeline == flags["--cursor"] }.map { $0 + 1 } ?? 0
    let list = BundleSpec.all.dropFirst(start).prefix(Int(flags["--limit"] ?? "25") ?? 25)
    let rows = try list.flatMap {
      try make($0).run("list", rehash: flags["--rehash"] != nil).reply.models ?? []
    }
    return .model(
      .init(
        models: rows, cursor: start + list.count < BundleSpec.all.count ? list.last?.pipeline : nil)
    )
  }
  let store = try make(bundle)
  if download { return try store.acquire(defaulted: defaulted, planOnly: plan, offline: offline) }
  return try .model(
    store.run(
      action, source: flags["--directory"], removal: removal, rehash: flags["--rehash"] != nil,
      after: flags["--cursor"] != nil))
}

func modelCommand(_ args: [String]) throws {
  let events = args.contains("--events")
  let json = args.contains("--json")
  let op = ResutEngine.Operation()
  let signals = [SIGINT, SIGTERM].map { sig in
    signal(sig, SIG_IGN)
    let s = DispatchSource.makeSignalSource(signal: sig, queue: .global())
    let cancel = op.cancellation
    s.setEventHandler { cancel.cancel() }
    s.resume()
    return s
  }
  defer { for s in signals { s.cancel() } }
  var started = false
  if events {
    op.report = {
      try output($0)
      started = true
    }
  }
  do {
    let result = try execute(args, op)
    if events {
      try output(ModelOperationEvent(result))
    } else if json {
      switch result {
      case .plan(let x): try output(x)
      case .downloaded(let x): try output(x)
      case .model(let x): try output(x)
      }
    } else {
      switch result {
      case .plan(let x): show(x)
      case .downloaded(let x):
        show(x.download)
        show(x.response)
      case .model(let x): show(x)
      }
    }
  } catch {
    let e = storeError(error)
    if started {
      try output(ModelOperationEvent(error: e))
    } else if json || events {
      try output(e)
    } else {
      FileHandle.standardError.write(Data((e.message + "\n").utf8))
    }
    exit(e.code.exitCode)
  }
}
private func show(_ p: DownloadPlan) {
  print("\(p.model) @ \(p.revision) (\(p.license))")
  if p.revision_defaulted { print("Using the pinned revision for the repository link.") }
  for f in p.files { print("\(f.file)  \(f.size_bytes) bytes  \(f.sha256)") }
  print(
    "\(p.transfer_bytes) bytes to transfer, \(p.cache_bytes) bytes from the Hugging Face cache, \(p.staged_bytes) bytes staged"
  )
  print(
    "\(p.conversion_bytes_needed) bytes estimated for new conversions, \(p.required_free_bytes) bytes needed free, \(p.free_bytes) bytes free"
  )
}
private func show(_ response: IpcResponse) {
  let r = response.reply
  for m in r.models ?? [r.model].compactMap({ $0 }) {
    let state = m.state == .absent && m.store_bytes > 0 ? "imported" : m.state.rawValue
    print("\(m.model) @ \(m.revision)  \(state)  \(m.store_bytes) bytes in store")
    if let n = m.cache_bytes, n > 0 {
      print(
        "  \(n) bytes belong to the shared Hugging Face cache. Engine removal leaves these files intact."
      )
    }
    for v in m.installed_precisions ?? [] {
      let state = v.precision == .bf16 ? v.state.rawValue.capitalized : "retired (cannot generate)"
      let whereFrom =
        v.source == .hugging_face_cache ? "Hugging Face cache" : "\(v.store_bytes) bytes"
      print("  \(v.precision.rawValue.capitalized)  \(state)  \(whereFrom)")
    }
    print("  \(m.original_bytes ?? 0) original bytes, \(m.partial_bytes ?? 0) partial bytes")
  }
  if let c = r.next_cursor { print("Next page --cursor " + c) }
  if let m = r.manifest {
    print("License " + m.license)
    for f in m.files + (m.conversion?.files ?? []) {
      print("\(f.path)  \(f.size_bytes) bytes  \(f.sha256)")
    }
  }
}

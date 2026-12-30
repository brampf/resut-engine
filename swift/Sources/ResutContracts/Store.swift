extension ModelManifest {
  package static func original(_ b: BundleSpec, _ files: [ModelFile]) -> Self {
    .init(
      manifest_revision: 1, model: b.model,
      upstream_repository: b.model, revision: b.pin,
      license: b.license, pipeline: b.pipeline, pipeline_revision: 1, files: files)
  }
  package mutating func converted(_ files: [ModelFile], revision: Int = 1) {
    conversion = .init(
      format: "mlx-safetensors", revision: revision, files: files, quantization: .init(mode: .none))
  }
}
extension ModelFile {
  package init(
    _ path: String, _ role: ComponentRole, _ size: Int, _ hash: String,
    _ entries: [(String, [Int], DType)]
  ) {
    self.init(
      path: path, role: role, size_bytes: size, sha256: hash,
      tensors: entries.isEmpty ? nil : entries.map { Tensor(name: $0.0, shape: $0.1, dtype: $0.2) })
  }
}
extension ModelSummary {
  package init(_ m: ModelManifest) {
    self.init(
      model: m.model, revision: m.revision, state: .absent, store_bytes: 0, referenced: false,
      cache_bytes: 0, installed_precisions: [],
      license: m.pipeline.hasPrefix("qwen-image-") ? m.license : nil, original_bytes: 0,
      partial_bytes: 0)
  }
  package mutating func install(_ dtype: DType, bytes: Int, shared: Bool = false) {
    if dtype == .bf16 { state = .available } else if state == .absent { state = .error }
    if shared { cache_bytes = bytes } else { store_bytes += bytes }
    installed_precisions?.append(
      .init(
        precision: dtype, profile: dtype == .bf16 ? .reference : .optimized,
        state: dtype == .bf16 ? .available : .error, store_bytes: shared ? 0 : bytes,
        source: shared ? .hugging_face_cache : .engine_store))
  }
}
extension IpcResponse {
  package init(_ summary: ModelSummary, _ manifest: ModelManifest?) {
    self.init(ipc_revision: 1, reply: .init(kind: .model, model: summary, manifest: manifest))
  }
  package init(models: [ModelSummary], cursor: String?) {
    self.init(ipc_revision: 1, reply: .init(kind: .models, next_cursor: cursor, models: models))
  }
}
extension DownloadPlan {
  package init(_ m: ModelManifest, defaulted: Bool, free: UInt64) {
    self.init(
      supported: true, model: m.model, revision: m.revision, revision_defaulted: defaulted,
      license: m.license, precisions: [.bf16], files: [], transfer_bytes: 0, cache_bytes: 0,
      staged_bytes: 0, original_bytes_needed: 0, conversion_bytes_needed: 0, free_bytes: free,
      required_free_bytes: 0)
  }
  package mutating func add(
    _ path: String, _ size: UInt64, _ hash: String, cache: UInt64, staged: UInt64, transfer: UInt64
  ) {
    files.append(
      .init(
        file: path, size_bytes: size, sha256: hash, transfer_bytes: transfer, cache_bytes: cache,
        staged_bytes: staged))
    cache_bytes += cache
    staged_bytes += staged
    transfer_bytes += transfer
  }
  package func result(_ response: IpcResponse) -> ModelOutput {
    .downloaded(.init(download: self, response: response))
  }
}
extension ModelOperationEvent {
  package init(_ phase: ModelOperationPhase, _ path: String, _ done: Int, _ size: Int) {
    self.init(
      event_revision: 1,
      event: .init(
        type: .progress, phase: phase, file: path, completed_bytes: UInt64(done),
        total_bytes: UInt64(size)))
  }
  package init(_ output: ModelOutput? = nil, error: StructuredError? = nil) {
    self.init(
      event_revision: 1,
      event: .init(
        type: .result,
        result: .init(status: error == nil ? .succeeded : .failed, output: output, error: error)))
  }
}
extension PinnedModel {
  package init(_ model: String, _ pin: String) { self.init(model: model, revision: pin) }
}

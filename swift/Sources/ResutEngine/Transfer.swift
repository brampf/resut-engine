import Foundation
import ResutContracts

// Only the session's serial delegate queue mutates the transfer. The caller
// observes file size via fstat and reads the outcome after completion.
final class Transfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
  let output: FileHandle, asset: Asset, offset: Int
  let done = DispatchSemaphore(value: 0)
  private var redirects = 0
  private var count = 0
  private var loopback: Int?
  var restart = false, success = false
  var error: Error?
  init(_ output: FileHandle, _ asset: Asset, _ offset: Int) {
    self.output = output
    self.asset = asset
    self.offset = offset
  }
  func request(_ url: URL) -> URLRequest? {
    guard url.user == nil, url.password == nil,
      loopback == nil
        ? url.scheme == "https"
        : url.scheme == "http" && url.host == "127.0.0.1" && url.port == loopback
    else { return nil }
    var req = URLRequest(url: url)
    req.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    req.setValue("*", forHTTPHeaderField: "Accept-Language")
    req.setValue("*", forHTTPHeaderField: "User-Agent")
    if offset > 0 { req.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
    return req
  }
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest next: URLRequest,
    completionHandler: @escaping @Sendable (URLRequest?) -> Void
  ) {
    redirects += 1
    completionHandler(redirects <= 8 ? next.url.flatMap(request) : nil)
  }
  func urlSession(
    _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
  ) {
    guard let r = response as? HTTPURLResponse else {
      completionHandler(.cancel)
      return
    }
    restart = offset > 0 && [200, 416].contains(r.statusCode)
    let valid =
      r.statusCode == 206
      && r.value(forHTTPHeaderField: "Content-Range")
        == "bytes \(offset)-\(asset.bytes-1)/\(asset.bytes)"
    completionHandler(valid || (offset == 0 && r.statusCode == 200) ? .allow : .cancel)
  }
  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    guard error == nil else { return }
    do {
      guard data.count <= asset.bytes - offset - count else {
        throw corrupt(asset.path, "download exceeded pinned size")
      }
      try data.withUnsafeBytes(output.writeAll)
      count += data.count
    } catch {
      self.error = error
      dataTask.cancel()
    }
  }
  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
    success = error == nil
    done.signal()
  }
  func run(_ url: URL, _ op: Operation, testPort: Int?, transport: URLProtocol.Type?) throws {
    loopback = testPort
    guard let req = request(url) else { throw failure(.unsafe_path, "expected HTTPS") }
    let config = URLSessionConfiguration.ephemeral
    if let transport { config.protocolClasses = [transport] }
    config.urlCache = nil
    config.httpCookieStorage = nil
    config.urlCredentialStorage = nil
    config.httpShouldSetCookies = false
    config.connectionProxyDictionary = [:]
    config.timeoutIntervalForRequest = 30
    let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
    defer { session.invalidateAndCancel() }
    let task = session.dataTask(with: req)
    task.resume()
    var start = ProcessInfo.processInfo.systemUptime
    var base = offset
    do {
      while done.wait(timeout: .now() + 0.05) == .timedOut {
        let n = Int(try output.metadata().st_size)
        try op.progress(.download, asset, n)
        let now = ProcessInfo.processInfo.systemUptime
        if now - start >= 30 {
          if n - base < 30720 { task.cancel() }
          start = now
          base = n
        }
      }
    } catch {
      task.cancel()
      done.wait()
      throw error
    }
    try op.check()
    if let error { throw error }
  }
}
extension Operation {
  func fetch(
    _ dir: Dir, _ index: String, _ a: Asset, bundle: BundleSpec = .klein, testPort: Int? = nil,
    transport: URLProtocol.Type? = nil
  ) throws -> FileHandle {
    let host = testPort.map { "http://127.0.0.1:\($0)" } ?? "https://huggingface.co"
    guard let url = URL(string: host + "/" + bundle.model + "/resolve/" + bundle.pin + "/" + a.path)
    else {
      throw Failure("invalid asset URL")
    }
    var stalls = 0
    var restarted = false
    while true {
      try check()
      let out = try dir.file(index, O_RDWR | O_CREAT | O_APPEND)
      let n = Int(try out.metadata().st_size)
      if n >= a.bytes {
        if try n == a.bytes && hash(out, a) == a.sha256 { return out }
        try out.truncate(atOffset: 0)
        continue
      }
      try progress(.download, a, n)
      let attempt = Transfer(out, a, n)
      try transferring {
        try autoreleasepool { try attempt.run(url, self, testPort: testPort, transport: transport) }
      }
      try out.synchronize()
      let end = Int(try out.metadata().st_size)
      if end == a.bytes {
        if try hash(out, a) == a.sha256 { return out }
        try dir.unlink(index)
        throw corrupt(a.path, "download SHA-256 mismatch; retry from the beginning")
      }
      if attempt.success {
        try dir.unlink(index)
        throw corrupt(a.path, "download size mismatch")
      }
      if attempt.restart && !restarted {
        restarted = true
        try out.truncate(atOffset: 0)
        continue
      }
      stalls = end > n ? 0 : stalls + 1
      if stalls >= 3 {
        throw failure(
          .unavailable, "download failed for " + a.path + "; retry to resume", "download_failed",
          field: a.path)
      }
      for _ in 0..<20 {
        try check()
        usleep(50000)
      }
    }
  }
}

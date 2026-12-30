import Foundation
import ResutContracts
import Synchronization
import Testing

@testable import ResutEngine

// One request per connection. Never listen on a public interface.
private final class Server: Sendable {
  let port: Int
  let requests = Mutex<[String]>([])
  init(_ responses: [String]) throws {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    var address = sockaddr_in()
    address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_addr.s_addr = inet_addr("127.0.0.1")
    var length = socklen_t(address.sin_len)
    let ok = withUnsafeMutablePointer(to: &address) { p in
      p.withMemoryRebound(to: sockaddr.self, capacity: 1) {
        bind(fd, $0, length) == 0 && getsockname(fd, $0, &length) == 0 && listen(fd, 4) == 0
      }
    }
    guard ok else {
      let n = errno
      close(fd)
      throw POSIXError(POSIXErrorCode(rawValue: n) ?? .EIO)
    }
    port = Int(UInt16(bigEndian: address.sin_port))
    DispatchQueue.global().async { [self] in
      defer { close(fd) }
      for reply in responses {
        var poller = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        guard poll(&poller, 1, 10000) > 0 else { return }
        let client = accept(fd, nil, nil)
        guard client >= 0 else { return }
        defer { close(client) }
        var one: Int32 = 1
        setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &one, 4)
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 2048)
        while data.count < 16384 && !data.suffix(4).elementsEqual([13, 10, 13, 10]) {
          let n = read(client, &buffer, buffer.count)
          if n <= 0 { return }
          data.append(contentsOf: buffer.prefix(n))
        }
        requests.withLock { $0.append(String(decoding: data, as: UTF8.self).lowercased()) }
        let response = Data(
          ("HTTP/1.1 "
            + reply.replacingOccurrences(
              of: "\r\n\r\n", with: "\r\nContent-Type: application/octet-stream\r\n\r\n")).utf8)
        _ = response.withUnsafeBytes { write(client, $0.baseAddress, $0.count) }
        if reply.hasSuffix("hold") { usleep(400000) }
      }
    }
  }
}
private let good = "200 OK\r\nContent-Length: 14\r\nConnection: close\r\n\r\nsynthetic file"
@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_LOOPBACK_TESTS"] == "1"))
func loopbackTransfers() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset])
  let server = try Server([
    "302 Found\r\nLocation: /asset\r\nSet-Cookie: secret=no\r\nContent-Length: 0\r\n\r\n",
    "200 OK\r\nContent-Length: 14\r\n\r\nsynth",
    "206 Partial Content\r\nContent-Range: bytes 5-13/14\r\nContent-Length: 9\r\n\r\netic file",
  ])
  try store.publishAssets(offline: false, testPort: server.port)
  let requests = server.requests.withLock { $0 }
  #expect(requests.count == 3)
  #expect(requests.last?.contains("range: bytes=5-") == true)
  for request in requests {
    for header in ["authorization:", "cookie:", "cfnetwork", "darwin/", "accept-language: en"] {
      #expect(!request.contains(header))
    }
  }
  let blob = try SnapshotFiles(store.snapshot).open(asset)
  #expect(try blob.readToEnd() == bytes)
  let dir = try t.dir(t.root)
  let bad = try Server([good.replacingOccurrences(of: "synthetic", with: "something")])
  #expect(throws: StructuredError.self) {
    try store.op.fetch(dir, "wrong", asset, testPort: bad.port)
  }
  #expect(throws: StructuredError.self) { try dir.file("wrong") }
  let slow = try Server(["200 OK\r\nContent-Length: 14\r\n\r\nhold"])
  let cancel = store.op.cancellation
  DispatchQueue.global().asyncAfter(deadline: .now() + 0.12) { cancel.cancel() }
  do {
    _ = try store.op.fetch(dir, "cancel", asset, testPort: slow.port)
    Issue.record("missed cancellation")
  } catch let e as StructuredError { #expect(e.code == .cancelled) }
  #expect(try dir.file("cancel").metadata().st_size == 4)
}

// Exercise the real session delegate in sandboxes that disallow bind(2).
private final class Stub: URLProtocol, @unchecked Sendable {
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func stopLoading() {}
  override func startLoading() {
    guard let url = request.url else { return }
    let resume = request.value(forHTTPHeaderField: "Range") == "bytes=5-"
    let mode = url.lastPathComponent
    var fields = [
      "Content-Type": "application/octet-stream", "Content-Length": resume ? "9" : "14",
    ]
    if resume { fields["Content-Range"] = "bytes 5-13/14" }
    guard
      let reply = HTTPURLResponse(
        url: url, statusCode: resume ? 206 : 200, httpVersion: "HTTP/1.1", headerFields: fields)
    else { return }
    client?.urlProtocol(self, didReceive: reply, cacheStoragePolicy: .notAllowed)
    if mode == "resume" && !resume {
      client?.urlProtocol(self, didLoad: bytes.prefix(5))
      DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) { [self] in
        client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
      }
      return
    }
    if mode == "cancel" {
      client?.urlProtocol(self, didLoad: bytes.prefix(4))
      return
    }
    let payload =
      mode == "bad" ? Data(repeating: 0, count: bytes.count) : bytes.dropFirst(resume ? 5 : 0)
    client?.urlProtocol(self, didLoad: payload)
    client?.urlProtocolDidFinishLoading(self)
  }
}
@Test func downloadDelegate() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.root)
  let op = ResutEngine.Operation()
  func fetch(_ mode: String) throws -> FileHandle {
    let a = Asset(
      path: mode, bytes: asset.bytes, sha256: asset.sha256, blob: asset.blob, role: .tokenizer,
      xet: nil)
    return try op.fetch(dir, mode, a, testPort: 1, transport: Stub.self)
  }
  let f = try fetch("resume")
  #expect(try op.hash(f, asset) == asset.sha256)
  let transfer = Transfer(f, asset, 5)
  for url in ["http://example.invalid", "https://user:pass@example.invalid", "file:///tmp/file"] {
    let target = try #require(URL(string: url))
    #expect(transfer.request(target) == nil)
  }
  let target = try #require(URL(string: "https://example.invalid/asset"))
  let req = try #require(transfer.request(target))
  #expect(req.value(forHTTPHeaderField: "Range") == "bytes=5-")
  #expect(req.value(forHTTPHeaderField: "Authorization") == nil)
  #expect(throws: StructuredError.self) { try fetch("bad") }
  #expect(throws: StructuredError.self) { try dir.file("bad") }
  let cancel = op.cancellation
  DispatchQueue.global().asyncAfter(deadline: .now() + 0.12) { cancel.cancel() }
  do {
    _ = try fetch("cancel")
    Issue.record("missed cancellation")
  } catch let e as StructuredError { #expect(e.code == .cancelled) }
  #expect(try dir.file("cancel").metadata().st_size == 4)
}

@Test func longDownloadResumes() throws {
  let t = Sandbox()
  defer { t.clean() }
  var now = 0.0
  let op = ResutEngine.Operation(clock: { now })
  op.report = { event in
    if event.event.phase == .download && event.event.completed_bytes == 0 { now += 1900 }
  }
  let a = Asset(
    path: "resume", bytes: bytes.count, sha256: asset.sha256, blob: asset.blob, role: .tokenizer,
    xet: nil)
  let f = try op.fetch(t.dir(t.root), "0", a, testPort: 1, transport: Stub.self)
  #expect(now > 1800)
  #expect(try op.hash(f, a) == a.sha256)
}

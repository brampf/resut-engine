import Foundation
import Testing

@testable import ResutContracts

private struct Fixture: Decodable {
  let label: String
  let valid: Bool
  let exit_code: Int?
}

@Test func conformance() throws {
  let fm = FileManager.default
  let schemas = try ["v1", "v2"].flatMap { version in
    try fm.contentsOfDirectory(atPath: "schemas/" + version).filter { $0.hasSuffix(".schema.json") }
      .map { version + "/" + $0.dropLast(12) }
  }
  #expect(Set(schemas) == Set(Wire.documents.map { $0.schema }))
  for type in Wire.documents { try checkFixtures(type) }
}

private func checkFixtures<T: Contract>(_ type: T.Type) throws {
  let path =
    T.schema.hasPrefix("v2/")
    ? "tests/fixtures/contracts/evidence/revision-2.json"
    : "schemas/fixtures/" + T.schema.dropFirst(3) + ".json"
  let bytes = try Data(contentsOf: URL(fileURLWithPath: path))
  let fixtures = try JSONDecoder().decode([Fixture].self, from: bytes)
  let raw = try #require(JSONSerialization.jsonObject(with: bytes) as? [[String: Any]])
  #expect(!fixtures.isEmpty)
  for (fixture, row) in zip(fixtures, raw) {
    let instance = try #require(row["instance"])
    let input = try JSONSerialization.data(withJSONObject: instance, options: .fragmentsAllowed)
    let label = "\(T.schema)/\(fixture.label)"
    do {
      let value = try Wire.decode(type, input)
      #expect(fixture.valid, "\(label) accepted")
      let encoded = try Wire.encode(value)
      let again = try Wire.decode(type, encoded)
      #expect(try Wire.encode(again) == encoded, "\(label) unstable")
      if let code = fixture.exit_code {
        let actual =
          (value as? StructuredError)?.code.exitCode
          ?? (value as? GenerationResult)?.outcome.exitCode
        #expect(actual == Int32(code), "\(label)")
      }
      if let hello = value as? ClientHello {
        #expect(hello.ipc.select([1]) == row["selected_ipc"] as? Int)
      }
    } catch {
      if fixture.valid { Issue.record("\(label): \(error)") }
    }
  }
}

@Test func strictJSON() {
  for json in [
    #"{"a":[{"x":0,"\u0078":1}]}"#,
    #"{"discovery_revision":1,"ipc":{"min":1,"max":1,"unknown":null}}"#,
    #"{"discovery_revision":1,"ipc":[1,1]}"#,
    #"{"discovery_revision":true,"ipc":{"min":1,"max":1}}"#,
  ] {
    #expect(throws: (any Error).self) { try Wire.decode(ClientHello.self, Data(json.utf8)) }
  }
}

@Test func frameBoundaries() throws {
  let hello = #"{"discovery_revision":1,"ipc":{"min":1,"max":1}}"#
  var data = Data(hello.utf8)
  data.append(Data(repeating: 32, count: 65536 - data.count))
  _ = try Wire.decode(ClientHello.self, data)
  data.append(32)
  #expect(throws: StructuredError.self) { try Wire.decode(ClientHello.self, data) }
  for bad in [
    #"{"discovery_revision":1,"ipc":{"min":1,"m\u0069n":1,"max":1}}"#,
    #"{"discovery_revision":1,"ipc":{"min":1,"max":1,}}"#,
  ] {
    #expect(throws: (any Error).self) { try Wire.decode(ClientHello.self, Data(bad.utf8)) }
  }
}

@Test func generationRevision() throws {
  let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: file) }
  for revision in ["0", "2", "4294967296"] {
    let request = #"{"future":true,"request_revision":\#(revision)}"#
    try Data(request.utf8).write(to: file)
    let ipc = #"{"ipc_revision":1,"command":{"op":"generate","request":\#(request),"delivery":"wait"}}"#
    for socket in [false, true] {
      do {
        if socket { _ = try Wire.decode(IpcRequest.self, Data(ipc.utf8)) }
        else { _ = try GenerationRequest.read(file.path) }
        Issue.record("accepted revision \(revision)")
      } catch let error as StructuredError {
        #expect(error.code == .incompatible_version && error.code.exitCode == 3)
        #expect(error.message == "Request revision \(revision) is not supported. This Engine accepts revision 1.")
        #expect(error.context.field == "/request_revision")
        #expect(error.context.supported_revisions == [1])
        _ = try Wire.encode(error)
      }
    }
  }
  for json in ["{}", #"{"request_revision":2,"request_revision":3}"#]
    + ["true", "false", "-1", "1.5", "null", #""2""#].map({ #"{"request_revision":\#($0)}"# })
  {
    try Data(json.utf8).write(to: file)
    #expect { try GenerationRequest.read(file.path) } throws: {
      ($0 as? StructuredError)?.code == .invalid_input
    }
  }
  let large = #"{"request_revision":2}"# + String(repeating: " ", count: 65536)
  #expect { try Wire.decode(GenerationRequest.self, Data(large.utf8)) } throws: {
    ($0 as? StructuredError)?.code == .size_limit_exceeded
  }
}

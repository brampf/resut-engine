import CryptoKit
import Foundation
import ResutContracts
import SQLite3

func nowMS() -> Int { Int(Date().timeIntervalSince1970 * 1000) }
struct Plan: Codable, Sendable {
  var resident_bytes: Int
  let activation_bytes: Int, peak_bytes: Int, headroom_bytes: Int
  // Rust keeps dispatch metadata outside the Codable job record.
  enum CodingKeys: String, CodingKey {
    case resident_bytes, activation_bytes, peak_bytes, headroom_bytes
  }
  var other = 0, retained = 0
  var decision: String {
    other == 0 ? "no_other_model" : retained == other ? "retain_other" : "unload_other"
  }
  mutating func reclaimed(_ bytes: Int) {
    retained -= bytes
    resident_bytes -= bytes
  }

}
struct Record: Codable, Sendable {
  var snapshot: JobSnapshot, sequence: Int = 0, accepted_at: Int = nowMS(), completed_at: Int? = nil
  var plan: Plan
  var id: String { snapshot.job_id }
  var artifact: Artifact? { snapshot.outcome?.outputs?.first }
  mutating func finish(_ outcome: JobOutcome) throws {
    guard let state = JobState(rawValue: outcome.state.rawValue), sequence <= Int.max - 2 else {
      throw Failure("invalid job record")
    }
    sequence += 2
    snapshot.state = state
    snapshot.outcome = outcome
    completed_at = nowMS()
  }
}

// All calls are serialized by the service. Bind user strings as data, including
// the complete JSON record shared with revision 1 Rust readers.
final class History {
  private let db: OpaquePointer
  let lock: FileHandle
  let objects: Dir
  init(_ path: String) throws {
    guard let dir = try Dir.root(path, create: true) else { throw Failure("missing data root") }
    lock = try dir.serviceFile("jobs.lock", O_CREAT | O_RDWR)
    guard flock(lock.fileDescriptor, LOCK_EX | LOCK_NB) == 0 else {
      throw Failure("job data root already in use")
    }
    objects = try dir.ensure("objects")
    let name = "jobs.sqlite3"
    _ = try dir.serviceFile(name, O_CREAT | O_RDWR)
    for suffix in ["-wal", "-shm", "-journal"] {
      var s = stat()
      if fstatat(dir.fd, name + suffix, &s, AT_SYMLINK_NOFOLLOW) == 0 {
        _ = try dir.serviceFile(name + suffix)
      }
    }
    var ptr: OpaquePointer?
    guard
      sqlite3_open_v2(path + "/" + name, &ptr, SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW, nil)
        == SQLITE_OK, let ptr
    else {
      sqlite3_close(ptr)
      throw Failure("cannot open job index")
    }
    db = ptr
    let version = try sql("PRAGMA user_version").first
    if version == "0", try sql("SELECT name FROM sqlite_schema LIMIT 1").isEmpty {
      try transaction {
        try sql(
          "CREATE TABLE jobs (admission INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT UNIQUE NOT NULL,record TEXT NOT NULL,completed INTEGER,artifact TEXT,bytes INTEGER)"
        )
        try sql("CREATE INDEX job_artifact ON jobs(artifact)")
        try sql("CREATE INDEX job_completed ON jobs(completed)")
        try sql("PRAGMA user_version=1")
      }
    } else if version != "1" {
      throw Failure("unsupported job index revision")
    }
    if try sql("SELECT name FROM pragma_table_info('jobs') WHERE name='residency_plan'").isEmpty {
      try sql("ALTER TABLE jobs ADD COLUMN residency_plan TEXT")
    }
    try transaction {
      for raw in try sql("SELECT record FROM jobs WHERE completed IS NULL ORDER BY admission") {
        var record = try decode(raw)
        guard [.queued, .running, .cancelling].contains(record.snapshot.state) else {
          throw Failure("invalid nonterminal record in job index")
        }
        try record.finish(
          .init(.init(.interrupted, "daemon exited before the job reached a terminal state")))
        try save(record)
      }
    }
    for name in try FileManager.default.contentsOfDirectory(atPath: path + "/objects") {
      if name == ".pending-png" {
        try objects.unlink(name)
      } else if name.hasSuffix(".png") {
        try removeOrphan(String(name.dropLast(4)))
      }
    }
    try prune(0)
  }
  deinit {
    sqlite3_close(db)
    // A duplicate descriptor can outlive us (including between fork and exec).
    // Release the shared flock explicitly once the index has closed.
    _ = flock(lock.fileDescriptor, LOCK_UN)
  }
  private func transaction(_ body: () throws -> Void) throws {
    try sql("BEGIN IMMEDIATE")
    do {
      try body()
      try sql("COMMIT")
    } catch {
      _ = try? sql("ROLLBACK")
      throw error
    }
  }
  @discardableResult private func sql(_ text: String, _ args: [String?] = []) throws -> [String] {
    func problem() -> StructuredError {
      StructuredError(
        sqlite3_errcode(db) == SQLITE_FULL ? .resource_refused : .execution_failed,
        String(cString: sqlite3_errmsg(db)))
    }
    var p: OpaquePointer?
    guard sqlite3_prepare_v2(db, text, -1, &p, nil) == SQLITE_OK, let p else { throw problem() }
    defer { sqlite3_finalize(p) }
    for (i, arg) in args.enumerated() {
      guard
        sqlite3_bind_text(
          p, Int32(i + 1), arg, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self))
          == SQLITE_OK
      else { throw problem() }
    }
    var rows = [String]()
    while true {
      switch sqlite3_step(p) {
      case SQLITE_ROW:
        guard let s = sqlite3_column_text(p, 0) else { throw Failure("invalid job index") }
        rows.append(String(cString: s))
      case SQLITE_DONE: return rows
      default: throw problem()
      }
    }
  }
  private func decode(_ raw: String) throws -> Record {
    let r = try JSONDecoder().decode(Record.self, from: uniqueJSON(Data(raw.utf8)))
    guard r.sequence >= 0, r.sequence < Int.max - 2 else { throw Failure("invalid job sequence") }
    return r
  }
  func save(_ r: Record, insert: Bool = false, dispatch: Bool = false) throws {
    let json = String(decoding: try JSONEncoder().encode(r), as: UTF8.self)
    if insert {
      try sql("INSERT INTO jobs(id,record) VALUES(?,?)", [r.id, json])
      return
    }
    let decision =
      dispatch ? #"{"decision":"\#(r.plan.decision)","other_weights_bytes":\#(r.plan.other)}"# : nil
    try sql(
      "UPDATE jobs SET record=?,completed=?,artifact=?,bytes=?,residency_plan=coalesce(?,residency_plan) WHERE id=?",
      [
        json, r.completed_at.map(String.init), r.artifact?.id,
        r.artifact.map { String($0.size_bytes) }, decision, r.id,
      ])
    guard sqlite3_changes(db) == 1 else { throw Failure("inconsistent job index") }
  }
  func resolve(_ id: String, _ settings: EffectiveSettings) throws {
    // Cancellation may have changed state while calibration was running.
    var current = try get(id)
    current.snapshot.effective_settings = settings
    try save(current)
  }
  func get(_ id: String) throws -> Record {
    guard let raw = try sql("SELECT record FROM jobs WHERE id=?", [id]).first else {
      throw StructuredError(.not_found, "unknown or expired job ID")
    }
    let record = try decode(raw)
    guard record.id == id else { throw Failure("inconsistent job index") }
    return record
  }
  func page(_ page: Page) throws -> IpcResponse {
    guard (1...100).contains(page.limit) else {
      throw StructuredError(.invalid_input, "list limit must be from 1 to 100")
    }
    var after = "0"
    if let cursor = page.cursor {
      guard let key = try sql("SELECT admission FROM jobs WHERE id=?", [cursor]).first else {
        throw StructuredError(.invalid_input, "unknown or expired cursor")
      }
      after = key
    }
    let rows = try sql(
      "SELECT record FROM jobs WHERE admission>? ORDER BY admission LIMIT ?",
      [after, String(page.limit + 1)])
    var r = IpcResponse(.jobs)
    r.reply.jobs = try rows.prefix(page.limit).map { try decode($0).snapshot.summary }
    if rows.count > page.limit { r.reply.next_cursor = r.reply.jobs?.last?.job_id }
    return r
  }
  func artifact(_ id: String) throws -> (Artifact, FileHandle) {
    guard let raw = try sql("SELECT record FROM jobs WHERE artifact=? LIMIT 1", [id]).first else {
      throw StructuredError(.not_found, "unknown or expired artifact ID")
    }
    guard let a = try decode(raw).artifact, a.id == id, id == a.sha256, validHash(id),
      let file = try? objects.serviceFile(id + ".png")
    else { throw StructuredError(.integrity_failed, "cannot open the indexed artifact") }
    return (a, file)
  }
  func publish(_ png: Data, _ request: GenerationRequest) throws -> Artifact {
    try prune(png.count)
    let id = hex(SHA256.hash(data: png))
    let name = id + ".png"
    let temp = ".pending-png"
    let a = Artifact(id, png.count, request)
    if let file = try? objects.serviceFile(name) {
      _ = try verifiedPNG(a, file)
      return a
    }
    let f = try objects.serviceFile(temp, O_CREAT | O_EXCL | O_WRONLY)
    do {
      try f.write(contentsOf: png)
      try f.synchronize()
      try objects.publish(temp, to: objects, as: name)
    } catch {
      try objects.unlink(temp)
      throw error
    }
    return a
  }
  private func validHash(_ id: String) -> Bool {
    id.utf8.count == 64 && id.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
  }
  private func removeOrphan(_ id: String) throws {
    if validHash(id), try sql("SELECT 1 FROM jobs WHERE artifact=? LIMIT 1", [id]).isEmpty {
      try objects.unlink(id + ".png")
    }
  }
  private func prune(_ reserve: Int) throws {
    func delete(_ raw: String) throws {
      let row = try decode(raw)
      // Commit first. Recovery can remove an orphan, but cannot restore an unlinked object.
      try sql("DELETE FROM jobs WHERE id=? AND completed IS NOT NULL", [row.id])
      guard sqlite3_changes(db) == 1 else { throw Failure("inconsistent job index") }
      if let a = row.artifact { try removeOrphan(a.id) }
    }
    let cutoff = String(nowMS() - 2_592_000_000)
    while let row = try sql(
      "SELECT record FROM jobs WHERE completed<? ORDER BY completed,admission LIMIT 1", [cutoff]
    ).first { try autoreleasepool { try delete(row) } }
    while let size = try sql(
      "SELECT coalesce(sum(bytes),0) FROM (SELECT max(bytes) AS bytes FROM jobs WHERE artifact IS NOT NULL GROUP BY artifact)"
    ).first.flatMap(Int.init), size > (10 << 30) - reserve {
      guard
        let row = try sql(
          "SELECT record FROM jobs WHERE artifact IS NOT NULL ORDER BY completed,admission LIMIT 1"
        ).first
      else { throw Failure("managed storage budget is exhausted") }
      try autoreleasepool { try delete(row) }
    }
  }
}

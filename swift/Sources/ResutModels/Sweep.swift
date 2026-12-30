import Foundation
import ResutMetal

struct Variant {
  let name: String
  var text = Set<Precision>()
  var denoiser = Set<Precision>()

  // Unqualified flags apply to both stages. A text: entry may be followed
  // by ,denoiser: for the same variant. Slash also separates stage settings.
  static func parse(_ list: String) throws -> [Variant] {
    var entries = [String]()
    for item in list.components(separatedBy: ",") {
      if item.hasPrefix("denoiser:"), let last = entries.last, last.hasPrefix("text:"),
        !last.contains("/")
      {
        entries[entries.count - 1] += "/" + item
      } else {
        entries.append(item)
      }
    }
    func flags(_ raw: String) throws -> Set<Precision> {
      var result = Set<Precision>()
      for key in raw.components(separatedBy: "+") {
        guard let flag = Precision(rawValue: key), flag != .capturedPhases,
          result.insert(flag).inserted
        else { throw Failure("invalid sweep flag \(key)") }
      }
      guard !(result.count > 1 && (result.contains(.baseline) || result.contains(.all32))),
        !result.isSuperset(of: [.explicit32, .attention32])
      else { throw Failure("conflicting precision flags \(raw)") }
      result.remove(.baseline)
      return result
    }
    let denoiserOnly: Set<Precision> = [.small32, .mod32, .solver32]
    return try entries.map { entry in
      var v = Variant(name: entry)
      if !entry.contains(":") {
        let settings = try flags(entry)
        v.text = settings.subtracting(denoiserOnly)
        v.denoiser = settings.subtracting([.rope32, .oldQwen])
      } else {
        var seen = Set<String>()
        for item in entry.components(separatedBy: "/") {
          let pair = item.components(separatedBy: ":")
          guard pair.count == 2, seen.insert(pair[0]).inserted else {
            throw Failure("bad stage \(item)")
          }
          let settings = try flags(pair[1])
          switch pair[0] {
          case "text" where settings.isDisjoint(with: denoiserOnly): v.text = settings
          case "denoiser" where settings.isDisjoint(with: [.rope32, .oldQwen]):
            v.denoiser = settings
          default: throw Failure("bad stage \(item)")
          }
        }
      }
      return v
    }
  }
}

struct SweepResult {
  var trajectory = [String: [String: Double]]()
  var teacher = [String: [String: Double]]()
  mutating func record(
    _ mode: String, _ key: String, _ values: [String: Double], _ bars: [String: Double]
  ) throws {
    var row = [String: Double]()
    for metric in metricNames {
      guard let x = values[metric], let limit = bars[metric] else {
        throw Failure("missing metric")
      }
      // Only teacher-forced scheduler metrics have zero limits.
      row[metric] = limit == 0 ? (x == 0 ? 0 : .infinity) : x / limit
    }
    if mode == "teacher" { teacher[key] = row } else { trajectory[key] = row }
  }
  var cosineGeomean: Double {
    let ratios = trajectory.keys.sorted().compactMap { trajectory[$0]?["cosine_distance"] }
    guard !ratios.isEmpty, !ratios.contains(0) else { return 0 }
    return exp(ratios.reduce(0.0) { $0 + log($1) } / Double(ratios.count))
  }
  var summary: [String: Any] {
    let ratios = trajectory.values.flatMap { $0.values }
    let misses = ratios.filter { $0 > 1 }.count
    return [
      "cosine_geomean_ratio": cosineGeomean, "worst_ratio": ratios.max() ?? 0,
      "misses": misses, "pass": misses == 0, "trajectory": trajectory,
    ]
  }
  func fields(_ variant: Variant, _ name: String, _ times: [String: Double]) -> [String: Any] {
    var fields: [String: Any] = times
    fields.merge(summary) { _, value in value }
    fields["case"] = name
    fields["variant"] = variant.name
    fields["bars"] = "frozen"
    fields["teacher"] = teacher.mapValues {
      $0.mapValues { ratio -> Any in ratio.isFinite ? ratio as Any : "infinity" }
    }
    fields["teacher_misses"] = teacher.values.flatMap { $0.values }.filter { $0 > 1 }.count
    return fields
  }
}

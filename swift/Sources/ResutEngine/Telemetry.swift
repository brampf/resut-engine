import Foundation
import ResutContracts

import struct ResutContracts.Measurement

#if Telemetry
  import os

  struct Sampling: Sendable {
    let telemetry, profiling, diagnostics: Bool
    let every, capacity: Int
    init(_ env: [String: String], _ setting: (String, Int, Int) throws -> Int) throws {
      func toggle(_ key: String, _ fallback: Bool) throws -> Bool {
        switch env[key] {
        case nil: return fallback
        case "1": return true
        case "0": return false
        default: throw Failure(key + " must be 0 or 1")
        }
      }
      telemetry = try toggle("RESUT_TELEMETRY", true)
      every = try setting("RESUT_TRACE_EVERY", 1, 1_000_000)
      capacity = try setting("RESUT_TRACE_CAPACITY", 128, 128)
      #if Profiling
        profiling = try toggle("RESUT_PROFILING", true)
      #else
        profiling = false
      #endif
      #if Diagnostics
        diagnostics = try toggle("RESUT_DIAGNOSTICS", false)
      #else
        diagnostics = false
      #endif
    }
    func sample(_ next: inout Int, _ accepted: Double) -> Trace? {
      guard telemetry || profiling || diagnostics else { return nil }
      defer { next = (next + 1) % every }
      return next == 0 ? Trace(self, accepted) : nil
    }
  }

  // Owned by one dispatch. Fixed plan and host counters do not consume trace slots.
  package final class Trace {
    private static let log = Logger(subsystem: "de.brampf.resut.engine", category: "generation")
    private static let signposter = OSSignposter(logger: log)
    private let interval: OSSignpostIntervalState
    private let sampling: Sampling
    private var events = [Measurement](), dropped = 0, failures = 0
    private let start = uptime()
    init(_ sampling: Sampling, _ accepted: Double) {
      self.sampling = sampling
      interval = Self.signposter.beginInterval("Generation")
      duration("queue", start - accepted)
    }
    deinit { Self.signposter.endInterval("Generation", interval) }
    private func push(_ event: Measurement, covering: Int = 1) {
      if events.count < sampling.capacity { events.append(event) } else { dropped += covering }
    }
    package func fluxProducts(_ gain: Float, fallback: Bool) {
      guard sampling.telemetry else { return }
      push(Measurement("flux_operand_gain", "resut_profile", .ratio, Double(gain), stage: "denoiser"))
      push(Measurement("flux_strict_fallback", "resut_profile", .count, fallback ? 1 : 0, stage: "denoiser"))
    }
    func precision(_ settings: EffectiveSettings) {
      guard sampling.telemetry,
        ["flux2_euler", "qwen_image_euler", "flux3_flow_map"].contains(settings.scheduler)
      else { return }
      for row in settings.precision {
        func record(_ metric: String) {
          push(Measurement(metric, "resut_profile", .count, 1, stage: row.component))
        }
        let learned = ["text_encoder", "denoiser", "vae"].contains(row.component)
        let fast = row.component == "denoiser" && settings.optimizations[EffectiveSettings.accelerated] == true
        if row.component == "denoiser" && settings.optimizations[EffectiveSettings.splitProducts] == true {
          record(EffectiveSettings.splitProducts)
        } else {
          record(fast ? EffectiveSettings.accelerated : "arithmetic_dtype_" + row.arithmetic.rawValue)
        }
        if learned {
          record("stored_weights_" + row.weights.rawValue)
        }
      }
    }
    func duration(_ stage: String, _ seconds: Double, _ source: String = "resut_daemon") {
      if sampling.telemetry {
        push(
          Measurement(
            "stage_duration_ns", source, .nanoseconds, (seconds * 1e9).rounded(), stage: stage,
            aggregation: .duration, clock: .host_monotonic))
      }
    }
    package func stage(_ name: String, _ ms: Double, deviceMS: Double? = nil) {
      duration(name, ms / 1000, "resut_pipeline")
      #if Profiling
        if sampling.profiling, name != "png" {
          push(
            Measurement(
              "operation_elapsed_ns", "metal_host_eval", .nanoseconds, (ms * 1e6).rounded(),
              stage: name, aggregation: .duration, clock: .host_monotonic))
          if name != "pixels" {
            push(
              Measurement(
                "stage_device_duration_ns", "metal", .nanoseconds,
                deviceMS.map { ($0 * 1e6).rounded() },
                stage: name, aggregation: .duration, clock: .device,
                reason: deviceMS == nil ? "Metal completion timestamps unavailable." : nil))
          }
        }
      #endif
    }
    package func allocated(_ bytes: Int) {
      if sampling.telemetry {
        push(
          Measurement(
            "metal_allocated_bytes", "metal", .bytes, Double(bytes), clock: .host_monotonic))
      }
    }
    #if Diagnostics
      package var diagnostics: Bool { sampling.diagnostics }
      // Klein keeps the same shape and dtype throughout each sequence.
      private struct Summary {
        var count = 0, missing = 0, sum = 0.0, low = Float.infinity, high = -Float.infinity
        mutating func add(_ sample: [Float]) {
          guard !sample.isEmpty, sample.allSatisfy(\.isFinite) else {
            missing += 1
            return
          }
          for x in sample {
            sum += Double(x)
            count += 1
            low = min(low, x)
            high = max(high, x)
          }
        }
      }
      private var summaries = [String: Summary]()
      package func tensor(
        _ name: String, _ shape: [Int], _ bf16: Bool, _ values: [Float], step: Int? = nil,
        last: Bool = true
      ) {
        summaries[name, default: Summary()].add(values)
        guard last, let sample = summaries.removeValue(forKey: name) else { return }
        let stage = step.map { name + String(format: "_steps_01_to_%02d", $0) } ?? name
        func record(
          _ key: String, _ value: Double?, _ unit: ResutContracts.Unit = .count,
          _ covered: Int? = nil
        ) {
          push(
            Measurement(
              "tensor_" + key, "metal_tensor_metadata", unit, value, stage: stage,
              reason: value == nil ? "No finite sample available." : nil),
            covering: covered ?? step ?? 1)
        }
        record(bf16 ? "dtype_bf16" : "dtype_f32", 1)
        for (i, d) in shape.enumerated() { record("dimension_" + String(i), Double(d)) }
        guard sample.count > 0 else {
          record("mean", nil, .ratio)
          return
        }
        let measured = (step ?? 1) - sample.missing
        record("summary_elements", Double(sample.count), .count, measured)
        record("mean", sample.sum / Double(sample.count), .ratio, measured)
        record("min", Double(sample.low), .ratio, measured)
        record("max", Double(sample.high), .ratio, measured)
        if sample.missing > 0 {
          record("summary_unavailable_steps", Double(sample.missing), .count, sample.missing)
        }
      }
    #endif
    func finish(_ plan: Plan, _ cold: Bool, _ loads: Int) -> [Measurement] {
      let published = uptime()
      var rows = [Measurement]()
      if sampling.telemetry {
        push(
          Measurement("model_cache_hit", "resut_daemon", .count, cold ? 0 : 1, stage: "model_load"))
        push(
          Measurement(
            "shader_compile_duration_ns", "mpsgraph", .nanoseconds, nil, stage: "model_load",
            reason: "Graph compilation does not expose separate shader compilation times."))
        for (metric, value) in [
          ("resident_weights_bytes", plan.resident_bytes),
          ("activation_allowance_bytes", plan.activation_bytes),
          ("estimated_peak_bytes", plan.peak_bytes),
          ("estimated_headroom_bytes", plan.headroom_bytes),
          ("retained_other_model_bytes", plan.retained),
          ("unloaded_other_model_bytes", plan.other - plan.retained),
        ] {
          rows.append(
            Measurement(
              metric, "admission_plan", .bytes, Double(value), aggregation: .high_water,
              reason: "Resident weights and shape-dependent workspace with a safety margin."))
        }
        func host(
          _ name: String, _ source: String, _ unit: ResutContracts.Unit, _ value: Int?,
          peak: Bool = false
        ) {
          if value == nil { failures += 1 }
          rows.append(
            Measurement(
              name, source, unit, value.map(Double.init),
              aggregation: peak ? .high_water : .instant, clock: .host_monotonic,
              reason: value == nil ? "Host counter unavailable." : nil))
        }
        var pressure: UInt32 = 0
        var n = 4
        let ok = sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &n, nil, 0) == 0
        host("os_memory_pressure_level", "macos_sysctl", .count, ok ? Int(pressure) : nil)
        var swap = xsw_usage()
        n = MemoryLayout.size(ofValue: swap)
        let read = sysctlbyname("vm.swapusage", &swap, &n, nil, 0) == 0
        host("os_swap_used_bytes", "macos_sysctl", .bytes, read ? Int(swap.xsu_used) : nil)
        var usage = rusage()
        let success = getrusage(RUSAGE_SELF, &usage) == 0
        host(
          "process_peak_rss_bytes", "macos_getrusage", .bytes, success ? usage.ru_maxrss : nil,
          peak: true)
        host("model_loads", "daemon", .count, loads)
      }
      if sampling.profiling {
        push(
          Measurement(
            "residency_" + plan.decision, "execution_plan",
            .count, 1))
        push(
          Measurement(
            "model_cache_hit", "execution_plan", .count, cold ? 0 : 1, stage: "model_load"))
        push(
          Measurement(
            "kernel_device_duration_ns", "metal", .nanoseconds, nil,
            reason: "Command-buffer intervals do not isolate individual kernels."))
        push(
          Measurement(
            "allocation_lifetime_ns", "metal", .nanoseconds, nil,
            reason: "Metal reports aggregate allocations."))
      }
      if sampling.diagnostics {
        push(
          Measurement(
            "tensor_reference_delta", "resut_pipeline", .ratio, nil,
            reason: "The daemon has no comparison reference."))
      }
      duration("run", published - start)
      if failures > 0 { Self.log.warning("Host measurement unavailable") }
      rows += events
      rows.append(
        Measurement("collector_dropped_events", "resut_observability", .count, Double(dropped)))
      rows.append(
        Measurement("collector_failures", "resut_observability", .count, Double(failures)))
      return rows
    }
  }
#else
  package enum Trace {}
#endif

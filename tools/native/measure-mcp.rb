# Run from the checkout root under lockf -n -k "$RESUT_GPU_LOCK".
require "digest"
require "fileutils"
require "json"
require "open3"

class McpClient
  def initialize(binary, *roots)
    @input, @output, @process = Open3.popen2(binary, *roots)
    @id = 0
    agreement = rpc("initialize", {
      protocolVersion: "2025-11-25", capabilities: {},
      clientInfo: {name: "resut-overhead-harness", version: "1"}
    })
    raise "unexpected protocol" unless agreement.fetch("protocolVersion") == "2025-11-25"

    write(jsonrpc: "2.0", method: "notifications/initialized")
  end

  def rpc(method, params)
    @id += 1
    write(jsonrpc: "2.0", id: @id, method: method, params: params)
    line = @output.gets
    raise "MCP closed stdout" unless line

    reply = JSON.parse(line)
    raise "unexpected RPC ID" unless reply.fetch("id") == @id

    reply.fetch("result")
  end

  def tool(name, arguments)
    response = rpc("tools/call", {name: name, arguments: arguments})
    result = response.fetch("structuredContent")
    raise "MCP tool failed: #{result.fetch("code")}" if response.fetch("isError")

    result
  end

  def kill
    Process.kill("KILL", @process.pid)
    raise "MCP did not terminate by SIGKILL" unless @process.value.termsig == Signal.list.fetch("KILL")
  end

  def close
    @input.close
    @output.close
    @process.value
  end

  private

  def write(message)
    @input.puts(JSON.generate(message))
    @input.flush
  end
end

def monotonic
  Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
end

def command(*args)
  text, status = Open3.capture2(*args)
  raise "command failed: #{File.basename(args.first)} #{args[1]}" unless status.success?

  text
end

def receipt(path, data)
  File.open(path, "a") { |file| file.puts(JSON.generate(data)) }
end

def snapshot(cli, evidence, job)
  folder = File.join(evidence, job)
  FileUtils.mkdir_p(folder, mode: 0o700)
  staging = File.join(folder, ".job.json")
  bytes = command(cli, "job", "status", job, "--json")
  data = JSON.parse(bytes).fetch("reply").fetch("job")
  raise "missing succeeded job" unless data.fetch("job_id") == job && data.fetch("state") == "succeeded"

  File.write(staging, bytes)
  File.rename(staging, File.join(folder, "job.json"))
end

def run_generation(cli, request, footprint, expected_png)
  started = monotonic
  response = command(cli, "generate", "--request", request, "--json")
  elapsed = monotonic - started
  result = JSON.parse(response)
  peak = Integer(command(footprint, File.join(ENV.fetch("RESUT_RUNTIME_ROOT"), "s")))
  engine = result.fetch("engine")
  unless engine.fetch("variant") == "observable" && engine.fetch("features").sort == %w[profiling telemetry] &&
      !engine.fetch("dirty")
    raise "expected a clean Observable build with telemetry and profiling"
  end
  outcome = result.fetch("outcome")
  png = outcome.fetch("outputs").fetch(0).fetch("sha256")
  raise "PNG differs from the accepted G7b workload" unless png == expected_png

  {
    job_id: result.fetch("job_id"), wall_ns: elapsed, daemon_peak_bytes: peak,
    png_sha256: png, engine: engine, measurements: outcome.fetch("measurements")
  }
end

def with_daemon(cli, folder)
  FileUtils.mkdir_p(folder, mode: 0o700)
  ENV["RESUT_RUNTIME_ROOT"] = File.join(folder, "r")
  ENV["RESUT_DATA_ROOT"] = File.join(folder, "data")
  command(cli, "start", "--json")
  begin
    yield
  ensure
    command(cli, "stop", "--json")
  end
end

def measure_block(base, block, mode, cli, mcp, request, footprint, expected_png)
  folder = File.join(base, block)
  evidence = File.join(folder, "evidence")
  records = File.join(folder, "trials.jsonl")
  FileUtils.mkdir_p(evidence, mode: 0o700)
  lock = Mutex.new
  latest = nil
  stop = false
  cycles = 0
  active_ns = 0
  reader = nil
  rows = []
  with_daemon(cli, folder) do
    client = McpClient.new(mcp, "--engine-root", "engine", evidence) unless mode == :control
    begin
      cold = run_generation(cli, request, footprint, expected_png)
      snapshot(cli, evidence, cold.fetch(:job_id))
      receipt(records, cold.merge(phase: "cold", mode: mode))
      if mode == :active
        latest = cold.fetch(:job_id)
        started = monotonic
        reader = Thread.new do
          until lock.synchronize { stop }
            cycle = monotonic
            job = lock.synchronize { latest }
            args = {root: "engine", entry: job}
            run = client.tool("inspect_run", args)
            metrics = client.tool("list_metrics", args.merge(stage: "denoising_step_01"))
            raise "uncorrelated MCP result" unless run.fetch("job_id") == job && metrics.fetch("entry") == job
            raise "stage measurements unavailable" if metrics.fetch("measurements").empty?

            cycles += 1
            remaining = 100_000_000 - (monotonic - cycle)
            sleep(remaining / 1e9) if remaining.positive?
          end
        ensure
          active_ns = monotonic - started
        end
      end
      5.times do |index|
        result = run_generation(cli, request, footprint, expected_png)
        snapshot(cli, evidence, result.fetch(:job_id))
        lock.synchronize { latest = result.fetch(:job_id) }
        receipt(records, result.merge(phase: "warm", trial: index + 1, mode: mode))
        rows << result
      end
    ensure
      lock.synchronize { stop = true }
      begin
        reader&.value
      ensure
        client&.close
      end
    end
  end
  raise "active query loop did not run" if mode == :active && cycles.zero?

  mcp_stats = {block: block, mode: mode, query_cycles: cycles, active_ns: active_ns}
  receipt(File.join(base, "query-load.jsonl"), mcp_stats)
  puts JSON.generate(mcp_stats)
  rows
end

def median(values)
  sorted = values.sort
  high = sorted.length / 2
  sorted.length.odd? ? sorted[high] : (sorted[high - 1] + sorted[high]) / 2.0
end

def compare(base, mode, control, treatment)
  fields = {}
  [:wall_ns, :daemon_peak_bytes].each do |metric|
    a = median(control.map { |sample| sample.fetch(metric) })
    b = median(treatment.map { |sample| sample.fetch(metric) })
    fields[metric] = {control: a, treatment: b, percent: (b.to_f / a - 1) * 100}
  end
  row = {mode: mode, metrics: fields}
  receipt(File.join(base, "comparison.jsonl"), row)
  puts JSON.generate(row)
  time = fields.fetch(:wall_ns).fetch(:percent)
  memory = fields.fetch(:daemon_peak_bytes).fetch(:percent)
  applicable = mode == :idle ? time.abs <= 2 && memory.abs <= 2 : time <= 3 && memory <= 2
  abort "predeclared #{mode} MCP overhead threshold exceeded" unless applicable
end

def kill_test(base, cli, mcp, request, expected_png)
  folder = File.join(base, "kill")
  evidence = File.join(folder, "evidence")
  FileUtils.mkdir_p(evidence, mode: 0o700)
  job = nil
  with_daemon(cli, folder) do
    client = McpClient.new(mcp, "--engine-root", "engine", evidence)
    begin
      submission = command(cli, "generate", "--detach", "--request", request, "--json")
      job = JSON.parse(submission).fetch("job_id")
      deadline = monotonic + 10_000_000_000
      loop do
        raw = command(cli, "job", "status", job, "--json")
        state = JSON.parse(raw).fetch("reply").fetch("job").fetch("state")
        break if state == "running"
        raise "job was not observed running" if state != "queued" || monotonic >= deadline
      end
      client.kill
      result = JSON.parse(command(cli, "job", "wait", job, "--json"))
      png = result.fetch("outcome").fetch("outputs").fetch(0).fetch("sha256")
      raise "job result changed after MCP death" unless png == expected_png

      snapshot(cli, evidence, job)
      receipt(File.join(base, "kill.jsonl"), {job_id: job, signaled_while: "running", png_sha256: png})
    ensure
      client.close
    end
  end
  [evidence, job]
end

def offline_test(base, mcp, evidence, job)
  external = File.expand_path("build/g7c-external")
  client = McpClient.new(mcp, "--engine-root", "engine", evidence,
    "--bundle-root", "g8a-klein", File.join(external, "g8a-klein"),
    "--bundle-root", "g8a-z-image", File.join(external, "g8a-z-image"),
    "--bundle-root", "g7b-klein-minimal", File.join(external, "g7b-klein-minimal"))
  begin
    listed = client.rpc("tools/list", {}).fetch("tools")
    raise "unexpected tools" unless listed.map { |tool| tool.fetch("name") } ==
      %w[list_runs inspect_run list_stages list_metrics list_artifacts]
    raise "mutating tool" unless listed.all? { |tool| tool.fetch("annotations").fetch("readOnlyHint") }

    engine = client.tool("inspect_run", {root: "engine", entry: job})
    raise "missing completed Engine evidence" unless engine.fetch("state") == "succeeded"
    receipt(File.join(base, "offline.jsonl"), {tools: listed.map { |tool| tool.fetch("name") }, engine: engine})
    %w[g8a-klein g8a-z-image g7b-klein-minimal].each do |root|
      list = client.tool("list_runs", {root: root, limit: 50}).fetch("runs")
      raise "invalid external catalog" unless list.size == 28 && list.none? { |row| row.key?("error") }

      args = {root: root, entry: "trial-2"}
      manifest = client.tool("inspect_run", args)
      metric = client.tool("list_metrics", args.merge(metric: "wall_time")).fetch("measurements").fetch(0)
      artifact = client.tool("list_artifacts", args).fetch("artifacts").fetch(0)
      raise "bundle artifact not verified" unless artifact.fetch("integrity") == "verified"

      receipt(File.join(base, "offline.jsonl"), {run: manifest, wall_time: metric, output: artifact})
    end
  ensure
    client.close
  end
end

abort "usage: ruby tools/native/measure-mcp.rb OUTPUT_NAME OBSERVABLE_BIN_DIR ACCEPTED_PNG_SHA256" unless
  ARGV.size == 3 && ARGV[0].match?(/\A[A-Za-z0-9_-]+\z/) && ARGV[2].match?(/\A[a-f0-9]{64}\z/)
abort "set RESUT_GPU_LOCK and invoke this program through lockf" unless File.file?(ENV.fetch("RESUT_GPU_LOCK"))

File.umask(0o077)
base = File.expand_path("build/#{ARGV[0]}")
Dir.mkdir(base, 0o700)
bins = File.realpath(ARGV[1])
cli = File.join(bins, "resut")
mcp = File.join(bins, "resut-mcp")
ENV["RESUT_MODEL_STORE_ROOT"] = File.realpath("build/g6a-model-store")
ENV.delete("RESUT_MEMORY_BUDGET_BYTES")
ENV["RESUT_TELEMETRY"] = "1"
ENV["RESUT_PROFILING"] = "1"
ENV["RESUT_DIAGNOSTICS"] = "0"
ENV["RESUT_TRACE_EVERY"] = "1"
ENV["RESUT_TRACE_CAPACITY"] = "128"
footprint = File.join(base, "footprint")
command("clang", "-std=c17", "-D_DARWIN_C_SOURCE", "-Wall", "-Wextra", "-Werror",
  "tools/native/daemon-footprint.c", "-o", footprint)
request = File.join(base, "request.json")
payload = JSON.parse(File.read("tests/fixtures/g5c/pear.json")).merge("width" => 512, "height" => 512)
File.write(request, JSON.generate(payload))
receipt(File.join(base, "build.jsonl"), {
  cli_sha256: Digest::SHA256.file(cli).hexdigest,
  mcp_sha256: Digest::SHA256.file(mcp).hexdigest,
  daemon_sha256: Digest::SHA256.file(File.join(bins, "resutd")).hexdigest
})
[:idle, :active].each do |mode|
  control, treatment = [], []
  [:control, mode, mode, :control].each_with_index do |arm, index|
    rows = measure_block(base, "#{mode}-#{index + 1}", arm, cli, mcp, request, footprint, ARGV[2])
    (arm == :control ? control : treatment).concat(rows)
  end
  compare(base, mode, control, treatment)
end
evidence, job = kill_test(base, cli, mcp, request, ARGV[2])
offline_test(base, mcp, evidence, job)

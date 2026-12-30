# Public CLI measurements on the reference Mac. The caller owns the GPU lock.
require "digest"
require "fileutils"
require "json"
require "open3"
require "tmpdir"

module Q4
  MODEL = "Qwen/Qwen-Image-2.1"
  REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
  TURBO_MODEL = "Qwen/Qwen-Image-2.1-Turbo"
  TURBO_REVISION = "fc13ba1986fcb905854dc8de2f52eee395f49b5b"
  TURBO_VAE_BF16_BYTES = 506_140_968
  SQUARE = "A front-facing photograph of one adult potter in a red apron behind a wooden counter. Both hands rest flat on the counter, one on each side of a single tall blue vase. A small yellow bowl is at the far left. Straight rows of white square tiles cover the wall from edge to edge."
  WIDE = "Wide side view of exactly two adult cyclists riding to the right, one in red on the left and one in blue on the right, separated by open space. Both riders are fully visible from head to shoes, each with hands on the handlebars and feet on the pedals. Four round wheels touch the road. A continuous railing and a long brick facade with evenly spaced windows span the frame."
  TALL = "Vertical full-length portrait of one adult violinist standing in a tall arched doorway. Her left hand holds the neck of a single brown violin under her chin and her right hand holds the bow. Both black shoes are visible on the checkered floor. Straight columns frame the figure from base to capital."
  SIZES = {
    "256x256" => "One green pear with a dark stem on a round white plate, centered on a blue checkered cloth. Overhead photograph.",
    "1280x736" => WIDE, "1024x1024" => SQUARE, "1536x1024" => WIDE,
    "1920x1088" => WIDE, "1440x2560" => TALL, "2560x1440" => WIDE,
    "2048x2048" => SQUARE,
    # Same tokenizer boundary as the pinned CPU test, including eight delimiters.
    "long" => " a" * 8183
  }.freeze

  def self.request(name, turbo: false, prompt: SIZES.fetch(name))
    w, h = (name == "long" ? "2048x2048" : name).split("x").map(&:to_i)
    raise "invalid Qwen geometry" unless [w, h].all? { |s| (256..2560).cover?(s) && s % 32 == 0 } && w*h <= 4_194_304
    { "request_revision" => 1, "task" => "text_to_image", "profile" => "reference",
      "model" => turbo ? TURBO_MODEL : MODEL, "revision" => turbo ? TURBO_REVISION : REVISION, "prompt" => prompt,
      "width" => w, "height" => h, "seed" => "000000000000002a",
      "parameters" => { "steps" => turbo ? 8 : 40, "precision" => "bf16" } }
  end

  def self.metrics(outcome, request)
    raise "generation failed" unless outcome.fetch("state") == "succeeded"
    settings = outcome.fetch("effective_settings")
    %w[model revision seed width height profile].each do |key|
      raise "unexpected #{key}" unless settings.fetch(key) == request.fetch(key)
    end
    n = settings.fetch("steps")
    raise "wrong step count" unless n == request["parameters"].fetch("steps", 9)
    rows = outcome.fetch("measurements")
    metrics = {}
    stages = {}
    rows.each do |row|
      key = row.fetch("metric")
      value = row.dig("observation", "value")
      if key == "stage_duration_ns"
        stage = row.fetch("stage")
        raise "duplicate stage #{stage}" if stages.key?(stage)
        stages[stage] = value / 1e9
      elsif value
        metrics[key] = value
      end
    end
    %w[estimated_peak_bytes resident_weights_bytes activation_allowance_bytes
       retained_other_model_bytes unloaded_other_model_bytes mlx_active_bytes
       mlx_cache_bytes mlx_peak_bytes model_cache_hit process_peak_rss_bytes].each { |k| metrics.fetch(k) }
    raise "missing measurements" unless metrics.fetch("collector_dropped_events") == 0 && metrics.fetch("collector_failures") == 0
    %w[run text_encoder vae pixels png].each { |s| stages.fetch(s) }
    # Older Z-Image builds timed the terminal zero-length Euler step.
    if request["model"] == "Tongyi-MAI/Z-Image-Turbo" && n > 1 &&
       !stages.key?(format("denoising_step_%02d", n))
      n -= 1
    end
    steps = (1..n).map { |i| stages.fetch(format("denoising_step_%02d", i)) }
    metrics["stage_seconds"] = stages
    metrics["mean_step_seconds"] = steps.sum / n
    metrics["step_1_seconds"] = steps.first
    metrics["mean_later_step_seconds"] = steps.drop(1).sum / (n - 1) if n > 1
    metrics["text_seconds"] = stages.fetch("text_encoder")
    metrics["total_seconds"] = stages.fetch("run")
    if [MODEL, TURBO_MODEL].include?(request["model"])
      turbo = request["model"] == TURBO_MODEL
      vae = settings.fetch("precision").find { |row| row.fetch("component") == "vae" }
      raise "wrong VAE precision" unless vae.fetch("arithmetic") == "f32" &&
        vae.fetch("weights") == (turbo ? "bf16" : "f32")
      raise "wrong active weight charge" unless metrics.fetch("resident_weights_bytes") == 30_379_334_224
      widening = turbo ? TURBO_VAE_BF16_BYTES : 0
      # Invert the Q3 admission formula to verify the actual retained length.
      extra = metrics["activation_allowance_bytes"].to_i - 1_245_708_288 - (512 << 20) - widening -
              2560 * request["width"] * request["height"]
      tokens, remainder = extra.divmod(768 << 10)
      raise "invalid prompt charge" unless remainder.zero? && (1..8191).cover?(tokens)
      metrics["retained_tokens"] = tokens
    end
    metrics
  end

  class Run
    attr_reader :root

    def initialize
      abort "Set RESUT_GPU_TESTS=1 and hold the shared lock" unless ENV["RESUT_GPU_TESTS"] == "1"
      @cli = File.realpath(ENV.fetch("RESUT_CANDIDATE_CLI"))
      File.umask(0077)
      FileUtils.mkdir_p("build/q4")
      @root = Dir.mktmpdir("run-", File.realpath("build/q4"))
      puts "Results in #{@root}"
      @env = { "RESUT_RUNTIME_ROOT" => "#{root}/r", "RESUT_DATA_ROOT" => "#{root}/data",
               "RESUT_MODEL_STORE_ROOT" => "#{root}/store", "RESUT_TELEMETRY" => "1",
               "RESUT_TRACE_EVERY" => "1", "RESUT_TRACE_CAPACITY" => "128",
               "RESUT_MEMORY_BUDGET_BYTES" => nil, "RESUT_CPU_ONLY" => nil }
    end

    def cli(file, *args, exit_code: 0)
      stdout, stderr, status = Open3.capture3(@env, @cli, *args, "--json")
      File.write(file, stdout)
      raise "#{args.first} exited #{status.exitstatus}: #{stderr} (see #{file})" unless status.exitstatus == exit_code
      JSON.parse(stdout)
    end

    def serve
      build = cli("#{root}/build.json", "--version")
      raise "use the Standard release build" unless build["variant"] == "standard" && build["profile"] == "release"
      @pid = Process.spawn(@env, File.join(File.dirname(@cli), "resutd"), "--serve-local",
                           out: "#{root}/daemon.log", err: [:child, :out])
      ready = 300.times.any? do
        out, status = Open3.capture2(@env, @cli, "status", "--json", err: File::NULL)
        up = status.success? && JSON.parse(out)["state"] == "ready"
        sleep 0.1 unless up
        up
      end
      raise "daemon not ready" unless ready
      yield self
    ensure
      if @pid
        begin
          cli("#{root}/stop.json", "stop")
        rescue StandardError
          Process.kill("TERM", @pid) rescue nil
          raise
        ensure
          Process.wait(@pid)
        end
        raise "daemon exited abnormally" unless $?.success?
      end
    end

    def events(path)
      File.open("#{root}/cancel-events.jsonl", "w") do |log|
        IO.popen(@env, [@cli, "generate", "--request", path, "--events", "jsonl"]) do |io|
          io.each_line do |line|
            log.write(line)
            yield JSON.parse(line)
          end
        end
        raise "expected cancellation exit 6" unless $?.exitstatus == 6
      end
    end

    def generate(label, request)
      dir = "#{root}/#{label}"
      Dir.mkdir(dir)
      path = "#{dir}/request.json"
      File.write(path, JSON.generate(request))
      inspect = cli("#{dir}/inspect.json", "model", "inspect", request["model"], "--revision", request["revision"])
      modes = inspect.fetch("reply").fetch("model").fetch("installed_precisions")
      raise "expected verified cache BF16" unless modes.any? { |m| m["precision"] == "bf16" && m["source"] == "hugging_face_cache" && %w[available resident].include?(m["state"]) }
      start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      begin
        outcome = cli("#{dir}/result.json", "generate", "--request", path).fetch("outcome")
      ensure
        wall = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start
        footprint, status = Open3.capture2e("vmmap", "-summary", @pid.to_s)
        File.write("#{dir}/footprint.txt", footprint)
      end
      data = Q4.metrics(outcome, request)
      data["cli_seconds"] = wall
      data["physical_footprint"] = footprint[/^Physical footprint:\s+(\S+)/, 1]
      data["peak_physical_footprint"] = footprint[/^Physical footprint \(peak\):\s+(\S+)/, 1]
      artifact = outcome.fetch("outputs").fetch(0)
      id = artifact.fetch("id")
      cli("#{dir}/export.json", "artifact", "export", id, "--directory", dir)
      png = "#{dir}/result.png"
      File.rename("#{dir}/#{id}.png", png)
      data["png_sha256"] = Digest::SHA256.file(png).hexdigest
      File.write("#{dir}/metrics.json", JSON.pretty_generate(data))
      puts "#{label} #{JSON.generate(data.reject { |k, _| k == 'stage_seconds' })}"
      raise "missing physical footprint" unless status.success? && data["physical_footprint"] && data["peak_physical_footprint"]
      raise "PNG hash mismatch" unless data["png_sha256"] == artifact.fetch("sha256")
      header = File.binread(png, 24)
      raise "invalid PNG" unless header.start_with?("\x89PNG\r\n\x1a\n".b) && header[16,8].unpack("NN") == request.values_at("width","height")
      raise "peak outside plan or default budget" unless 0 < data["mlx_peak_bytes"] && data["mlx_peak_bytes"] <= data["estimated_peak_bytes"] && data["estimated_peak_bytes"] <= 48 << 30
      data
    end
  end
end

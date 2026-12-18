# Select licenses from the normal and build graphs of the packaged binaries.
def notices(payload, selection, native = nil)
  packages = JSON.parse(capture('cargo', 'metadata', '--locked', '--offline',
    '--filter-platform', TARGET, '--format-version', '1')).fetch('packages')
  tree = capture('cargo', 'tree', '--locked', '--offline', '--target', TARGET,
    '-e', 'normal,build', '--prefix', 'none', *selection)
  included = tree.lines.map { |line| line.split.take(2).join(' ') }.uniq
  rows = packages.select do |item|
    item['source'] && included.include?("#{item.fetch('name')} v#{item.fetch('version')}")
  end.sort_by { |item| [item.fetch('name'), item.fetch('version')] }.map do |item|
    identifier = "#{item.fetch('name')}-#{item.fetch('version')}"
    base = File.dirname(item.fetch('manifest_path'))
    paths = Dir.glob(File.join(base, '{LICENSE,LICENCE,COPYING,NOTICE,COPYRIGHT}*'), File::FNM_CASEFOLD)
    paths << File.join(base, item['license_file']) if item['license_file']
    if identifier.start_with?('mlx-sys-')
      # The crate vendors the pinned MLX C wrapper.
      paths.concat(Dir.glob(File.join(base, 'src', '**', '{LICENSE,NOTICE}*')))
    end
    case item.fetch('name')
    when 'onig_sys'
      paths << File.join(base, 'oniguruma', 'COPYING')
    when 'regex-syntax'
      paths << File.join(base, 'src', 'unicode_tables', 'LICENSE-UNICODE')
    end
    if identifier.match?(/\A(?:mlx-rs|mlx-macros|mlx-internal-macros)-0\.34\.0\z/) || identifier == 'mlx-sys-0.7.0'
      Dir.glob('docs/provenance/licenses/mlx-rs/LICENSE-*').sort.each do |path|
        install(path, File.join(payload, 'licenses', identifier, File.basename(path)))
      end
    else
      abort "missing packaged license text for #{identifier}" unless paths.any? { |path| File.file?(path) }
    end
    license = item['license'] || item['license_file']
    abort "missing license declaration for #{identifier}" unless license
    paths.uniq.sort.each do |path|
      install(path, File.join(payload, 'licenses', identifier, path.delete_prefix("#{base}/"))) if File.file?(path)
    end
    "| #{identifier} | #{license} |"
  end
  if native
    versions = File.readlines('tools/native/inputs.lock').reject { |line| line.start_with?('#') }
      .to_h { |line| line.split.take(2) }
    {'mlx' => ['MIT', 'LICENSE'], 'fmt' => ['MIT', 'LICENSE'],
     'json' => ['MIT', 'LICENSE.MIT'], 'gguflib' => ['MIT', 'LICENSE'],
     'metal_cpp' => ['Apache-2.0', 'LICENSE.txt']}.each do |name, (license, file)|
      install(File.join(native, name, file), File.join(payload, 'licenses', name, file))
      rows << "| #{name} #{versions.fetch(name)} | #{license} |"
    end
    rows.concat([
      '| mlx-c 0.7.0 (bundled by mlx-sys) | MIT |',
      "| Oniguruma 6.9.10 (bundled by onig_sys) | BSD-2-Clause |",
      '| Unicode tables (bundled by regex-syntax) | Unicode data license (supplied text) |',
      '| SQLite 3.50.2 (bundled by libsqlite3-sys) | Public domain, per upstream declaration |'
    ])
  end
  File.write(File.join(payload, 'THIRD_PARTY_NOTICES.md'), <<~TEXT)
    # Third-party notices

    Native dynamic system libraries are provided by macOS. This package includes
    the Engine's MIT license and the license files supplied by the Rust and native
    build inputs listed below. No model weights are distributed.

    | Component | Declared license |
    | --- | --- |
    #{rows.join("\n")}
  TEXT
end


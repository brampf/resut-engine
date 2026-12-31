// Spike: does a GPU read of a file mapping leave file pages or private copies?
// usage: main private|shared FILE GB
import Darwin
import Foundation
import Metal
func vm() -> (wired: Double, file: Double, anon: Double, comp: Double, cow: UInt64) {
  var s = vm_statistics64()
  var n = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / 4)
  _ = withUnsafeMutablePointer(to: &s) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &n) } }
  let g = Double(getpagesize()) / 1e9
  return (Double(s.wire_count) * g, Double(s.external_page_count) * g, Double(s.internal_page_count) * g, Double(s.compressor_page_count) * g, s.cow_faults)
}
func footprint() -> (Double, Double) {
  var u = rusage_info_v4()
  _ = withUnsafeMutablePointer(to: &u) { $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) } }
  return (Double(u.ri_phys_footprint) / 1e9, Double(u.ri_resident_size) / 1e9)
}
let a = CommandLine.arguments
let start = vm()
func show(_ s: String) {
  let v = vm(), f = footprint()
  print(String(format: "%@ %@: wired %+.1f file %+.1f anon %+.1f comp %+.1f cow %+.1fGB | footprint %.1f rss %.1f", a[1], s, v.wired - start.wired, v.file - start.file, v.anon - start.anon, v.comp - start.comp, Double(v.cow - start.cow) * Double(getpagesize()) / 1e9, f.0, f.1))
}
let fd = open(a[2], O_RDONLY)
var st = stat(); fstat(fd, &st)
let len = min(Int(st.st_size), Int(Double(a[3])! * 1e9)) / 16384 * 16384
let p = mmap(nil, len, PROT_READ, a[1] == "shared" ? MAP_SHARED : MAP_PRIVATE, fd, 0)!
guard p != MAP_FAILED else { fatalError("mmap") }
let dev = MTLCreateSystemDefaultDevice()!
let lib = try dev.makeLibrary(source: """
#include <metal_stdlib>
using namespace metal;
kernel void f(device const uint* x [[buffer(0)]], device atomic_uint* o [[buffer(1)]], uint i [[thread_position_in_grid]]) { atomic_fetch_xor_explicit(o, x[ulong(i) * 1024], memory_order_relaxed); }
""", options: nil)
let pipe = try dev.makeComputePipelineState(function: lib.makeFunction(name: "f")!)
let q = dev.makeCommandQueue()!, out = dev.makeBuffer(length: 4)!
var b = dev.makeBuffer(bytesNoCopy: p, length: len, options: .storageModeShared, deallocator: nil)
guard b != nil else { print(a[1], "Metal refused"); exit(1) }
show("mapped")
for k in 1...2 {
  let c = q.makeCommandBuffer()!, e = c.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(b, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
  e.dispatchThreads(MTLSize(width: len / 4096, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); let t = Date(); c.commit(); c.waitUntilCompleted()
  show(String(format: "read %d %.2fs xor %08x %@", k, -t.timeIntervalSinceNow, out.contents().load(as: UInt32.self), c.error.map { "\($0)" } ?? "ok"))
}
sleep(3); show("idle 3s"); b = nil; sleep(1); show("buffer gone"); munmap(p, len); usleep(300_000); show("unmapped")

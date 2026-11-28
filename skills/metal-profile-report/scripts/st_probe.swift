// Minimal Metal compute load for checking whether Shader Timeline records named rows.
import Foundation
import Metal
let source = """
#include <metal_stdlib>
using namespace metal;
kernel void st_probe_busy(device float *out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  float x = float(id) * 1e-6f;
  for (int i = 0; i < 2048; ++i) { x = sin(fma(x, 1.000001f, 0.5f)); }
  out[id] = x;
}
"""
let device = MTLCreateSystemDefaultDevice()!
let pipeline = try! device.makeComputePipelineState(function: try! device.makeLibrary(source: source, options: nil).makeFunction(name: "st_probe_busy")!)
let count = 1 << 20
let buffer = device.makeBuffer(length: count * 4, options: .storageModeShared)!
let queue = device.makeCommandQueue()!
let end = Date().addingTimeInterval(Double(CommandLine.arguments.dropFirst().first ?? "4")!)
var dispatches = 0
while Date() < end {
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(buffer, offset: 0, index: 0)
    encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    dispatches += 1
}
print("dispatches \(dispatches) device \(device.name)")

// Run with xcrun swift scripts/check-metal.swift. No model files or MLX required.
import Darwin
import Metal

func fail(_ message: String) -> Never {
    print(message)
    exit(1)
}

let devices = MTLCopyAllDevices()
print("Metal devices visible to this process: \(devices.count)")
for device in devices {
    print("  \(device.name), recommended working set \(device.recommendedMaxWorkingSetSize >> 20) MiB")
}

guard let device = MTLCreateSystemDefaultDevice() else {
    fail("No default Metal device. Try the same probe in a local Terminal session or use the CPU build.")
}
guard let queue = device.makeCommandQueue(),
      let buffer = device.makeBuffer(length: 256, options: .storageModeShared),
      let command = queue.makeCommandBuffer(),
      let blit = command.makeBlitCommandEncoder() else {
    fail("Cannot create a Metal queue, buffer or encoder on \(device.name).")
}
blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0x5a)
blit.endEncoding()
command.commit()
command.waitUntilCompleted()
guard command.status == .completed else {
    fail("Metal command failed: \(String(describing: command.error))")
}
let bytes = UnsafeRawBufferPointer(start: buffer.contents(), count: buffer.length)
guard bytes.allSatisfy({ $0 == 0x5a }) else { fail("Metal buffer readback failed.") }
print("Metal command and shared memory readback passed on \(device.name).")

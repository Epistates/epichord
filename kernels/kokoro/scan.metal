// Persistent bidirectional recurrence. One threadgroup per direction.
// Double-buffer hidden state in shared memory, and keep cell state in registers.
const uint d = threadgroup_position_in_grid.x;
const uint j = thread_position_in_threadgroup.x;
const uint n = proj_shape[0];
threadgroup float hidden[512];
hidden[j] = 0;
float cell = 0;
const device float4 *w = reinterpret_cast<const device float4 *>(weights) + d * 65536 + j;
for (uint t = 0; t < n; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = (t & 1) << 8;
    float4 a = 0, b = 0, c = 0, e = 0;
    #pragma unroll 4
    for (uint k = 0; k < 256; k += 4) {
        a = metal::fma(w[k * 256], hidden[offset + k], a);
        b = metal::fma(w[(k + 1) * 256], hidden[offset + k + 1], b);
        c = metal::fma(w[(k + 2) * 256], hidden[offset + k + 2], c);
        e = metal::fma(w[(k + 3) * 256], hidden[offset + k + 3], e);
    }
    uint frame = d ? n - 1 - t : t;
    uint x = frame * 2048 + d * 1024 + j;
    float4 v = (a + b) + (c + e) + float4(proj[x], proj[x + 256], proj[x + 512], proj[x + 768]);
    float3 gates = 1.0f / (1.0f + metal::exp(-v.xyw));
    // tanh has saturated at this magnitude in float32. Bounding its input
    // avoids non-finite results on extreme gates in the prosody network.
    cell = gates.y * cell + gates.x * metal::tanh(metal::clamp(v.z, -10.0f, 10.0f));
    float y = gates.z * metal::tanh(metal::clamp(cell, -10.0f, 10.0f));
    hidden[256 - offset + j] = y;
    history[frame * 512 + d * 256 + j] = y;
}

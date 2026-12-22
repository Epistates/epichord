// Kokoro predicts 11 nonnegative-frequency bins at 5-sample hops.
// A tile reconstructs 32 hops. Cache its 35 contributing spectra once.
// All 160 threads participate in the barrier, even in the last tile.
const uint lane = thread_position_in_threadgroup.x;
const uint tile = threadgroup_position_in_grid.x * 32;
const uint length = magnitude_shape[2];
threadgroup float2 spectrum[11 * 35];
for (uint i = lane; i < 11 * 35; i += 160) {
    const uint frame = tile + i % 35 - 1;
    const uint src = (i / 35) * length + frame;
    float2 value = 0;
    if (frame < length) {
        const float p = phase[src];
        value = float(magnitude[src]) * float2(metal::cos(p), metal::sin(p));
    }
    spectrum[i] = value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint sample = tile * 5 + lane;
if (sample >= (length - 1) * 5) return;
const uint offset = lane / 5;
float sum = 0, divisor = 0;
#pragma unroll
for (uint overlap = 0; overlap < 4; ++overlap) {
    uint t = (3 - overlap) * 5 + lane % 5;
    uint frame = tile + offset + overlap - 1;
    if (frame >= length) continue;
    float amplitude = 0;
    #pragma unroll
    for (uint bin = 0; bin < 11; ++bin) {
        const float2 z = spectrum[bin * 35 + offset + overlap];
        const uint idx = 2 * (t * 11 + bin);
        amplitude += metal::dot(z, float2(basis[idx], basis[idx + 1]));
    }
    float w = window[t];
    sum = metal::fma(amplitude, w, sum);
    divisor = metal::fma(w, w, divisor);
}
audio[sample] = sum / divisor;

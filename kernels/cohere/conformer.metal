// Batch one. Four neighboring frames share a channel's K depthwise weights
// (K odd). Contiguous channels across lanes, no im2col or halo allocation.
const uint channel = thread_position_in_grid.x;
const uint first = thread_position_in_grid.y * 4;
const uint frames = signal_shape[1];
float4 acc = 0;
#pragma unroll
for (int tap = 0; tap < K; ++tap) {
    uint t = first + tap - K / 2;
    float w = float(weights[tap * C + channel]);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        if (t + j < frames) {
            acc[j] = metal::fma(w, float(signal[(t + j) * C + channel]), acc[j]);
        }
    }
}
// Keep the checkpoint's intermediate precision boundaries.
#pragma unroll
for (uint j = 0; j < 4; ++j) {
    if (first + j < frames) {
        T v = T(acc[j]) + bias[channel];
        v = (v - mean[channel]) * inv[channel];
        v = gamma[channel] * v + beta[channel];
        out[(first + j) * C + channel] = v * T(1.0f / (1.0f + metal::exp(-float(v))));
    }
}

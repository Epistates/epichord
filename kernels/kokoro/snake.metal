// Fuse instance normalization, the affine speaker transform and Snake.
// Retain channels-last storage for the next dilated convolution.
#ifdef EPICHORD_WINDOWS
// Write the halo and any incomplete final group directly into the output.
// Grid coordinates are channel, padded row, and residue modulo dilation.
const uint ch = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint phase = thread_position_in_grid.z;
const uint frames = uint(x_shape[1]);
const uint padded = (frames + D - 1) / D + 2 * PAD;
const uint gid = (phase * padded + row) * C + ch;
const uint frame = (row - PAD) * D + phase;
if (row < PAD || frame >= frames) {
    y[gid] = 0.0f;
    return;
}
const uint src = frame * C + ch;
#else
const uint gid = thread_position_in_grid.x;
const uint ch = gid % C;
const uint src = gid;
#endif
const float inv = 1.0f / float(x_shape[1]);
const float mean = stats[ch] * inv;
const float variance = metal::max(0.f, stats[C + ch] * inv - mean * mean);
const float norm = (x[src] - mean) * metal::rsqrt(variance + 1e-5f);
const float a = alpha[ch];
const float v = metal::fma(norm, 1.f + affine[ch], affine[C + ch]);
const float s = metal::sin(a * v);
y[gid] = v + s * s / a;

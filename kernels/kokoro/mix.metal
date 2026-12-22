// Each projected frame contributes two consecutive blocks of R rows.
// Gather just the two contributions to this (cropped) output sample.
const uint ch = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint gid = t * C + ch;
if (t < LEAD) {
    // The final stage prepends a zero after bias, before adding noise.
    mixed[gid] = noise[gid];
    return;
}
const uint pos = t - LEAD + R / 2;
const uint block = pos / R;
const uint offset = (pos % R) * C + ch;
const uint frames = uint(projected_shape[1]);
const float current = block < frames ? projected[(2 * block) * R * C + offset] : 0.f;
const float previous = block > 0 ? projected[(2 * block - 1) * R * C + offset] : 0.f;
mixed[gid] = ((current + previous) + bias[ch]) + noise[gid];

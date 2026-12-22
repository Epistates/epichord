// One SIMD group per query or key head of D = 4 * Q elements (Q <= 32), H heads
// each. Q lanes hold four elements; lane j pairs with lane j + D / 2. All lanes
// take part in the RMS reduction. Packed rows are [q heads, k heads, v heads].
const uint Q = D / 4;
const uint lane = thread_position_in_grid.x & 31;
const uint head = thread_position_in_grid.x >> 5;
const uint t = thread_position_in_grid.y;
const uint frames = packed_shape[1];
const uint src = (t * 3 * H + head) * D + lane;
float4 v = 0;
if (lane < Q) {
    v = float4(packed[src], packed[src + Q], packed[src + 2 * Q], packed[src + 3 * Q]);
}
const float power = metal::simd_sum(metal::dot(v, v));
if (lane >= Q) return;
const float inv = metal::rsqrt(power / float(D) + 2.44140625e-10f);
const uint row = (head / H) * D + lane;
const uint angle = t * D + lane;
const uint dst = (head * frames + t) * D + lane;
#pragma unroll
for (uint i = 0; i < 4; ++i) {
    v[i] = float(T(v[i] * inv) * scale[row + i * Q]);
}
#pragma unroll
for (uint j = 0; j < 2; ++j) {
    const float c = rotation[angle + j * Q];
    const float s = rotation[angle + j * Q + D / 2];
    out[dst + j * Q] = T(v[j] * c - v[j + 2] * s);
    out[dst + j * Q + D / 2] = T(v[j] * s + v[j + 2] * c);
}

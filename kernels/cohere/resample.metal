// One SIMD group per 16 kHz sample. Nearest-edge padding matches MLX Audio.
// Phase tables are padded to a multiple of 32 to avoid a partial-tap path.
const uint gid = thread_position_in_grid.x;
const uint lane = gid & 31;
const uint i = gid >> 5;
const uint phase = (i * DOWN) % UP;
const int first = int((i * DOWN) / UP) - RADIUS;
float sum = 0;
#pragma unroll 4
for (uint k = lane; k < WIDTH; k += 32) {
    int sample = metal::clamp(first + int(k), 0, int(pcm_shape[0]) - 1);
    sum = metal::fma(pcm[sample], fir[phase * WIDTH + k], sum);
}
sum = metal::simd_sum(sum);
if (lane == 0) output[i] = sum;

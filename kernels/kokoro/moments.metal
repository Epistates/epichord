// Each lane walks a short tile of one channel. Adjacent lanes read
// adjacent channels, so the convolution result can stay in NTC order.
const uint ch = thread_position_in_grid.x;
const uint chunk = thread_position_in_grid.y;
const uint T = x_shape[1];
float sum = 0, square = 0;
#pragma unroll 4
for (uint t = chunk * TILE; t < metal::min((chunk + 1) * TILE, T); ++t) {
    const float value = x[t * C + ch];
    sum += value;
    square = metal::fma(value, value, square);
}
moments[chunk * 2 * C + ch] = sum;
moments[chunk * 2 * C + C + ch] = square;

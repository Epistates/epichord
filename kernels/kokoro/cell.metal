// Keep MLX's matrix product and fuse only the elementwise LSTM update.
// Match MLX's symmetric sigmoid and the rounding of separate cell products.
#pragma clang fp contract(off) reassociate(off)
const uint i = thread_position_in_grid.x;
const uint base = (i / 256) * 1024 + (i % 256);
const float3 gates = float3(projected[base], projected[base + 256], projected[base + 768])
                   + float3(recurrent[base], recurrent[base + 256], recurrent[base + 768]);
const float3 tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gates)));
const float3 activation = metal::select(1.0f - tail, tail, gates < 0.0f);
const float candidate = projected[base + 512] + recurrent[base + 512];
const float update = metal::precise::tanh(metal::clamp(candidate, -10.0f, 10.0f));
const float cell = activation.y * previous[i] + activation.x * update;
next_cell[i] = cell;
state[i] = activation.z * metal::precise::tanh(metal::clamp(cell, -10.0f, 10.0f));

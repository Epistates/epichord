// Combine the three residual filters and the following leaky ReLU.
// Preserve the order of the two additions in the MLX graph.
#pragma clang fp contract(off) reassociate(off)
const uint i = thread_position_in_grid.x;
const float mean = ((narrow[i] + medium[i]) + wide[i]) / 3.0f;
activated[i] = metal::max(mean, mean * (FINAL_STAGE ? 0.01f : 0.1f));

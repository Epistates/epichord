// One group per proposed position, 256 lanes over the V-token vocabulary.
// Return -1 for close scores so the caller can retry serially. Propagating
// the runner-up at both levels catches ties within a lane, within a SIMD
// group and across the eight groups.
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_position_in_threadgroup.x;
const uint sid = lane / 32;
float best = -INFINITY, next = -INFINITY;
uint id = 0;
#pragma unroll 4
for (uint i = lane; i < V; i += 256) {
    float value = float(scores[row * V + i]);
    next = metal::max(next, metal::min(best, value));
    if (value > best) {
        best = value;
        id = i;
    }
}
threadgroup float winners[8], seconds[8];
threadgroup uint ids[8];
float high = metal::simd_max(best);
uint winner = metal::simd_min(best == high ? id : uint(V));
float second = metal::simd_max(id == winner ? next : best);
if ((lane & 31) == 0) {
    winners[sid] = high;
    seconds[sid] = second;
    ids[sid] = winner;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sid > 0) return;
best = lane < 8 ? winners[lane] : -INFINITY;
next = lane < 8 ? seconds[lane] : -INFINITY;
id = lane < 8 ? ids[lane] : uint(V);
high = metal::simd_max(best);
winner = metal::simd_min(best == high ? id : uint(V));
second = metal::simd_max(id == winner ? next : best);
if (lane == 0) prediction[row] = high - second > 0.125f ? int(winner) : -1;

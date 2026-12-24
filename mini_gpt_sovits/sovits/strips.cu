// What conv.cu and resblock.cu share: the order of the weights, and the
// multiply for GPUs without wgmma.
// Unit u of a convolution covers two strips of 8 input channels, as offsets of
// 16 bytes from strip 0 at tap 0. Strips pair up inside a tap; the odd strips
// of an odd count pair up across neighbouring taps.
template <int COUNT, int LENGTH, int STRIDE>
D void unit_strips(int dilation, int u, int &first, int &second) {
  constexpr int HALF = COUNT / 2;
  if (u < LENGTH * HALF) {
    const int t = u / (HALF ? HALF : 1), k = u - t * HALF;
    first = t * dilation + k * 2 * STRIDE, second = first + STRIDE;
  } else {
    int t = (u - LENGTH * HALF) * 2;
    const bool real = (COUNT & 1) && t < LENGTH;
    if (!real)
      t = 0;
    first = t * dilation + (real ? COUNT - 1 : 0) * STRIDE,
    second = first + (real && t + 1 < LENGTH ? dilation : 0);
  }
}

// A warp's share of a convolution with mma.sync: OUTS tiles of 16 outputs by
// FRAMES tiles of 8 frames. The weights are the A fragments, which come
// straight from global memory to registers, AHEAD units ahead of their use.
template <int AHEAD, int OUTS> struct Fragments {
  A4 of[AHEAD][OUTS];
  // the units from `unit` on; a unit has TILES tiles, of which the warp takes
  // OUTS from `tile` on
  template <int TILES>
  __device__ __forceinline__ void load(const A4 *weight, int unit, int tile) {
#pragma unroll
    for (int u = 0; u < AHEAD; u++)
#pragma unroll
      for (int o = 0; o < OUTS; o++)
        of[u][o] = ldg(weight + ((i64)((unit + u) * TILES + tile + o) * 32 +
                                 (threadIdx.x & 31)));
  }
};
// `input` is the warp's first frame at tap 0 of strip 0. `next` already holds
// the first units, and with `more` it ends with those that follow the last. The
// sums are FP16 for FOLD chunks at a time and FP32 beyond, which costs the
// waveform 1 dB of 40 and takes 7% less time than folding every chunk.
constexpr int FOLD = 4;
template <int COUNT_UNITS, int TILES, int COUNT, int LENGTH, int STRIDE,
          int AHEAD, int OUTS, int FRAMES>
D void multiply(float (*acc)[FRAMES][4], const A4 *input, const A4 *weight,
                int tile, int dilation, Fragments<AHEAD, OUTS> &next,
                bool more = false) {
  const u32 *at =
      (const u32 *)(input + (threadIdx.x >> 2 & 7)) + (threadIdx.x & 3);
  u32 part[OUTS][FRAMES][2];
#pragma unroll
  for (int o = 0; o < OUTS; o++)
#pragma unroll
    for (int f = 0; f < FRAMES; f++)
      part[o][f][0] = part[o][f][1] = 0;
#pragma unroll 1
  for (int c = 0; c < COUNT_UNITS; c += AHEAD) {
    const Fragments<AHEAD, OUTS> now = next;
    if (more || c + AHEAD < COUNT_UNITS)
      next.template load<TILES>(weight, c + AHEAD, tile);
#pragma unroll
    for (int u = 0; u < AHEAD; u++) {
      int first, second;
      unit_strips<COUNT, LENGTH, STRIDE>(dilation, c + u, first, second);
#pragma unroll
      for (int f = 0; f < FRAMES; f++) {
        const u32 b0 = at[(first + f * 8) * 4], b1 = at[(second + f * 8) * 4];
#pragma unroll
        for (int o = 0; o < OUTS; o++)
          mma16(part[o][f], now.of[u][o], b0, b1);
      }
    }
    if ((c / AHEAD + 1) % FOLD == 0 || c + AHEAD >= COUNT_UNITS)
#pragma unroll
      for (int o = 0; o < OUTS; o++)
#pragma unroll
        for (int f = 0; f < FRAMES; f++) {
          add_half(acc[o][f], part[o][f]);
          part[o][f][0] = part[o][f][1] = 0;
        }
  }
}

// One or more (dilated convolution, convolution, residual) pairs of a HiFi-GAN
// residual block as one launch, all C channels in one block. DILS lists the
// dilation of every convolution. The block takes a window of W frames, which
// its warps share as in conv.cu: FG warpgroups with MW tiles of 64 frames, or
// WF * WO warps with MF tiles of 8 frames and MO tiles of 16 channels. Every
// convolution computes W frames; those whose inputs lay outside the window are
// wrong, and the window is wide enough that they never reach the MB frames a
// block writes.
constexpr int DIL[] = {DILS};
constexpr int CONVS = sizeof(DIL) / sizeof(int);
__host__ __device__ constexpr int halo(int i) { return (TAPS - 1) * DIL[i]; }
__host__ __device__ constexpr int widest(int i = 0) {
  return i == CONVS ? 0 : (halo(i) > widest(i + 1) ? halo(i) : widest(i + 1));
}
__host__ __device__ constexpr int halos(int i) {
  return i == CONVS ? 0 : halo(i) + halos(i + 1);
}
#if WGMMA
constexpr int THREADS = FG * 128, W = FG * MW * 64;
#else
constexpr int THREADS = WF * WO * 32, W = WF * MF * 8, TILES = WO * MO;
#endif
constexpr int STRIPS = C / 8, ROWS = W + widest(), MB = W - halos(1),
              LEFT = halos(0) / 2;
constexpr int UNITS = ((TAPS * STRIPS + 1) / 2 + UN - 1) / UN * UN;
D u32 leak2(u32 v, float slope) {
  return f2h(leaky(h2f(v & 0xffff), slope)) | f2h(leaky(h2f(v >> 16), slope))
                                                  << 16;
}
// KEEP holds the input of a pair next to the half step, so the residual comes
// from shared memory; otherwise the half step takes its place and the residual
// is read again.
struct S {
  __align__(16) A4 x[1 + KEEP][STRIPS][ROWS];
  __align__(16) u16 bias[CONVS][C];
#if WGMMA
  __align__(16) A4 weight[RING][UN][2][C];
  __align__(16) Barrier arrived[RING];
#endif
};
SHARED(resblock, sizeof(S))
#if WGMMA
constexpr int NW = C / 8, CHUNKS = UNITS / UN, ALL = CHUNKS * CONVS,
              HELD = ALL < RING ? ALL : RING;
typedef float Sums[MW][NW][4];
// where a thread's share of the window lies
struct Place {
  int lane, wp, fg;
  __device__ __forceinline__ Place() {
    lane = threadIdx.x & 31, wp = threadIdx.x >> 5, fg = threadIdx.x >> 7;
  }
};
struct Weights { // in shared memory, see wgmma.cu
  __device__ __forceinline__ Weights(S &s, const char *from) {
    stage_first<HELD>(s, from);
  }
  __device__ __forceinline__ void drop(S &s) { await_first<HELD>(s); }
};
// the first of the two rows and the strip a thread holds of tile m, n
D int row_of(const Place &p, int m) {
  return (p.fg * MW + m) * 64 + (p.wp & 3) * 16 + (p.lane >> 2);
}
D void start(Sums &acc, S &s, const Place &p, int conv) {
#pragma unroll
  for (int n = 0; n < NW; n++) {
    const u32 b = *(const u32 *)(s.bias[conv] + n * 8 + (p.lane & 3) * 2);
    const float b0 = h2f(b & 0xffff), b1 = h2f(b >> 16);
#pragma unroll
    for (int m = 0; m < MW; m++) {
      acc[m][n][0] = acc[m][n][2] = b0;
      acc[m][n][1] = acc[m][n][3] = b1;
    }
  }
}
D void convolve(Sums &acc, S &s, const Place &p, const A4 *input, int dil,
                int conv, const char *weight, Weights &) {
  const A4 *base = input + p.fg * MW * 64;
  warpgroup_arrive();
#pragma unroll 1
  for (int i = 0; i < CHUNKS; i++) {
    const int c = conv * CHUNKS + i;
    s.arrived[c % RING].wait(c / RING & 1);
#pragma unroll
    for (int u = 0; u < UN; u++) {
      int first, second;
      unit_strips<STRIPS, TAPS, ROWS>(dil, i * UN + u, first, second);
      const u64 db = describe(s.weight[c % RING][u][0], C, 8);
#pragma unroll
      for (int m = 0; m < MW; m++)
        wgmma(acc[m][0], describe(base + first + m * 64, second - first, 8),
              db);
    }
    warpgroup_commit_batch();
    if (i > 0)
      warpgroup_wait<1>();
    if (i > 0 && c - 1 + RING < ALL) {
      __syncthreads();
      if (threadIdx.x == 0)
        stage(s, (c - 1) % RING,
              weight + (i64)(c - 1 + RING) * sizeof(s.weight[0]));
    }
  }
  warpgroup_wait<0>();
  __syncthreads();
  const int c = (conv + 1) * CHUNKS;
  if (c - 1 + RING < ALL && threadIdx.x == 0)
    stage(s, (c - 1) % RING,
          weight + (i64)(c - 1 + RING) * sizeof(s.weight[0]));
}
// rows of the sums, whose row 0 is frame `first`, to shared memory; frames
// outside the sentence are zero
D void keep(const Sums &acc, A4 (*to)[ROWS], const Place &p, int first,
            int valid, float slope) {
#pragma unroll
  for (int m = 0; m < MW; m++) {
    const int r = row_of(p, m);
    const bool on[2] = {first + r >= 0 && first + r < valid,
                        first + r + 8 >= 0 && first + r + 8 < valid};
#pragma unroll
    for (int n = 0; n < NW; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float a = acc[m][n][h * 2], b = acc[m][n][h * 2 + 1];
        ((u32 *)&to[n][r + h * 8])[p.lane & 3] =
            on[h] ? f2h(leaky(a, slope)) | f2h(leaky(b, slope)) << 16 : 0;
      }
  }
}
D void add_input(Sums &acc, const A4 (*from)[ROWS], const Place &p, int offset,
                 float steep) {
#pragma unroll
  for (int m = 0; m < MW; m++) {
    const int r = row_of(p, m) + offset;
#pragma unroll
    for (int n = 0; n < NW; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const u32 v = ((const u32 *)&from[n][r + h * 8])[p.lane & 3];
        const float a = h2f(v & 0xffff), b = h2f(v >> 16);
        acc[m][n][h * 2] += leaky(a, steep);
        acc[m][n][h * 2 + 1] += leaky(b, steep);
      }
  }
}
D void settle() {
  fence_view_async_shared();
  __syncthreads();
}
#else
typedef float Sums[MO][MF][4];
struct Place {
  int group, quad, tile, frame; // the first output tile and window row
  __device__ __forceinline__ Place() {
    const int wp = threadIdx.x >> 5;
    group = threadIdx.x >> 2 & 7, quad = threadIdx.x & 3;
    tile = wp % WO * MO, frame = wp / WO * MF * 8;
  }
};
// Sum k of a tile belongs to this channel of the tile and frame of its 8.
D int channel_of(const Place &p, int k) { return p.group + (k & 2) * 4; }
D int frame_of(const Place &p, int k) { return p.quad * 2 + (k & 1); }
struct Weights { // in registers
  Fragments<UN, MO> next;
  __device__ __forceinline__ Weights(S &, const char *from) {
    next.load<TILES>((const A4 *)from, 0, Place().tile);
  }
  __device__ __forceinline__ void drop(S &) {}
};
D void start(Sums &acc, S &s, const Place &p, int conv) {
#pragma unroll
  for (int o = 0; o < MO; o++)
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int c = (p.tile + o) * 16 + channel_of(p, k);
      const float b = c < C ? h2f(s.bias[conv][c]) : 0.f;
#pragma unroll
      for (int f = 0; f < MF; f++)
        acc[o][f][k] = b;
    }
}
D void convolve(Sums &acc, S &, const Place &p, const A4 *input, int dil,
                int conv, const char *weight, Weights &w) {
  multiply<UNITS, TILES, STRIPS, TAPS, ROWS>(
      acc, input + p.frame, (const A4 *)weight + (i64)conv * UNITS * TILES * 32,
      p.tile, dil, w.next, conv + 1 < CONVS);
  __syncthreads();
}
// rows of the sums, whose row 0 is frame `first`, to shared memory; frames
// outside the sentence are zero
D void keep(const Sums &acc, A4 (*to)[ROWS], const Place &p, int first,
            int valid, float slope) {
#pragma unroll
  for (int f = 0; f < MF; f++)
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int r = p.frame + f * 8 + frame_of(p, k);
      const bool on = first + r >= 0 && first + r < valid;
#pragma unroll
      for (int o = 0; o < MO; o++) {
        const int c = (p.tile + o) * 16 + channel_of(p, k);
        if (c < C)
          ((u16 *)&to[c >> 3][r])[c & 7] =
              on ? f2h(leaky(acc[o][f][k], slope)) : 0;
      }
    }
}
D void add_input(Sums &acc, const A4 (*from)[ROWS], const Place &p, int offset,
                 float steep) {
#pragma unroll
  for (int f = 0; f < MF; f++)
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int o = 0; o < MO; o++) {
        const int c = (p.tile + o) * 16 + channel_of(p, k),
                  r = p.frame + f * 8 + frame_of(p, k) + offset;
        if (c < C)
          acc[o][f][k] +=
              leaky(h2f(((const u16 *)&from[c >> 3][r])[c & 7]), steep);
      }
}
D void settle() { __syncthreads(); }
#endif
template <int I>
D void pairs(Sums &acc, S &s, const Place &p, int first, int valid, float slope,
             const char *weight, Weights &w) {
  constexpr int A = halo(I) / 2, B = halo(I + 1) / 2;
  convolve(acc, s, p, s.x[0][0], DIL[I], I, weight, w);
  keep(acc, s.x[KEEP], p, first + A, valid, slope);
  settle();
  start(acc, s, p, I + 1);
  convolve(acc, s, p, s.x[KEEP][0], DIL[I + 1], I + 1, weight, w);
  if (KEEP) {
    add_input(acc, s.x[0], p, A + B, 1.f / slope);
    __syncthreads();
  }
  if constexpr (I + 2 < CONVS) {
    keep(acc, s.x[0], p, first + A + B, valid, slope);
    settle();
    start(acc, s, p, I + 2);
    pairs<I + 2>(acc, s, p, first + A + B, valid, slope, weight, w);
  }
}
// An SM has 64 K registers, and the compiler does not know how many threads a
// block has. On Ada it gave these up to 196 registers each, too many for blocks
// of more than 256 threads.
#if !DEPENDENT && WF * WO > 8
#define BOUNDS __launch_bounds__(THREADS)
#else
#define BOUNDS
#endif
extern "C" __global__ BOUNDS void resblock(const u16 *x, u16 *out,
                                           const char *weight, const u16 *bias,
                                           const int *lengths, int rate,
                                           int frames, float slope) {
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int row = blockIdx.y, f0 = blockIdx.x * MB;
  const Place p;
  Weights w(s, weight);
  for (int i = threadIdx.x; i < CONVS * STRIPS; i += THREADS)
    ((A4 *)s.bias)[i] = ldg((const A4 *)bias + i);
  const int valid = min(frames, lengths[row] * rate);
  const u16 *from = x + (i64)row * frames * C;
  if (f0 >= valid) {
    w.drop(s);
    return;
  }
  constexpr int PIECES = (W + halo(0)) * STRIPS, UL = 8;
  for (int i = threadIdx.x; i < PIECES; i += THREADS * UL) {
    A4 v[UL];
#pragma unroll
    for (int k = 0; k < UL; k++) {
      const int q = i + k * THREADS, f = f0 - LEFT + q / STRIPS;
      const A4 zero = {0, 0, 0, 0};
      if (q < PIECES && f >= 0 && f < valid)
        v[k] = ldg(from + (i64)f * C + (q % STRIPS) * 8);
      else
        v[k] = zero;
    }
#pragma unroll
    for (int k = 0; k < UL; k++) {
      const int q = i + k * THREADS;
      if (q >= PIECES)
        break;
      A4 y;
      y.x = leak2(v[k].x, slope);
      y.y = leak2(v[k].y, slope);
      y.z = leak2(v[k].z, slope);
      y.w = leak2(v[k].w, slope);
      s.x[0][q % STRIPS][q / STRIPS] = y;
    }
  }

  settle();
  Sums acc;
  start(acc, s, p, 0);
  pairs<0>(acc, s, p, f0 - LEFT, valid, slope, weight, w);
  keep(acc, s.x[KEEP], p, f0, valid, 1.f);
  __syncthreads();
  u16 *to = out + ((i64)row * frames + f0) * C;
  from += (i64)f0 * C;
  const int pieces = min(MB, frames - f0) * STRIPS;
  for (int i = threadIdx.x; i < pieces; i += THREADS * 4) {
    A4 r[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int q = i + k * THREADS;
      if (!KEEP && q < pieces && f0 + q / STRIPS < valid)
        r[k] = ldg(from + q * 8);
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int q = i + k * THREADS;
      if (q >= pieces)
        break;
      A4 y = s.x[KEEP][q % STRIPS][q / STRIPS];
      if (!KEEP && f0 + q / STRIPS < valid) {
        u32 *a = (u32 *)&y, *b = (u32 *)&r[k];
#pragma unroll
        for (int e = 0; e < 4; e++)
          a[e] = f2h(h2f(a[e] & 0xffff) + h2f(b[e] & 0xffff)) |
                 f2h(h2f(a[e] >> 16) + h2f(b[e] >> 16)) << 16;
      }
      *(A4 *)(to + q * 8) = y;
    }
  }
}

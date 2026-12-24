// A 1-D convolution over [rows, frames, channels] FP16 activations as one
// dependent launch. CI input channels, TAPS and DIL of the kernel, LEFT frames
// read before the current one. A block computes MB frames of NW * 8 output
// channels. Shared memory holds the input as strips of 8 channels with 16 bytes
// a frame, so a tap is only an offset of DIL * 16 bytes. Weights come in chunks
// of UN units of 16 input channels.
// With wgmma, WG warpgroups of 4 warps take MW tiles of 64 frames each and all
// NW tiles of 8 output channels, and RING chunks of weights are in shared
// memory. Without it, WF * WO warps take MF tiles of 8 frames and MO tiles of
// 16 output channels each.
constexpr int STRIPS = CI / 8,
              UNITS = ((TAPS * STRIPS + 1) / 2 + UN - 1) / UN * UN,
              HALO = (TAPS - 1) * DIL;
#if WGMMA
constexpr int THREADS = WG * 128, MB = WG * MW * 64, PAD = 0;
constexpr int CHUNKS = UNITS / UN, HELD = CHUNKS < RING ? CHUNKS : RING,
              CHUNK_BYTES = UN * NW * 256;
D int first_frame(int wp, int m) {
  return ((wp >> 2) * MW + m) * 64 + (wp & 3) * 16;
}
#else
constexpr int THREADS = WF * WO * 32, MB = WF * MF * 8, NW = WO * MO * 2,
              PAD = 8; // keeps neighbouring frames in different banks
#endif
constexpr int ROWS = MB + HALO;
D float tanh_fast(float x) {
  const float e = exp_fast(2.f * (x > 20.f ? 20.f : x < -20.f ? -20.f : x));
  return (e - 1.f) / (e + 1.f);
}
struct S {
  union {
    __align__(16) A4 in[STRIPS][ROWS];
    __align__(16) u16 out[MB][NW * 8 + PAD];
  };
#if WGMMA
  __align__(16) A4 weight[RING][UN][2][NW * 8];
  __align__(16) u64 arrived[RING];
#endif
};
SHARED(conv, sizeof(S))

#define PLAIN 0
#define GATE                                                                   \
  1 // tanh of the first half of the outputs times sigmoid of the second
#define SAMPLE 2 // first half plus extra times exp of the second half
#define WAVE 3   // tanh of a single output
// y = act_out(conv(act_in(scale * sum of the inputs)) + bias) + residual, then
// FINISH. With NORM_IN the input is the layer norm of x0 + x1, which the first
// channel block also keeps in `kept`. Frames from lengths[row] * rate on are
// read as zero and never written by blocks that lie wholly past them. GATE and
// SAMPLE blocks hold matching channels of both halves next to each other.
// Tensors are [rows, frames, pitch].
extern "C" __global__ void
conv(const u16 *x0, const u16 *x1, const u16 *x2, const u16 *residual,
     const u16 *extra, u16 *kept, u16 *out, const char *weight, const u16 *bias,
     const u16 *norm, const int *lengths, int rate, int frames, int channels,
     int in_pitch, int second_pitch, int kept_pitch, int residual_pitch,
     int out_pitch, int extra_pitch, int bias_pitch, float scale,
     float slope_in, float slope_out) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, row = blockIdx.z,
            f0 = blockIdx.x * MB, j = lane & 3, g = lane >> 2;
  const char *w = weight + (i64)blockIdx.y * UNITS * NW * 256;
#if WGMMA
  float acc[MW][NW][4];
  stage_first<HELD>(s, w);
#pragma unroll
  for (int m = 0; m < MW; m++)
#pragma unroll
    for (int n = 0; n < NW; n++)
      acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
#else
  const int wo = wp % WO, tile = wo * MO;
  float acc[MO][MF][4];
#pragma unroll
  for (int o = 0; o < MO; o++)
#pragma unroll
    for (int f = 0; f < MF; f++)
      acc[o][f][0] = acc[o][f][1] = acc[o][f][2] = acc[o][f][3] = 0.f;
  Fragments<UN, MO> next;
  next.load<WO * MO>((const A4 *)w, 0, tile);
#endif
  wait_previous();
  const int valid = min(frames, lengths[row] * rate);
  const i64 in_base = (i64)row * frames * in_pitch;
  const int last8 = min(NW, (channels - (int)blockIdx.y * NW * 8) / 8);
  if (f0 >= valid) {
#if WGMMA
    await_first<HELD>(s);
#endif
    return;
  }
  {
    constexpr int PER_ROW = CI / 8, PIECES = ROWS * PER_ROW, UL = 8;
#if NORM_IN
    constexpr int NL = 4, WARPS = THREADS / 32;
    const bool in = lane < PER_ROW;
    A4 gain, shift;
    if (in) {
      gain = ldg(norm + lane * 8);
      shift = ldg(norm + CI + lane * 8);
    }
    for (int r0 = wp; r0 < ROWS; r0 += WARPS * NL) {
      A4 v[NL][2];
#pragma unroll
      for (int k = 0; k < NL; k++) {
        const int r = r0 + k * WARPS, f = f0 - LEFT + r;
        const i64 at = (i64)row * frames + f;
        if (in && r < ROWS && f >= 0 && f < valid) {
          v[k][0] = ldg(x0 + at * in_pitch + lane * 8);
          v[k][1] = ldg(x1 + at * second_pitch + lane * 8);
        }
      }
#pragma unroll
      for (int k = 0; k < NL; k++) {
        const int r = r0 + k * WARPS, f = f0 - LEFT + r;
        if (r >= ROWS)
          break;
        A4 y = {0, 0, 0, 0};
        if (f >= 0 && f < valid) {
          float a[8], c[8], m = 0.f, z = 0.f;
          if (in) {
            halves(a, v[k][0]);
            halves(c, v[k][1]);
#pragma unroll
            for (int e = 0; e < 8; e++) {
              a[e] += c[e];
              m += a[e];
              z += a[e] * a[e];
            }
          }
#pragma unroll
          for (int q = 1; q < 32; q <<= 1) {
            m += shuffle(m, q);
            z += shuffle(z, q);
          }
          m *= 1.f / CI;
          z = rsqrt(z * (1.f / CI) - m * m + 1e-5f);
          if (in) {
            float d[8];
            halves(c, gain);
            halves(d, shift);
#pragma unroll
            for (int e = 0; e < 8; e++)
              a[e] = (a[e] - m) * z * c[e] + d[e];
            y = pack(a);
          }
        }
        if (in) {
          s.in[lane][r] = y;
          if (kept && blockIdx.y == 0 && r >= LEFT && r < LEFT + MB &&
              f < frames)
            *(A4 *)(kept + ((i64)row * frames + f) * kept_pitch + lane * 8) = y;
        }
      }
    }
#else
    for (int i = threadIdx.x; i < PIECES; i += THREADS * UL) {
      A4 v[UL][SRC];
#pragma unroll
      for (int k = 0; k < UL; k++) {
        const int p = i + k * THREADS, f = f0 - LEFT + p / PER_ROW;
        const i64 at = in_base + (i64)f * in_pitch + (p % PER_ROW) * 8;
        if (p < PIECES && f >= 0 && f < valid) {
          v[k][0] = ldg(x0 + at);
          if (SRC > 1) {
            v[k][1] = ldg(x1 + at);
            v[k][2] = ldg(x2 + at);
          }
        } else {
          const A4 zero = {0, 0, 0, 0};
          v[k][0] = zero;
          if (SRC > 1)
            v[k][1] = v[k][2] = zero;
        }
      }
#pragma unroll
      for (int k = 0; k < UL; k++) {
        const int p = i + k * THREADS;
        if (p >= PIECES)
          break;
        if (SRC > 1 || LEAKY) {
          float a[8];
          halves(a, v[k][0]);
          if (SRC > 1) {
            float b[8], c[8];
            halves(b, v[k][1]);
            halves(c, v[k][2]);
#pragma unroll
            for (int e = 0; e < 8; e++)
              a[e] = (a[e] + b[e] + c[e]) * scale;
          }
#pragma unroll
          for (int e = 0; e < 8; e++)
            a[e] = leaky(a[e], slope_in);
          v[k][0] = pack(a);
        }
        s.in[p % PER_ROW][p / PER_ROW] = v[k][0];
      }
    }
#endif
#if WGMMA
    publish_writes();
    __syncthreads();
    const A4 *base = s.in[0] + (wp >> 2) * MW * 64;
    begin_wgmma();
#pragma unroll 1
    for (int c = 0; c < CHUNKS; c++) {
      await(s, c % RING, c / RING & 1);
#pragma unroll
      for (int i = 0; i < UN; i++) {
        int first, second;
        unit_strips<STRIPS, TAPS, ROWS>(DIL, c * UN + i, first, second);
        const u64 db = describe(s.weight[c % RING][i], NW * 8, 8);
#pragma unroll
        for (int m = 0; m < MW; m++)
          wgmma(acc[m][0], describe(base + first + m * 64, second - first, 8),
                db);
      }
      commit_wgmma();
      if (CHUNKS > RING && c > 0) { // every warpgroup is done with the previous
                                    // chunk, so its slot takes the next weights
        FINISH_WGMMA(1);
        if (c - 1 + RING < CHUNKS) {
          __syncthreads();
          if (threadIdx.x == 0)
            stage(s, (c - 1) % RING, w + (c - 1 + RING) * CHUNK_BYTES);
        }
      }
    }
    FINISH_WGMMA(0);
    if (FINISH == WAVE) {
      if (j == 0)
#pragma unroll
        for (int m = 0; m < MW; m++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int f = f0 + first_frame(wp, m) + g + h * 8;
            if (f < frames)
              out[(i64)row * frames + f] =
                  f < valid ? f2h(tanh_fast(acc[m][0][h * 2] + h2f(bias[0])))
                            : 0;
          }
      return;
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MW; m++)
#pragma unroll
      for (int n = 0; n < NW; n++) {
        u16 *p = s.out[first_frame(wp, m) + g] + n * 8 + j * 2;
        const float *c = acc[m][n];
        *(u32 *)p = f2h(c[0]) | f2h(c[1]) << 16;
        *(u32 *)(p + 8 * NW * 8) = f2h(c[2]) | f2h(c[3]) << 16;
      }
    __syncthreads();
  }
#else
    __syncthreads();
    const int warp_frame = wp / WO * MF * 8;
    multiply<UNITS, WO * MO, STRIPS, TAPS, ROWS>(
        acc, s.in[0] + warp_frame, (const A4 *)w, tile, DIL, next);
    if (FINISH == WAVE) {
      if (g == 0)
#pragma unroll
        for (int i = 0; i < MF * 2; i++) {
          const int f = f0 + warp_frame + (i >> 1) * 8 + j * 2 + (i & 1);
          if (f < frames)
            out[(i64)row * frames + f] =
                f < valid ? f2h(tanh_fast(acc[0][i >> 1][i & 1] + h2f(bias[0])))
                          : 0;
        }
      return;
    }
    __syncthreads();
#pragma unroll
    for (int o = 0; o < MO; o++)
#pragma unroll
      for (int i = 0; i < MF * 4; i++)
        s.out[warp_frame + (i >> 2) * 8 + j * 2 + (i & 1)]
             [(tile + o) * 16 + g + (i & 2) * 4] = f2h(acc[o][i >> 2][i & 3]);
    __syncthreads();
  }
#endif
  const i64 frame0 = (i64)row * frames + f0;
  if (FINISH == GATE || FINISH == SAMPLE) {
    constexpr int H = NW / 2, UL = 4;
    const int c0 = blockIdx.y * H, half = channels / 2;
    for (int i = threadIdx.x; i < MB * H; i += THREADS * UL) {
      A4 b[UL][2], x[UL][2];
#pragma unroll
      for (int k = 0; k < UL; k++) {
        const int p = i + k * THREADS, f = f0 + p / H, n = p % H;
        if (p >= MB * H || f >= valid)
          continue;
        b[k][0] = ldg(bias + (blockIdx.y * NW + n) * 8);
        b[k][1] = ldg(bias + (blockIdx.y * NW + H + n) * 8);
        if (FINISH == GATE) {
          x[k][0] = ldg(extra + (i64)row * extra_pitch + (c0 + n) * 8);
          x[k][1] = ldg(extra + (i64)row * extra_pitch + half + (c0 + n) * 8);
        } else
          x[k][0] =
              ldg(extra + ((i64)row * frames + f) * extra_pitch + (c0 + n) * 8);
      }
#pragma unroll
      for (int k = 0; k < UL; k++) {
        const int p = i + k * THREADS, f = f0 + p / H, n = p % H;
        if (p >= MB * H)
          break;
        if (f >= frames)
          continue;
        A4 y = {0, 0, 0, 0};
        if (f < valid) {
          float a[8], c[8], d[8];
          halves(a, *(const A4 *)(s.out[p / H] + n * 8));
          halves(c, *(const A4 *)(s.out[p / H] + (H + n) * 8));
          halves(d, b[k][0]);
#pragma unroll
          for (int e = 0; e < 8; e++)
            a[e] += d[e];
          halves(d, b[k][1]);
#pragma unroll
          for (int e = 0; e < 8; e++)
            c[e] += d[e];
          halves(d, x[k][0]);
          if (FINISH == GATE) {
            float o[8];
            halves(o, x[k][1]);
#pragma unroll
            for (int e = 0; e < 8; e++)
              a[e] = tanh_fast(a[e] + d[e]) / (1.f + exp_fast(-(c[e] + o[e])));
          } else
#pragma unroll
            for (int e = 0; e < 8; e++)
              a[e] += d[e] * exp_fast(c[e]);
          y = pack(a);
        }
        *(A4 *)(out + ((i64)row * frames + f) * out_pitch + (c0 + n) * 8) = y;
      }
    }
  } else
    for (int i = threadIdx.x; i < MB * NW; i += THREADS * 4) {
      A4 r[4], b[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int p = i + k * THREADS, f = f0 + p / NW, n = p % NW;
        const bool on = p < MB * NW && f < valid && n < last8;
        if (on)
          b[k] = ldg(bias + (i64)row * bias_pitch + (blockIdx.y * NW + n) * 8);
        if (RESIDUAL && on)
          r[k] = ldg(residual + (frame0 + p / NW) * residual_pitch +
                     (blockIdx.y * NW + n) * 8);
      }
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int p = i + k * THREADS, f = f0 + p / NW, n = p % NW;
        A4 y = {0, 0, 0, 0};
        if (p >= MB * NW)
          break;
        if (f >= frames || n >= last8)
          continue;
        if (f < valid) {
          float a[8], c[8];
          halves(a, *(const A4 *)(s.out[p / NW] + n * 8));
          halves(c, b[k]);
#pragma unroll
          for (int e = 0; e < 8; e++) {
            a[e] += c[e];
            if (ACT_OUT)
              a[e] = leaky(a[e], slope_out);
          }
          if (RESIDUAL) {
            halves(c, r[k]);
#pragma unroll
            for (int e = 0; e < 8; e++)
              a[e] += c[e];
          }
          y = pack(a);
        }
        *(A4 *)(out + (frame0 + p / NW) * out_pitch +
                (blockIdx.y * NW + n) * 8) = y;
      }
    }
}

// Attention of MQ = 32 queries of one head over every key of a row, FP16 [rows,
// frames, pitch] tensors, one dependent launch. DIM channels a head, REL adds
// the learned relative keys and values of offsets -4..4. Shared memory holds
// KEYS keys at a time, a multiple of 16; a longer memory takes several turns.
#ifdef DIM
#define MQ 32
#define LOWEST -1e30f
constexpr int UNITS = DIM / 16, N8 = DIM / 8;
struct S {
  __align__(16) u16 v[KEYS][DIM + 8];
  union {
    __align__(16) float score[MQ][KEYS];
    __align__(16) float sum[MQ][DIM];
  };
  __align__(16) u16 prob[MQ][KEYS];
  __align__(16) u16 rel_v[16][DIM];
  float rel[MQ][16];
  float near[MQ][9]; // the weights of offsets -4..4
  float top[8][MQ];
  float decay[MQ], inverse[MQ];
};
SHARED(attention, sizeof(S))
// eight rows of [row, channel] as the second operand; the channel order inside
// a unit matches queries()
D void columns(uint2 *b, const u16 *rows, int pitch, int lane) {
#pragma unroll
  for (int u = 0; u < UNITS; u++)
    b[u] = *(const uint2 *)(rows + (i64)(lane >> 2) * pitch + u * 16 +
                            (lane & 3) * 4);
}
extern "C" __global__ void
attention(const u16 *query, const u16 *key, const u16 *value, const u16 *rel_k,
          const u16 *rel_v, u16 *out, const int *query_lengths,
          const int *key_lengths, int queries, int keys, int query_pitch,
          int memory_pitch, int out_pitch, float scale) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2,
            j = lane & 3, row = blockIdx.z, head = blockIdx.y,
            f0 = blockIdx.x * MQ;
  uint2 offsets[UNITS];
  if (REL) {
    if (wp < 2)
      columns(offsets, rel_k + wp * 8 * DIM, DIM, lane);
    for (int i = threadIdx.x; i < 9 * N8; i += 256)
      cp16(s.rel_v[i / N8] + (i % N8) * 8, rel_v + i * 8);
  }
  wait_previous();
  const int nq = min(queries, query_lengths[row]),
            nk = min(keys, key_lengths[row]);
  if (f0 >= nq)
    return;
  const u16 *q = query + ((i64)row * queries + f0) * query_pitch + head * DIM,
            *k = key + (i64)row * keys * memory_pitch + head * DIM,
            *v = value + (i64)row * keys * memory_pitch + head * DIM;
  A4 a[2][UNITS];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int u = 0; u < UNITS; u++) {
      uint2 x = {0, 0}, y = {0, 0};
      const int f = m * 16 + g;
      const u16 *p = q + (i64)f * query_pitch + u * 16 + j * 4;
      if (f0 + f < queries)
        x = *(const uint2 *)p;
      if (f0 + f + 8 < queries)
        y = *(const uint2 *)(p + (i64)8 * query_pitch);
      a[m][u].x = x.x;
      a[m][u].y = y.x;
      a[m][u].z = x.y;
      a[m][u].w = y.y;
    }
  if (REL) {
    if (wp < 2)
#pragma unroll
      for (int m = 0; m < 2; m++) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int u = 0; u < UNITS; u++)
          mma(c, a[m][u], offsets[u].x, offsets[u].y);
        float *p = s.rel[m * 16 + g] + wp * 8 + j * 2;
        p[0] = c[0];
        p[1] = c[1];
        p[8 * 16] = c[2];
        p[8 * 16 + 1] = c[3];
      }
    __syncthreads();
  }

  constexpr int UL = 3, NT = N8 / 4;
  const int m16 = wp >> 2, n0 = (wp & 3) * NT;
  float sums[NT][4], peak[4], total[4], near[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < NT; n++)
    sums[n][0] = sums[n][1] = sums[n][2] = sums[n][3] = 0.f;
#pragma unroll
  for (int r = 0; r < 4; r++)
    peak[r] = LOWEST, total[r] = 0.f;
    // The weights stay unnormalized, exp(score - peak) <= 1 with the highest
    // score so far. When a turn raises it, what the turns before summed decays.
    // The totals divide the output at the end.
#pragma unroll 1
  for (int start = 0; start < nk; start += KEYS) {
    const int held = min(KEYS, nk - start), padded = (held + 15) / 16 * 16;
    if (start)
      __syncthreads();
#pragma unroll 4
    for (int i = threadIdx.x; i < padded * N8; i += 256) {
      A4 *to = (A4 *)(s.v[i / N8] + (i % N8) * 8);
      if (i < held * N8)
        cp16(to, v + (i64)(start + i / N8) * memory_pitch + (i % N8) * 8);
      else {
        const A4 zero = {0, 0, 0, 0};
        *to = zero;
      }
    }
    float top[2][2] = {{LOWEST, LOWEST}, {LOWEST, LOWEST}};
#pragma unroll 1
    for (int t = wp; t * 8 < held; t += 8 * UL) {
      uint2 b[UL][UNITS];
#pragma unroll
      for (int i = 0; i < UL; i++) {
        const int k0 = (t + i * 8) * 8;
#pragma unroll
        for (int u = 0; u < UNITS; u++)
          if (k0 + g < held)
            b[i][u] =
                *(const uint2 *)(k + (i64)(start + k0 + g) * memory_pitch +
                                 u * 16 + j * 4);
          else
            b[i][u].x = b[i][u].y = 0;
      }
#pragma unroll
      for (int i = 0; i < UL; i++) {
        const int k0 = (t + i * 8) * 8;
        if (k0 >= held)
          break;
#pragma unroll
        for (int m = 0; m < 2; m++) {
          float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int u = 0; u < UNITS; u++)
            mma(c, a[m][u], b[i][u].x, b[i][u].y);
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int r = m * 16 + g + (e >> 1) * 8, kk = k0 + j * 2 + (e & 1),
                      d = start + kk - (f0 + r) + 4;
            if (REL && d >= 0 && d < 9)
              c[e] += s.rel[r][d];
            const float x = c[e] * scale;
            if (kk < held) {
              s.score[r][kk] = x;
              top[m][e >> 1] = fmaxf(top[m][e >> 1], x);
            }
          }
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float x = top[e >> 1][e & 1];
      x = fmaxf(x, shuffle(x, 1));
      x = fmaxf(x, shuffle(x, 2));
      if (j == 0)
        s.top[wp][(e >> 1) * 16 + (e & 1) * 8 + g] = x;
    }
    cp_wait();
    __syncthreads();
    float part[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      float x = lane < 8 ? s.top[lane][r * 8 + wp] : LOWEST;
#pragma unroll
      for (int b = 1; b < 32; b <<= 1)
        x = fmaxf(x, shuffle(x, b));
      x = fmaxf(x, peak[r]);
      const float decay = start ? exp_fast(peak[r] - x) : 0.f;
      peak[r] = x;
      total[r] *= decay, near[r] *= decay, part[r] = 0.f;
      if (lane == r)
        s.decay[r * 8 + wp] = decay;
    }
#pragma unroll 2
    for (int i = lane; i < padded; i += 32) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float e =
            i < held ? exp_fast(s.score[r * 8 + wp][i] - peak[r]) : 0.f;
        part[r] += e;
        s.prob[r * 8 + wp][i] = f2h(e);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
      for (int b = 1; b < 32; b <<= 1)
        part[r] += shuffle(part[r], b);
      total[r] += part[r];
      const int at = f0 + r * 8 + wp + lane - 4 - start;
      if (REL && lane < 9 && at >= 0 && at < held)
        near[r] = h2f(s.prob[r * 8 + wp][at]);
    }
    __syncthreads();

    const float decay = s.decay[m16 * 16 + g],
                decay8 = s.decay[m16 * 16 + g + 8];
#pragma unroll
    for (int n = 0; n < NT; n++) {
      sums[n][0] *= decay, sums[n][1] *= decay;
      sums[n][2] *= decay8, sums[n][3] *= decay8;
    }
#pragma unroll 2
    for (int k0 = 0; k0 < held; k0 += 16) {
      const u32 *p = (const u32 *)(s.prob[m16 * 16 + g] + k0 + j * 2),
                *p8 = (const u32 *)(s.prob[m16 * 16 + g + 8] + k0 + j * 2);
      const A4 w = {p[0], p8[0], p[4], p8[4]};
#pragma unroll
      for (int n = 0; n < NT; n++) {
        u32 b0, b1;
        const void *from = s.v[k0 + (lane & 15)] + (n0 + n) * 8;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(b0), "=r"(b1)
            : "r"((u32)__cvta_generic_to_shared(from)));
        mma(sums[n], w, b0, b1);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (lane == r)
      s.inverse[r * 8 + wp] = __fdiv_rn(1.f, total[r]);
    if (REL && lane < 9)
      s.near[r * 8 + wp][lane] = near[r];
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float *p = s.sum[m16 * 16 + g] + (n0 + n) * 8 + j * 2;
    p[0] = sums[n][0];
    p[1] = sums[n][1];
    p[8 * DIM] = sums[n][2];
    p[8 * DIM + 1] = sums[n][3];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < MQ * N8; i += 256) {
    const int r = i / N8, n = i % N8;
    float y[8];
    if (f0 + r >= queries)
      break;
#pragma unroll
    for (int e = 0; e < 8; e++)
      y[e] = s.sum[r][n * 8 + e];
    if (REL)
#pragma unroll
      for (int d = 0; d < 9; d++) {
        const float p = s.near[r][d];
#pragma unroll
        for (int e = 0; e < 8; e++)
          y[e] += p * h2f(s.rel_v[d][n * 8 + e]);
      }
    const float inverse = s.inverse[r];
#pragma unroll
    for (int e = 0; e < 8; e++)
      y[e] *= inverse;
    A4 o;
    o.x = f2h(y[0]) | f2h(y[1]) << 16;
    o.y = f2h(y[2]) | f2h(y[3]) << 16;
    o.z = f2h(y[4]) | f2h(y[5]) << 16;
    o.w = f2h(y[6]) | f2h(y[7]) << 16;
    *(A4 *)(out + ((i64)row * queries + f0 + r) * out_pitch + head * DIM +
            n * 8) = o;
  }
}
#else
// rows of a table by id; every id covers `repeat` frames
SHARED(embed, 0)
extern "C" __global__ void embed(const i64 *ids, const u16 *table, u16 *out,
                                 int frames, int repeat, int channels,
                                 int pitch) {
  launch_next();
  wait_previous();
  const int pieces = channels / 8, i = blockIdx.x * 256 + threadIdx.x,
            f = i / pieces, n = i % pieces;
  if (f < frames)
    *(A4 *)(out + ((i64)blockIdx.y * frames + f) * pitch + n * 8) = ldg(
        table + ids[blockIdx.y * (frames / repeat) + f / repeat] * channels +
        n * 8);
}
#endif

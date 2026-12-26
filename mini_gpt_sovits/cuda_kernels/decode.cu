// One decode step: embed, then attention and mlp for every layer, then head.
// Every sum goes through fixed-point atomics, so results do not depend on the
// order in which blocks run. HEADS 16 x 32, width 512, MLP 2048, 8 warps per
// block.
#define FIX 262144.0f
#define RT (8 * NT)
D void add8(float *acc, const A4 &v, float w) {
  float f[8];
  halves(f, v);
#pragma unroll
  for (int i = 0; i < 8; i++)
    acc[i] += w * f[i];
}
// one 64-bit atomic adds outputs c and c + 8 of a 16-wide tile, stored next to
// each other
D void add_pair(int *row, int tile, int g, float lo, float hi) {
  long long v = ((long long)__float2int_rn(hi * FIX) << 32) +
                (long long)__float2int_rn(lo * FIX);
  atomicAdd((unsigned long long *)(row + tile * 16 + g * 2),
            (unsigned long long)v);
}
// Without dependent launch, a kernel asks for the next one's weights: they
// reach L2 while it runs. Block `share` of `shares` takes its part.
D void prefetch(const char *from, int bytes, int share, int shares) {
  for (int i = share * 256 + threadIdx.x; i < bytes / 128; i += shares * 256)
    cute::prefetch(from + (i64)i * 128);
}
D int high_part(int lo, int hi) { return hi - (lo >> 31); }

SHARED(embed, 0)
// Row r of the table `cached`, which saves the attention blocks one round trip
// to memory: how many tokens the row has in the KV cache and the slot of the
// new one, then from HEAD on the slots of the cached ones. Kernels that start
// before their predecessor ends cannot use it, since it is new in every step.
#define HEAD 8
// clears the summation buffers, embeds one row per block and fills its table
extern "C" __global__ void
embed(const i64 *tokens, const i64 *lengths, const i64 *pool_rows,
      const i64 *slots, const int *idx, int stride, const i64 *phones,
      const u16 *audio, const u16 *table, const u16 *alpha, u16 *out, int *sums,
      int *cached, int max_row, int max_position, int rows, int words) {
  launch_dependent_grids();
  const int row = blockIdx.x, ch = threadIdx.x * 2;
  float scale = h2f(*alpha);
  wait_on_dependent_grids();
  for (int i = row * 1024 + threadIdx.x * 4; i < words && i < (row + 1) * 1024;
       i += 1024)
    *(int4 *)(sums + i) = make_int4(0, 0, 0, 0);
  if (row < rows) {
    int pr = (int)pool_rows[row];
    if (pr > max_row)
      pr = max_row;
    const int past = (int)lengths[row] - 1;
#if !DEPENDENT
    const int *from = idx + (i64)pr * stride;
    int *to = cached + (i64)row * (HEAD + stride);
    if (threadIdx.x == 0)
      *(int2 *)to = make_int2(past, (int)slots[row]);
    for (int i = threadIdx.x * 4; i < past; i += 1024)
      *(int4 *)(to + HEAD + i) = *(const int4 *)(from + i);
#endif
    int position = past - (int)phones[pr];
    position = position < 0              ? 0
               : position > max_position ? max_position
                                         : position;
    u32 x = *(const u32 *)(audio + tokens[row] * 512 + ch),
        y = *(const u32 *)(table + (i64)position * 512 + ch);
    *(u32 *)(out + row * 512 + ch) =
        f2h(h2f(x & 0xffff) + h2f(f2h(scale * h2f(y & 0xffff)))) |
        f2h(h2f(x >> 16) + h2f(f2h(scale * h2f(y >> 16)))) << 16;
  }
}
// c = N tiles of 16 outputs of K units of 16 inputs, for 8 rows of `from`, the
// thread's first two inputs of its row. K is short enough for FP16 sums.
template <int N, int K>
D void product(float (*c)[4], const A4 *a, const u16 *from) {
  u32 sums[N][2];
#pragma unroll
  for (int j = 0; j < N; j++)
    sums[j][0] = sums[j][1] = 0;
#pragma unroll
  for (int k = 0; k < K; k++) {
    const u32 b0 = *(const u32 *)(from + k * 16),
              b1 = *(const u32 *)(from + k * 16 + 8);
#pragma unroll
    for (int j = 0; j < N; j++)
      mma16(sums[j], a[j * K + k], b0, b1);
  }
#pragma unroll
  for (int j = 0; j < N; j++) {
    c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    add_half(c[j], sums[j]);
  }
}
// h = norm(residual + update) with one warp per row of NT groups of 8, 16
// channels per lane
struct RowNorm {
  int row0, rows, wp, ch;
  A4 gv[2], sv[2], bv[2], half[2], sum[4];
  __device__ __forceinline__ RowNorm(int first_row, int row_limit) {
    row0 = first_row, rows = row_limit, wp = threadIdx.x >> 5,
    ch = (threadIdx.x & 31) * 16;
  }
  __device__ __forceinline__ void load_tables(const u16 *ub, const u16 *gain,
                                              const u16 *shift) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      gv[i] = ldg(gain + ch + i * 8);
      sv[i] = ldg(shift + ch + i * 8);
      bv[i] = ldg(ub + ch + i * 8);
    }
  }
  // what the previous kernel wrote for group n
  __device__ __forceinline__ void load_state(const u16 *res, const int *upd,
                                             int n = 0) {
    const int r = row0 + n * 8 + wp;
    if (r >= rows)
      return;
#pragma unroll
    for (int i = 0; i < 2; i++)
      half[i] = ldg(res + r * 512 + ch + i * 8);
#pragma unroll
    for (int i = 0; i < 4; i++)
      sum[i] = ldg(upd + r * 512 + ch + i * 4);
  }
  __device__ __forceinline__ void finish(u16 (*hs)[520], const u16 *res,
                                         const int *upd, u16 *keep, int *clear,
                                         float eps, bool store, float2 *) {
    float g[16], c[16], b[16];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      halves(g + i * 8, gv[i]);
      halves(c + i * 8, sv[i]);
      halves(b + i * 8, bv[i]);
    }
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int r = row0 + n * 8 + wp;
      u16 *hr = hs[n * 8 + wp] + ch;
      if (r >= rows) {
        *(int4 *)hr = *(int4 *)(hr + 8) = make_int4(0, 0, 0, 0);
        continue;
      }
      if (n)
        load_state(res, upd, n);
      float x[16], m = 0.f, q = 0.f;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        halves(x + i * 8, half[i]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const u32 *u = (const u32 *)&sum[j >> 1] + (j & 1) * 2;
          const int y = i ? high_part(u[0], u[1]) : u[0];
          float &v = x[i * 8 + j];
          v = h2f(f2h(v + h2f(f2h(y * (1.f / FIX) + b[i * 8 + j]))));
          m += v;
          q += v * v;
        }
      }
#pragma unroll
      for (int k = 1; k < 32; k <<= 1) {
        m += shuffle(m, k);
        q += shuffle(q, k);
      }
      m *= 1.f / 512;
      q = rsqrtf(q * (1.f / 512) - m * m + eps);
#pragma unroll
      for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          float &v = x[i * 8 + j];
          v = (v - m) * q * g[i * 8 + j] + c[i * 8 + j];
        }
        const A4 y = pack(x + i * 8);
        *(A4 *)(hr + i * 8) = y;
        if (store && keep)
          *(A4 *)(keep + r * 512 + ch + i * 8) = y;
      }
      if (store)
#pragma unroll
        for (int i = 0; i < 4; i++)
          *(int4 *)(clear + r * 512 + ch + i * 4) = make_int4(0, 0, 0, 0);
    }
  }
};
// h = norm(residual + update) for a block of up to 4 rows, each spread over 8 /
// ROWS warps. A lane takes 4-channel groups c, c + 1, c + 8, c + 9, which one
// 16-byte load of the packed sums covers.
template <int ROWS> struct SpreadNorm {
  static constexpr int SP = ROWS == 1 ? 4 : 8 / ROWS, Q = 4 / SP;
  int row0, rows, lane, wp, me, r, ch[Q];
  bool live;
  u32 gv[Q][2], sv[Q][2], bv[Q][2], half[Q][2];
  int4 sum[Q];
  __device__ __forceinline__ SpreadNorm(int first_row, int row_limit) {
    row0 = first_row, rows = row_limit;
    lane = threadIdx.x & 31, wp = threadIdx.x >> 5, me = wp / SP, r = row0 + me;
    live = wp < ROWS * SP && r < rows;
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const int q = ((wp % SP) * 32 + lane) * Q + i;
      ch[i] = (q >> 2) * 16 + (q & 3) * 2;
    }
  }
  __device__ __forceinline__ void load_tables(const u16 *ub, const u16 *gain,
                                              const u16 *shift) {
#pragma unroll
    for (int i = 0; i < Q; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int c = ch[i] + j * 8;
        gv[i][j] = *(const u32 *)(gain + c);
        sv[i][j] = *(const u32 *)(shift + c);
        bv[i][j] = *(const u32 *)(ub + c);
      }
  }
  // what the previous kernel wrote
  __device__ __forceinline__ void load_state(const u16 *res, const int *upd) {
#pragma unroll
    for (int i = 0; i < Q; i++) {
      half[i][0] = half[i][1] = 0;
      sum[i] = make_int4(0, 0, 0, 0);
      if (live) {
        half[i][0] = *(const u32 *)(res + r * 512 + ch[i]);
        half[i][1] = *(const u32 *)(res + r * 512 + ch[i] + 8);
        sum[i] =
            *(const int4 *)(upd + r * 512 + (ch[i] & ~15) + (ch[i] & 7) * 2);
      }
    }
  }
  __device__ __forceinline__ void finish(u16 (*hs)[520], const u16 *,
                                         const int *, u16 *keep, int *clear,
                                         float eps, bool store, float2 *stat,
                                         bool first = false) {
    for (int i = threadIdx.x; i < 8 * 128; i += 256)
      if ((i >> 7) >= ROWS || row0 + (i >> 7) >= rows)
        *(int2 *)(hs[i >> 7] + (i & 127) * 4) = make_int2(0, 0);
    float x[Q][4], m = 0.f, v = 0.f;
    if (live) {
#pragma unroll
      for (int i = 0; i < Q; i++) {
        int u[4] = {sum[i].x, sum[i].z, high_part(sum[i].x, sum[i].y),
                    high_part(sum[i].z, sum[i].w)};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          u32 a = half[i][j >> 1], b = bv[i][j >> 1];
          a = j & 1 ? a >> 16 : a & 0xffff;
          b = j & 1 ? b >> 16 : b & 0xffff;
          float y =
              first ? h2f(a)
                    : h2f(f2h(h2f(a) + h2f(f2h(u[j] * (1.f / FIX) + h2f(b)))));
          x[i][j] = y;
          m += y;
          v += y * y;
        }
      }
#pragma unroll
      for (int b = 1; b < 32; b <<= 1) {
        m += shuffle(m, b);
        v += shuffle(v, b);
      }
      if (lane == 0)
        stat[wp] = make_float2(m, v);
    }
    __syncthreads();
    if (!live)
      return;
    m = v = 0.f;
#pragma unroll
    for (int i = 0; i < SP; i++) {
      float2 z = stat[me * SP + i];
      m += z.x;
      v += z.y;
    }
    m *= 1.f / 512;
    v = rsqrtf(v * (1.f / 512) - m * m + eps);
#pragma unroll
    for (int i = 0; i < Q; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        u32 a = gv[i][j], b = sv[i][j],
            y = first ? f2h(x[i][j * 2]) | f2h(x[i][j * 2 + 1]) << 16
                      : f2h((x[i][j * 2] - m) * v * h2f(a & 0xffff) +
                            h2f(b & 0xffff)) |
                            f2h((x[i][j * 2 + 1] - m) * v * h2f(a >> 16) +
                                h2f(b >> 16))
                                << 16;
        *(u32 *)(hs[me] + ch[i] + j * 8) = y;
        if (store && keep)
          *(u32 *)(keep + r * 512 + ch[i] + j * 8) = y;
      }
    if (store)
#pragma unroll
      for (int i = 0; i < Q; i++)
        *(int4 *)(clear + r * 512 + (ch[i] & ~15) + (ch[i] & 7) * 2) =
            make_int4(0, 0, 0, 0);
  }
};
// NR rows share the warps of an MLP or head block
template <int ROWS> struct NormFor {
  using type = SpreadNorm<ROWS>;
};
template <> struct NormFor<8> {
  using type = RowNorm;
};
using Norm = NormFor<NR>::type;

#define WR (8 / RA)
#if PA
// One head of RA rows. Keys and values go straight to shared memory, PA cached
// tokens a row at a time; the first window is read before the wait. It finishes
// the previous MLP block and projects q, k and v itself.
static_assert(PA % 64 == 0,
              "a warp fills and reads the window 64 tokens at a time");
struct AttS {
  u16 kst[RA][PA][32];
  u16 vst[RA][PA][32];
  int ix[RA][PA + 8];
  u16 h[8][520];
  union {
    float red[8][96][RA];
    float sc[RA][PA];
  };
  __align__(16) u16 qh[RA][96];
  float mx[8];
  float2 norm[8];
  __align__(16) float acc[8][32];
  float tot[8];
  u16 att[8][40];
};
SHARED(attention, sizeof(AttS))
D void load_window(AttS &s, int me, int sub, int count, const int *ix,
                   const u16 *keys, const u16 *vals, int base) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const A4 zero = {0, 0, 0, 0};
#pragma unroll 1
  for (int p = sub * 64 + g; p - g < count; p += WR * 64)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int q = p + i * 8;
      A4 *k = (A4 *)(s.kst[me][q] + t * 8), *v = (A4 *)(s.vst[me][q] + t * 8);
      if (q < count) {
        i64 at = (i64)s.ix[me][q] * 512 + base;
        cp16(k, keys + at);
        cp16(v, vals + at);
      } else {
        *k = zero;
        *v = zero;
      }
    }
}
D void load_slots(AttS &s, int me, int sub, int count, const int *ix) {
#pragma unroll 1
  for (int p = (sub * 32 + (threadIdx.x & 31)) * 4; p < count; p += WR * 128)
    cp16(s.ix[me] + p, ix + p);
}
extern "C" __global__ void
attention(const u16 *res, const int *upd, const u16 *ub, const u16 *gain,
          const u16 *shift, u16 *keep, int *clear, const u16 *w, const u16 *wb,
          int first, float eps, int *sums, const u16 *wo, u16 *keys, u16 *vals,
          const i64 *slots, const i64 *pool_rows, const i64 *lengths,
          const int *idx, int stride, int max_row, float scale, int rows) {
  launch_dependent_grids();
  extern __shared__ __align__(16) char raw[];
  AttS &s = *(AttS *)raw;
  const int row0 = blockIdx.x * RA, head = blockIdx.y, lane = threadIdx.x & 31,
            wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3,
            tid = threadIdx.x, base = head * 32 + t * 8;
  const int limit = rows < row0 + RA ? rows : row0 + RA, me = wp / WR,
            sub = wp % WR;
  int slot[RA], past = 0, longest = 0;
  const int *ix = idx;
#pragma unroll
  for (int r = 0; r < RA; r++) {
    slot[r] = 0;
    if (row0 + r < limit) {
      slot[r] = (int)slots[row0 + r];
      int n = (int)lengths[row0 + r] - 1;
      longest = n > longest ? n : longest;
      if (r == me) {
        int pr = (int)pool_rows[row0 + r];
        ix = idx + (i64)(pr > max_row ? max_row : pr) * stride;
        past = n;
      }
    }
  }
  int count = past < PA ? past : PA;
  load_slots(s, me, sub, count, ix);
  A4 o[8];
  const A4 *of = (const A4 *)wo;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int k = 0; k < 2; k++)
      o[j * 2 + k] = ldg(of + (((wp * 4 + j) * 32 + head * 2 + k) * 32 + lane));
  A4 a[24];
  const A4 *wf = (const A4 *)w;
#pragma unroll
  for (int p = 0; p < 3; p++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int k = 0; k < 4; k++)
        a[(p * 2 + j) * 4 + k] =
            ldg(wf + (((p * 32 + head * 2 + j) * 32 + wp * 4 + k) * 32 + lane));
  float bias[2] = {0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 2; n++) {
    int u = tid + n * 256;
    if (u < 96 * RA) {
      int c = u / RA;
      bias[n] = h2f(wb[(c >> 5) * 512 + head * 32 + (c & 31)]);
    }
  }
  cute::cp_async_wait<0>();
  __syncthreads();
  load_window(s, me, sub, count, ix, keys, vals, base);

  SpreadNorm<RA> norm(row0, limit);
  norm.load_tables(ub, gain, shift);
  wait_on_dependent_grids();
  norm.load_state(res, upd);
  norm.finish(s.h, res, upd, keep, clear, eps, head == 0, s.norm, first);
  cute::cp_async_wait<0>();
  __syncthreads();
  {
    float c[6][4];
    product<6, 4>(c, a, s.h[g] + wp * 64 + t * 2);
    if constexpr (RA == 1) {
      if (t == 0)
#pragma unroll
        for (int j = 0; j < 6; j++) {
          s.red[wp][j * 16 + g][0] = c[j][0];
          s.red[wp][j * 16 + g + 8][0] = c[j][2];
        }
    } else if (t * 2 < RA) {
#pragma unroll
      for (int j = 0; j < 6; j++) {
        *(float2 *)&s.red[wp][j * 16 + g][t * 2] =
            make_float2(c[j][0], c[j][1]);
        *(float2 *)&s.red[wp][j * 16 + g + 8][t * 2] =
            make_float2(c[j][2], c[j][3]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 2; n++) {
    int u = tid + n * 256;
    if (u < 96 * RA) {
      int c = u / RA, r = u % RA;
      float v = bias[n];
#pragma unroll
      for (int i = 0; i < 8; i++)
        v += s.red[i][c][r];
      u16 hv = (u16)f2h(v);
      s.qh[r][c] = hv;
      if (slot[r] && c >= 32)
        (c < 64 ? keys : vals)[(i64)slot[r] * 512 + head * 32 + (c & 31)] = hv;
    }
  }
  __syncthreads();
  // a lane's 16 bytes of token g are two fragments of a 16 x 16 tile, with the
  // query's channels in the same order
  float mx = -1e30f, own = 0.f, acc[8], tot = 0.f;
  const A4 zero = {0, 0, 0, 0};
  A4 qf = *(A4 *)(s.qh[me] + t * 8);
#pragma unroll
  for (int i = 0; i < 8; i++)
    acc[i] = 0.f;
  if (sub == 0) {
    own = h2f(s.qh[me][lane]) * h2f(s.qh[me][32 + lane]);
#pragma unroll
    for (int b = 1; b < 32; b <<= 1)
      own += shuffle(own, b);
    mx = own = own * scale;
  }
  if (g)
    qf = zero;
#pragma unroll 1
  for (int window = 0; window == 0 || window < longest; window += PA) {
    if (window) {
      count = past - window;
      count = count < 0 ? 0 : count < PA ? count : PA;
      load_slots(s, me, sub, count, ix + window);
      cute::cp_async_wait<0>();
      __syncthreads();
      load_window(s, me, sub, count, ix, keys, vals, base);
      cute::cp_async_wait<0>();
      __syncthreads();
    }
    const float last = mx;
#pragma unroll 1
    for (int p0 = sub * 64; p0 < count; p0 += WR * 64) {
      float c[4][4];
      A4 kf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        kf[i] = *(A4 *)(s.kst[me][p0 + i * 8 + g] + t * 8);
#pragma unroll
      for (int b = 0; b < 4; b++) {
        A4 &x = kf[b * 2], &y = kf[b * 2 + 1], f0 = {x.x, y.x, x.y, y.y};
        c[b][0] = c[b][1] = c[b][2] = c[b][3] = 0.f;
        mma(c[b], f0, qf.x, qf.y);
      }
#pragma unroll
      for (int b = 0; b < 4; b++) {
        A4 &x = kf[b * 2], &y = kf[b * 2 + 1], f1 = {x.z, y.z, x.w, y.w};
        mma(c[b], f1, qf.z, qf.w);
      }
      if (t == 0)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          int p = p0 + i * 8 + g;
          float e = p < count ? c[i >> 1][(i & 1) * 2] * scale : -1e30f;
          s.sc[me][p] = e;
          mx = fmaxf(mx, e);
        }
    }
    mx = fmaxf(mx, shuffle(mx, 4));
    mx = fmaxf(mx, shuffle(mx, 8));
    mx = fmaxf(mx, shuffle(mx, 16));
    mx = fmaxf(mx, shuffle(mx, 1));
    if (lane == 0)
      s.mx[wp] = mx;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < WR; i++)
      mx = i ? fmaxf(mx, s.mx[me * WR + i]) : s.mx[me * WR];
    if (window) {
      float f = exp2f(last - mx);
      tot *= f;
#pragma unroll
      for (int i = 0; i < 8; i++)
        acc[i] *= f;
    } else if (sub == 0 && g == 0) {
      tot = exp2f(own - mx);
      add8(acc, *(A4 *)(s.qh[me] + 64 + t * 8), tot);
    }
#pragma unroll 1
    for (int p0 = sub * 64 + g; p0 - g < count; p0 += WR * 64) {
      A4 v[8];
      float e[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        v[i] = *(A4 *)(s.vst[me][p0 + i * 8] + t * 8);
        e[i] = s.sc[me][p0 + i * 8];
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float y = exp2f(e[i] - mx);
        tot += y;
        add8(acc, v[i], y);
      }
    }
    if (window + PA < longest)
      __syncthreads(); // the next window overwrites this one
  }
#pragma unroll
  for (int b = 4; b < 32; b <<= 1) {
    tot += shuffle(tot, b);
#pragma unroll
    for (int i = 0; i < 8; i++)
      acc[i] += shuffle(acc[i], b);
  }
  if (g == 0) {
    float4 *d = (float4 *)(s.acc[wp] + t * 8);
    d[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    d[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (t == 0)
      s.tot[wp] = tot;
  }
  __syncthreads();
  {
    int d = tid & 31, r = tid >> 5;
    float v = 0.f; // rows past RA stay zero for the 8-column fragment
    if (r < RA && slot[r]) {
      float z = 0.f;
#pragma unroll
      for (int i = 0; i < WR; i++) {
        z += s.tot[r * WR + i];
        v += s.acc[r * WR + i][d];
      }
      v /= z;
    }
    s.att[r][d] = (u16)f2h(v);
  }
  __syncthreads();
  float co[4][4];
  product<4, 2>(co, o, s.att[g] + t * 2);
#pragma unroll
  for (int n = 0; n < 2; n++) {
    int r = t * 2 + n;
    if (r < RA && row0 + r < limit)
#pragma unroll
      for (int j = 0; j < 4; j++)
        add_pair(sums + (row0 + r) * 512, wp * 4 + j, g, co[j][n],
                 co[j][2 + n]);
  }
}
#else
// HB heads of RA rows. Cached keys and values go straight to registers, 64 / HB
// tokens a warp at a time and one step ahead, and the softmax runs along. Two
// heads of a token are one cache line, and blocks that follow each other read
// neighbouring heads of the same tokens.
#define TW (64 / HB)
#define TL (8 / HB)
struct AttS {
  u16 h[8][520];
  float red[8][HB * 96][RA];
  __align__(16) u16 qh[RA][HB][96];
  float2 norm[8];
  __align__(16) float acc[8][HB][32];
  float2 tot[8][HB];
  u16 att[8][HB * 32 + 8];
};
SHARED(attention, sizeof(AttS))
// the slots of tokens p, p + 8, ...
D void load_slots(int *at, const int *ix, int p, int limit) {
#pragma unroll
  for (int i = 0; i < TL; i++)
    at[i] = p + i * 8 < limit ? ix[p + i * 8] : 0;
}
// 16 bytes of each of them for every head, zero from token `count` on
D void load_tokens(A4 *to, const int *at, const u16 *from, int p, int count) {
#pragma unroll
  for (int i = 0; i < TL; i++)
#pragma unroll
    for (int b = 0; b < HB; b++) {
      A4 v = {0, 0, 0, 0};
      if (p + i * 8 < count)
        v = ldg(from + (i64)at[i] * 512 + b * 32);
      to[b * TL + i] = v;
    }
}
// the weights of q, k and v of one head
D void load_qkv(A4 *a, const u16 *w, int head) {
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  const A4 *wf = (const A4 *)w;
#pragma unroll
  for (int p = 0; p < 3; p++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int k = 0; k < 4; k++)
        a[(p * 2 + j) * 4 + k] =
            ldg(wf + (((p * 32 + head * 2 + j) * 32 + wp * 4 + k) * 32 + lane));
}
extern "C" __global__ void
attention(const u16 *res, const int *upd, const u16 *ub, const u16 *gain,
          const u16 *shift, u16 *keep, int *clear, const u16 *w, const u16 *wb,
          int first, float eps, int *sums, const u16 *wo, u16 *keys, u16 *vals,
#if DEPENDENT
          const i64 *slots, const i64 *pool_rows, const i64 *lengths,
          const int *idx, int stride, int max_row, float scale, int rows) {
#else
          const int *cached, int line, float scale, int rows, const char *ahead,
          int ahead_bytes) {
#endif
  launch_dependent_grids();
  extern __shared__ __align__(16) char raw[];
  AttS &s = *(AttS *)raw;
  const int row0 = blockIdx.y * RA, head = blockIdx.x * HB,
            lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2,
            t = lane & 3, tid = threadIdx.x, base = head * 32 + t * 8;
  const int limit = rows < row0 + RA ? rows : row0 + RA, me = wp / WR,
            sub = wp % WR;
  int p0 = sub * TW + g, at[TL], past = 0, slot[RA];
  A4 k[8], v[8], a[24];
#if DEPENDENT
  // the first tokens are on their way before the wait
  const int *ix = idx;
#pragma unroll
  for (int r = 0; r < RA; r++) {
    slot[r] = 0;
    if (row0 + r < limit) {
      slot[r] = (int)slots[row0 + r];
      if (r == me) {
        const int pr = (int)pool_rows[row0 + r];
        ix = idx + (i64)(pr > max_row ? max_row : pr) * stride;
        past = (int)lengths[row0 + r] - 1;
      }
    }
  }
  load_slots(at, ix, p0, past);
  load_tokens(k, at, keys + base, p0, past);
  load_tokens(v, at, vals + base, p0, past);
#else
  const int *ix =
      cached + (i64)(row0 + (me < limit - row0 ? me : 0)) * line + HEAD;
  int2 of_row[RA];
#pragma unroll
  for (int r = 0; r < RA; r++)
    of_row[r] = row0 + r < limit
                    ? *(const int2 *)(cached + (i64)(row0 + r) * line)
                    : make_int2(0, 0);
  load_slots(at, ix, p0, line - HEAD);
#endif
  SpreadNorm<RA> norm(row0, limit);
  norm.load_tables(ub, gain, shift);
#if !DEPENDENT
  norm.load_state(res, upd);
#endif
  load_qkv(a, w, head);
  constexpr int BN = (HB * 96 * RA + 255) / 256;
  float bias[BN];
#pragma unroll
  for (int n = 0; n < BN; n++) {
    bias[n] = 0.f;
    const int u = tid + n * 256;
    if (u < HB * 96 * RA) {
      const int c = u / RA % 96, b = u / RA / 96;
      bias[n] = h2f(wb[(c >> 5) * 512 + (head + b) * 32 + (c & 31)]);
    }
  }
#if DEPENDENT
  wait_on_dependent_grids();
  norm.load_state(res, upd);
#else
  prefetch(ahead, ahead_bytes, blockIdx.x + gridDim.x * blockIdx.y,
           gridDim.x * gridDim.y);
#pragma unroll
  for (int r = 0; r < RA; r++) {
    past = r == me ? of_row[r].x : past;
    slot[r] = of_row[r].y;
  }
  load_tokens(k, at, keys + base, p0, past);
  load_tokens(v, at, vals + base, p0, past);
#endif
  norm.finish(s.h, res, upd, keep, clear, eps, head == 0, s.norm, first);
  __syncthreads();
#pragma unroll
  for (int b = 0; b < HB; b++) {
    float c[6][4];
    if (b)
      load_qkv(a, w, head + b);
    product<6, 4>(c, a, s.h[g] + wp * 64 + t * 2);
    float(*red)[RA] = s.red[wp] + b * 96;
    if constexpr (RA == 1) {
      if (t == 0)
#pragma unroll
        for (int j = 0; j < 6; j++) {
          red[j * 16 + g][0] = c[j][0];
          red[j * 16 + g + 8][0] = c[j][2];
        }
    } else if (t * 2 < RA) {
#pragma unroll
      for (int j = 0; j < 6; j++) {
        *(float2 *)&red[j * 16 + g][t * 2] = make_float2(c[j][0], c[j][1]);
        *(float2 *)&red[j * 16 + g + 8][t * 2] = make_float2(c[j][2], c[j][3]);
      }
    }
  }
  A4 o[4 * 2 * HB];
  const A4 *of = (const A4 *)wo;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int i = 0; i < 2 * HB; i++)
      o[j * 2 * HB + i] =
          ldg(of + (((wp * 4 + j) * 32 + head * 2 + i) * 32 + lane));
  if (p0 - g + WR * TW < past)
    load_slots(at, ix, p0 + WR * TW, past);
  __syncthreads();
#pragma unroll
  for (int n = 0; n < BN; n++) {
    const int u = tid + n * 256;
    if (u < HB * 96 * RA) {
      const int c = u / RA % 96, b = u / RA / 96, r = u % RA;
      float y = bias[n];
#pragma unroll
      for (int i = 0; i < 8; i++)
        y += s.red[i][b * 96 + c][r];
      u16 hv = (u16)f2h(y);
      s.qh[r][b][c] = hv;
      if (slot[r] && c >= 32)
        (c < 64 ? keys
                : vals)[(i64)slot[r] * 512 + (head + b) * 32 + (c & 31)] = hv;
    }
  }
  __syncthreads();
  // Every column of the B fragment is the query, so each lane gets the scores
  // of the tokens whose values it holds.
  A4 qf[HB];
  float mx[HB], tot[HB], acc[HB][8];
#pragma unroll
  for (int b = 0; b < HB; b++) {
    const u16 *mine = s.qh[me][b];
    qf[b] = *(const A4 *)(mine + t * 8);
    mx[b] = -1e30f, tot[b] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++)
      acc[b][i] = 0.f;
    if (sub == 0) {
      float own = h2f(mine[lane]) * h2f(mine[32 + lane]);
#pragma unroll
      for (int i = 1; i < 32; i <<= 1)
        own += shuffle(own, i);
      mx[b] = own * scale;
      if (g == 0) {
        tot[b] = 1.f;
        add8(acc[b], *(const A4 *)(mine + 64 + t * 8), 1.f);
      }
    }
  }
#pragma unroll 1
  while (p0 - g < past) {
    float c[4][4];
    A4 now[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      A4 &x = k[i * 2], &y = k[i * 2 + 1], f0 = {x.x, y.x, x.y, y.y};
      const A4 &q = qf[i * HB / 4];
      c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
      mma(c[i], f0, q.x, q.y);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      A4 &x = k[i * 2], &y = k[i * 2 + 1], f1 = {x.z, y.z, x.w, y.w};
      const A4 &q = qf[i * HB / 4];
      mma(c[i], f1, q.z, q.w);
    }
    const int p = p0;
    p0 += WR * TW;
#pragma unroll
    for (int i = 0; i < 8; i++)
      now[i] = v[i];
    if (p0 - g < past) {
      load_tokens(k, at, keys + base, p0, past);
      load_tokens(v, at, vals + base, p0, past);
      if (p0 - g + WR * TW < past)
        load_slots(at, ix, p0 + WR * TW, past);
    }
#pragma unroll
    for (int b = 0; b < HB; b++) {
      float e[TL], top = mx[b];
#pragma unroll
      for (int i = 0; i < TL; i++) {
        const int n = b * TL + i;
        e[i] = p + i * 8 < past ? c[n >> 1][(n & 1) * 2] * scale : -1e30f;
        top = fmaxf(top, e[i]);
      }
#pragma unroll
      for (int i = 4; i < 32; i <<= 1)
        top = fmaxf(top, shuffle(top, i));
      const float f = exp2f(mx[b] - top);
      mx[b] = top;
      tot[b] *= f;
#pragma unroll
      for (int i = 0; i < 8; i++)
        acc[b][i] *= f;
#pragma unroll
      for (int i = 0; i < TL; i++) {
        const float y = exp2f(e[i] - top);
        tot[b] += y;
        add8(acc[b], now[b * TL + i], y);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < HB; b++) {
#pragma unroll
    for (int i = 4; i < 32; i <<= 1) {
      tot[b] += shuffle(tot[b], i);
#pragma unroll
      for (int n = 0; n < 8; n++)
        acc[b][n] += shuffle(acc[b][n], i);
    }
    if (g == 0) {
      float4 *d = (float4 *)(s.acc[wp][b] + t * 8);
      d[0] = make_float4(acc[b][0], acc[b][1], acc[b][2], acc[b][3]);
      d[1] = make_float4(acc[b][4], acc[b][5], acc[b][6], acc[b][7]);
      if (t == 0)
        s.tot[wp][b] = make_float2(tot[b], mx[b]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < HB; b++) {
    const int d = tid & 31, r = tid >> 5;
    float y = 0.f; // rows past RA stay zero for the 8-column fragment
    if (r < RA && slot[r]) {
      float z = 0.f, top = -1e30f;
#pragma unroll
      for (int i = 0; i < WR; i++)
        top = fmaxf(top, s.tot[r * WR + i][b].y);
#pragma unroll
      for (int i = 0; i < WR; i++) {
        const float2 q = s.tot[r * WR + i][b];
        const float f = exp2f(q.y - top);
        z += q.x * f;
        y += s.acc[r * WR + i][b][d] * f;
      }
      y *= 1.f / z;
    }
    s.att[r][b * 32 + d] = (u16)f2h(y);
  }
  __syncthreads();
  float co[4][4];
  product<4, 2 * HB>(co, o, s.att[g] + t * 2);
#pragma unroll
  for (int n = 0; n < 2; n++) {
    int r = t * 2 + n;
    if (r < RA && row0 + r < limit)
#pragma unroll
      for (int j = 0; j < 4; j++)
        add_pair(sums + (row0 + r) * 512, wp * 4 + j, g, co[j][n],
                 co[j][2 + n]);
  }
}
#endif

// row strides of 16 bytes mod 128 keep the 8 rows of a B fragment in different
// banks
struct MlpS {
  u16 h[RT][520];
  float2 norm[8];
  float red[8][NT][UT][8];
  u16 act[RT][UT + 8];
};
SHARED(mlp, sizeof(MlpS))
// UT units of the hidden layer for 8 * NT rows
extern "C" __global__ void mlp(const u16 *res, const int *upd, const u16 *ub,
                               const u16 *gain, const u16 *shift, u16 *keep,
                               int *clear, int *sums, const u16 *wu,
                               const u16 *bu, const u16 *wd, int rows,
                               float eps, const char *ahead, int ahead_bytes) {
  launch_dependent_grids();
  extern __shared__ __align__(16) char raw[];
  MlpS &s = *(MlpS *)raw;
  constexpr int KT = UT / 16, SHARE = 256 / UT, RS = 8 / SHARE;
  const int u = blockIdx.y, row0 = blockIdx.x * RT, lane = threadIdx.x & 31,
            wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3,
            tid = threadIdx.x;
  Norm norm(row0, rows);
  norm.load_tables(ub, gain, shift);
#if !DEPENDENT
  norm.load_state(res, upd);
#endif
  A4 a[KT * 4], d[4 * KT];
  const A4 *uf = (const A4 *)wu;
  const A4 *df = (const A4 *)wd;
#pragma unroll
  for (int j = 0; j < KT; j++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      a[j * 4 + k] = ldg(uf + (((u * KT + j) * 32 + wp * 4 + k) * 32 + lane));
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int k = 0; k < KT; k++)
      d[j * KT + k] = ldg(df + (((wp * 4 + j) * 128 + u * KT + k) * 32 + lane));
  const int unit = tid / SHARE, mine = tid % SHARE * RS;
  const float bias = h2f(bu[u * UT + unit]);
#if !DEPENDENT
  prefetch(ahead, ahead_bytes, blockIdx.x + gridDim.x * blockIdx.y,
           gridDim.x * gridDim.y);
#endif
  wait_on_dependent_grids();
#if DEPENDENT
  norm.load_state(res, upd);
#endif
  norm.finish(s.h, res, upd, keep, clear, eps, u == 0, s.norm);
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float c[KT][4];
    product<KT, 4>(c, a, s.h[n * 8 + g] + wp * 64 + t * 2);
#pragma unroll
    for (int j = 0; j < KT; j++) {
      *(float2 *)&s.red[wp][n][j * 16 + g][t * 2] =
          make_float2(c[j][0], c[j][1]);
      *(float2 *)&s.red[wp][n][j * 16 + g + 8][t * 2] =
          make_float2(c[j][2], c[j][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int r = 0; r < RS; r++) {
      float v = bias;
#pragma unroll
      for (int i = 0; i < 8; i++)
        v += s.red[i][n][unit][mine + r];
      s.act[n * 8 + mine + r][unit] = (u16)f2h(fmaxf(v, 0.f));
    }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float c[4][4];
    product<4, KT>(c, d, s.act[n * 8 + g] + t * 2);
    int r = row0 + n * 8 + t * 2;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (r < rows)
        add_pair(sums + r * 512, wp * 4 + j, g, c[j][0], c[j][2]);
      if (r + 1 < rows)
        add_pair(sums + (r + 1) * 512, wp * 4 + j, g, c[j][1], c[j][3]);
    }
  }
}

// norm, then 128 logits of 8 * NT rows
struct HeadS {
  u16 h[RT][520];
  float2 norm[8];
  float red[8][NT][128][8];
};
SHARED(head, sizeof(HeadS))
extern "C" __global__ void head(const u16 *res, const int *upd, const u16 *ub,
                                const u16 *gain, const u16 *shift, int *clear,
                                const u16 *w, float *out, int outputs, int rows,
                                float eps) {
  launch_dependent_grids();
  extern __shared__ __align__(16) char raw[];
  HeadS &s = *(HeadS *)raw;
  const int u = blockIdx.y, row0 = blockIdx.x * RT, lane = threadIdx.x & 31,
            wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3,
            tid = threadIdx.x, tiles = (outputs + 15) / 16;
  const int unit = tid & 127, rp0 = (tid >> 7) * 4, col = u * 128 + unit;
  Norm norm(row0, rows);
  norm.load_tables(ub, gain, shift);
#if !DEPENDENT
  norm.load_state(res, upd);
#endif
  A4 a[32];
  const A4 *wf = (const A4 *)w;
  const A4 zero = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int k = 0; k < 4; k++) {
      a[j * 4 + k] = zero;
      if (u * 8 + j < tiles)
        a[j * 4 + k] = ldg(wf + (((u * 8 + j) * 32 + wp * 4 + k) * 32 + lane));
    }
  wait_on_dependent_grids();
#if DEPENDENT
  norm.load_state(res, upd);
#endif
  norm.finish(s.h, res, upd, 0, clear, eps, u == 0, s.norm);
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float c[8][4];
    product<8, 4>(c, a, s.h[n * 8 + g] + wp * 64 + t * 2);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      *(float2 *)&s.red[wp][n][j * 16 + g][t * 2] =
          make_float2(c[j][0], c[j][1]);
      *(float2 *)&s.red[wp][n][j * 16 + g + 8][t * 2] =
          make_float2(c[j][2], c[j][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int rp = rp0; rp < rp0 + 4; rp++) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++)
        v += s.red[i][n][unit][rp];
      const int r = row0 + n * 8 + rp;
      if (r < rows && col < outputs)
        out[r * outputs + col] = v;
    }
}

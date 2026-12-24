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
D int high_part(int lo, int hi) { return hi - (lo >> 31); }

SHARED(embed, 0)
// clears the summation buffers and embeds one row per block
extern "C" __global__ void
embed(const i64 *tokens, const i64 *lengths, const i64 *pool_rows,
      const i64 *phones, const u16 *audio, const u16 *table, const u16 *alpha,
      u16 *out, int *sums, int max_row, int max_position, int rows, int words) {
  launch_next();
  const int row = blockIdx.x, ch = threadIdx.x * 2;
  float scale = h2f(*alpha);
  wait_previous();
  for (int i = row * 1024 + threadIdx.x * 4; i < words && i < (row + 1) * 1024;
       i += 1024)
    *(int4 *)(sums + i) = make_int4(0, 0, 0, 0);
  if (row < rows) {
    int pr = (int)pool_rows[row];
    if (pr > max_row)
      pr = max_row;
    int position = (int)lengths[row] - 1 - (int)phones[pr];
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
// h = norm(residual + update): one warp per row and 8-row group, 16 channels
// per lane
D void finish_norm(u16 (*hs)[520], const u16 *res, const int *upd,
                   const u16 *ub, const u16 *gain, const u16 *shift, u16 *keep,
                   int *clear, int row0, int rows, float eps, bool store) {
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  const int ch = lane * 16;
  float gv[16], sv[16], bv[16];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    A4 x = ldg(gain + ch + i * 8), y = ldg(shift + ch + i * 8),
       z = ldg(ub + ch + i * 8);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      u32 xx = ((u32 *)&x)[j], yy = ((u32 *)&y)[j], zz = ((u32 *)&z)[j];
      int q = i * 8 + j * 2;
      gv[q] = h2f(xx & 0xffff);
      gv[q + 1] = h2f(xx >> 16);
      sv[q] = h2f(yy & 0xffff);
      sv[q + 1] = h2f(yy >> 16);
      bv[q] = h2f(zz & 0xffff);
      bv[q + 1] = h2f(zz >> 16);
    }
  }
  wait_previous();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    int r = row0 + n * 8 + wp;
    u16 *hr = hs[n * 8 + wp] + ch;
    if (r >= rows) {
      *(int4 *)hr = make_int4(0, 0, 0, 0);
      *(int4 *)(hr + 8) = make_int4(0, 0, 0, 0);
      continue;
    }
    float x[16], m = 0.f, q = 0.f;
    int uw[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int4 v = *(const int4 *)(upd + r * 512 + ch + i * 4);
      uw[i * 4] = v.x;
      uw[i * 4 + 1] = v.y;
      uw[i * 4 + 2] = v.z;
      uw[i * 4 + 3] = v.w;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int4 rv = *(const int4 *)(res + r * 512 + ch + i * 8);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        u32 half = ((u32 *)&rv)[j >> 1];
        half = (j & 1) ? half >> 16 : half & 0xffff;
        int uu = i ? high_part(uw[2 * j], uw[2 * j + 1]) : uw[2 * j];
        const float v =
            h2f(f2h(h2f(half) + h2f(f2h(uu * (1.f / FIX) + bv[i * 8 + j]))));
        x[i * 8 + j] = v;
        m += v;
        q += v * v;
      }
    }
#pragma unroll
    for (int b = 1; b < 32; b <<= 1) {
      m += shuffle(m, b);
      q += shuffle(q, b);
    }
    m *= 1.f / 512;
    q = rsqrt(q * (1.f / 512) - m * m + eps);
    int4 out[2];
#pragma unroll
    for (int j = 0; j < 8; j++)
      ((u32 *)out)[j] =
          f2h((x[2 * j] - m) * q * gv[2 * j] + sv[2 * j]) |
          (f2h((x[2 * j + 1] - m) * q * gv[2 * j + 1] + sv[2 * j + 1]) << 16);
    *(int4 *)hr = out[0];
    *(int4 *)(hr + 8) = out[1];
    if (store) {
      if (keep) {
        *(int4 *)(keep + r * 512 + ch) = out[0];
        *(int4 *)(keep + r * 512 + ch + 8) = out[1];
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
        *(int4 *)(clear + r * 512 + ch + i * 4) = make_int4(0, 0, 0, 0);
    }
  }
}
// h = norm(residual + update) for a block of up to 4 rows, each spread over 8 /
// ROWS warps. A lane takes 4-channel groups c, c + 1, c + 8, c + 9, which one
// 16-byte load of the packed sums covers.
template <int ROWS>
D void finish_norm_spread(u16 (*hs)[520], const u16 *res, const int *upd,
                          const u16 *ub, const u16 *gain, const u16 *shift,
                          u16 *keep, int *clear, int row0, int rows, float eps,
                          bool store, bool first, float2 *stat) {
  constexpr int SP = ROWS == 1 ? 4 : 8 / ROWS, Q = 4 / SP;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, me = wp / SP,
            r = row0 + me;
  const bool live = wp < ROWS * SP && r < rows;
  int ch[Q];
  u32 gv[Q][2], sv[Q][2], bv[Q][2];
#pragma unroll
  for (int i = 0; i < Q; i++) {
    int q = ((wp % SP) * 32 + lane) * Q + i;
    ch[i] = (q >> 2) * 16 + (q & 3) * 2;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      int c = ch[i] + j * 8;
      gv[i][j] = *(const u32 *)(gain + c);
      sv[i][j] = *(const u32 *)(shift + c);
      bv[i][j] = *(const u32 *)(ub + c);
    }
  }
  for (int i = threadIdx.x; i < 8 * 128; i += 256)
    if ((i >> 7) >= ROWS || row0 + (i >> 7) >= rows)
      *(int2 *)(hs[i >> 7] + (i & 127) * 4) = make_int2(0, 0);
  wait_previous();
  float x[Q][4], m = 0.f, v = 0.f;
  if (live) {
    u32 half[Q][2];
    int4 sum[Q];
#pragma unroll
    for (int i = 0; i < Q; i++) {
      half[i][0] = *(const u32 *)(res + r * 512 + ch[i]);
      half[i][1] = *(const u32 *)(res + r * 512 + ch[i] + 8);
      sum[i] = *(const int4 *)(upd + r * 512 + (ch[i] & ~15) + (ch[i] & 7) * 2);
    }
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
  if (live) {
    m = v = 0.f;
#pragma unroll
    for (int i = 0; i < SP; i++) {
      float2 z = stat[me * SP + i];
      m += z.x;
      v += z.y;
    }
    m *= 1.f / 512;
    v = rsqrt(v * (1.f / 512) - m * m + eps);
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
}
// One head of RA rows. Keys and values go straight to shared memory, PA cached
// tokens a row at a time; the first window is read before the wait. It finishes
// the previous MLP block and projects q, k and v itself.
#define WR (8 / RA)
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
  launch_next();
  extern __shared__ __align__(16) char raw[];
  AttS &s = *(AttS *)raw;
  const int row0 = blockIdx.y * RA, head = blockIdx.x, lane = threadIdx.x & 31,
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
  cp_wait();
  __syncthreads();
  load_window(s, me, sub, count, ix, keys, vals, base);

  finish_norm_spread<RA>(s.h, res, upd, ub, gain, shift, keep, clear, row0,
                         limit, eps, head == 0, first, s.norm);
  cp_wait();
  __syncthreads();
  {
    float c[6][4];
#pragma unroll
    for (int j = 0; j < 6; j++)
      c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const u16 *hp = s.h[g] + (wp * 4 + k) * 16 + t * 2;
      u32 b0 = *(const u32 *)hp, b1 = *(const u32 *)(hp + 8);
#pragma unroll
      for (int j = 0; j < 6; j++)
        mma(c[j], a[j * 4 + k], b0, b1);
    }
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
      cp_wait();
      __syncthreads();
      load_window(s, me, sub, count, ix, keys, vals, base);
      cp_wait();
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
      float f = exp2_fast(last - mx);
      tot *= f;
#pragma unroll
      for (int i = 0; i < 8; i++)
        acc[i] *= f;
    } else if (sub == 0 && g == 0) {
      tot = exp2_fast(own - mx);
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
        float y = exp2_fast(e[i] - mx);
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
#pragma unroll
  for (int j = 0; j < 4; j++)
    co[j][0] = co[j][1] = co[j][2] = co[j][3] = 0.f;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const u16 *hp = s.att[g] + k * 16 + t * 2;
    u32 b0 = *(const u32 *)hp, b1 = *(const u32 *)(hp + 8);
#pragma unroll
    for (int j = 0; j < 4; j++)
      mma(co[j], o[j * 2 + k], b0, b1);
  }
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
// row strides of 16 bytes mod 128 keep the 8 rows of a B fragment in different
// banks
struct MlpS {
  u16 h[RT][520];
  float2 norm[8];
  float red[8][NT][64][8];
  u16 act[RT][72];
};
SHARED(mlp, sizeof(MlpS))
extern "C" __global__ void mlp(const u16 *res, const int *upd, const u16 *ub,
                               const u16 *gain, const u16 *shift, u16 *keep,
                               int *clear, int *sums, const u16 *wu,
                               const u16 *bu, const u16 *wd, int rows,
                               float eps) {
  launch_next();
  extern __shared__ char raw[];
  MlpS &s = *(MlpS *)raw;
  const int u = blockIdx.x, row0 = blockIdx.y * RT, lane = threadIdx.x & 31,
            wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3,
            tid = threadIdx.x;
  A4 a[16], d[16];
  const A4 *uf = (const A4 *)wu;
  const A4 *df = (const A4 *)wd;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int k = 0; k < 4; k++) {
      a[j * 4 + k] = ldg(uf + (((u * 4 + j) * 32 + wp * 4 + k) * 32 + lane));
      d[j * 4 + k] = ldg(df + (((wp * 4 + j) * 128 + u * 4 + k) * 32 + lane));
    }
  const int unit = tid >> 2;
  float bias = h2f(bu[u * 64 + unit]);

  if constexpr (NR < 8)
    finish_norm_spread<NR>(s.h, res, upd, ub, gain, shift, keep, clear, row0,
                           rows, eps, u == 0, false, s.norm);
  else
    finish_norm(s.h, res, upd, ub, gain, shift, keep, clear, row0, rows, eps,
                u == 0);
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float c[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const u16 *hp = s.h[n * 8 + g] + (wp * 4 + k) * 16 + t * 2;
      u32 b0 = *(const u32 *)hp, b1 = *(const u32 *)(hp + 8);
#pragma unroll
      for (int j = 0; j < 4; j++)
        mma(c[j], a[j * 4 + k], b0, b1);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      *(float2 *)&s.red[wp][n][j * 16 + g][t * 2] =
          make_float2(c[j][0], c[j][1]);
      *(float2 *)&s.red[wp][n][j * 16 + g + 8][t * 2] =
          make_float2(c[j][2], c[j][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) { // 256 threads: 64 units x 4 row pairs
    int rp = (tid & 3) * 2;
    float v0 = bias, v1 = bias;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float2 z = *(float2 *)&s.red[i][n][unit][rp];
      v0 += z.x;
      v1 += z.y;
    }
    s.act[n * 8 + rp][unit] = (u16)f2h(fmaxf(v0, 0.f));
    s.act[n * 8 + rp + 1][unit] = (u16)f2h(fmaxf(v1, 0.f));
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float c[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const u16 *hp = s.act[n * 8 + g] + k * 16 + t * 2;
      u32 b0 = *(const u32 *)hp, b1 = *(const u32 *)(hp + 8);
#pragma unroll
      for (int j = 0; j < 4; j++)
        mma(c[j], d[j * 4 + k], b0, b1);
    }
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
  launch_next();
  extern __shared__ __align__(16) char raw[];
  HeadS &s = *(HeadS *)raw;
  const int u = blockIdx.x, row0 = blockIdx.y * RT, lane = threadIdx.x & 31,
            wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3,
            tid = threadIdx.x, tiles = (outputs + 15) / 16;
  const int unit = tid & 127, rp0 = (tid >> 7) * 4, col = u * 128 + unit;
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
  if constexpr (NR < 8)
    finish_norm_spread<NR>(s.h, res, upd, ub, gain, shift, 0, clear, row0, rows,
                           eps, u == 0, false, s.norm);
  else
    finish_norm(s.h, res, upd, ub, gain, shift, 0, clear, row0, rows, eps,
                u == 0);
  __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float c[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++)
      c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const u16 *hp = s.h[n * 8 + g] + (wp * 4 + k) * 16 + t * 2;
      u32 b0 = *(const u32 *)hp, b1 = *(const u32 *)(hp + 8);
#pragma unroll
      for (int j = 0; j < 8; j++)
        mma(c[j], a[j * 4 + k], b0, b1);
    }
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

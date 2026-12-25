// The V5 diffusion transformer over FP16 tokens in tiles: 64 tokens of a row,
// [strip of 8 channels][64 tokens][8 channels], which is how wgmma reads an
// operand, so a tile moves in whole pieces. A row owns `row_tiles` tiles in
// every buffer; its first one holds the frames of the voice just before the
// target, for the position convolutions, and its tokens start at the second.
// `tiles` lists the tiles a launch works on, its length first; blocks past the
// end of the list return at once.
#define TILE 64
#define TILE_BYTES(channels) ((i64)(channels) * TILE * 2)
struct Row {
  int tokens;        // of the target
  int prefix;        // tokens of the voice before them
  int still;         // tokens at the start whose mel is given and stays zero
  int reuse;         // whether this step takes the middle blocks' last residual
  const char *voice; // the voice's keys and values
};
D float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
D float gelu(float x) {
  return .5f * x *
         (1.f + tanh_approx(.7978845608028654f * (x + .044715f * x * x * x)));
}
D u32 pack2(float a, float b) {
#if __CUDA_ARCH__ >= 900
  u32 d; // one instruction for both halves
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(b), "f"(a));
  return d;
#else
  return f2h(a) | f2h(b) << 16;
#endif
}
D float low(u32 v) { return h2f(v & 0xffff); }
D float high(u32 v) { return h2f(v >> 16); }
D u32 fma2(u32 a, u32 b, u32 c) { // on two halves at once
  u32 d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
D u32 twice(float x) {
  const u32 h = f2h(x);
  return h | h << 16;
}

#if WGMMA
// Barriers of the shared memory slots. A slot is filled by TMA copies or by
// threads, then read by the warps that multiply, then free again.
D void barrier_init(u64 *b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(address(b)),
               "r"(count)
               : "memory");
}
D void barrier_arrive(u64 *b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(address(b))
               : "memory");
}
D void barrier_expect(u64 *b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   address(b)),
               "r"(bytes)
               : "memory");
}
D void barrier_wait(u64 *b, u32 parity) {
  u32 done;
  do
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, "
                 "[%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(address(b)), "r"(parity)
                 : "memory");
  while (!done);
}
D void barriers_ready() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
D void bulk(void *to, const void *from, u32 bytes, u64 *barrier) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
               "bytes [%0], [%1], %2, [%3];" ::"r"(address(to)),
               "l"(from), "r"(bytes), "r"(address(barrier))
               : "memory");
}
// lane 0 of a warp speaks for it
#define FIRST_LANE ((threadIdx.x & 31) == 0)
#else
D void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int PENDING> D void cp_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
}
D u32 address(const void *p) { return (u32)__cvta_generic_to_shared(p); }
// a 16 x 16 first operand: 16 tokens from `at` of two strips `stride` pieces
// of 16 bytes apart
D A4 rows16(const A4 *at, int stride) {
  const int lane = threadIdx.x & 31;
  A4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(address(at + (lane >> 4) * stride + (lane & 15))));
  return v;
}
// the same pieces as second operands: of 8 channels of the first strip x and y,
// of the second z and w, each over 16 tokens
D A4 columns16(const A4 *at, int stride) {
  const int lane = threadIdx.x & 31;
  A4 v;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(address(at + (lane >> 4) * stride + (lane & 15))));
  return v;
}
// 16 rows by COLUMNS strips, over one unit of 16 channels
template <int COLUMNS>
D void multiply_unit(u32 (*part)[2], const A4 &a, const A4 *weight) {
#pragma unroll
  for (int n = 0; n < COLUMNS / 2; n++) {
    mma16(part[n * 2], a, weight[n].x, weight[n].z);
    mma16(part[n * 2 + 1], a, weight[n].y, weight[n].w);
  }
}
template <int COLUMNS> D void fold(float (*acc)[4], u32 (*part)[2]) {
#pragma unroll
  for (int n = 0; n < COLUMNS; n++) {
    add_half(acc[n], part[n]);
    part[n][0] = part[n][1] = 0;
  }
}
#endif

#ifdef INPUTS
// y = x W + b for WG tiles by OUT outputs a block. The input comes in chunks of
// 64 channels, RING of them at a time. NORM takes the layer norm first, from
// the sums that the kernel which wrote the tokens left in `sums`, and scales
// and shifts it. FINISH:
#define PLAIN 0
#define GELU 1
#define GATED 2  // hidden + gate * y, and its sums
#define ROTARY 3 // queries, keys and values; positions turn the first head
#define ADDED 4  // hidden + y
constexpr int CHUNK = 64, CHUNKS = INPUTS / CHUNK, NW = OUT / 8;
struct Outputs {
  char *out;
  const char *hidden;
  float2 *new_sums;
  const Row *rows;
  const float2 *phases;
  int row_tiles;
};
// A thread's sums of tokens `token` and `token` + 8 and of two channels in each
// of COLUMNS strips, the first of them strip `start` of all outputs. `late` has
// what the outputs meet here: the gate, or FP8's bias. `ready` returns when the
// sums are there and whether to go on.
template <int COLUMNS, class Ready>
D void finish(const float (*acc)[4], const u16 *late, int start, int tile,
              int token, const Outputs &to, float weight_scale, Ready ready) {
  // loads come before the stores, which might hit the same memory for all the
  // compiler knows; 256 outputs have registers for a quarter of them, since
  // nine warps fit on an SM with at most 168 registers each
  constexpr int TURN = COLUMNS > 16 ? 8 : COLUMNS, THIRD = OUTPUTS / 3 / 8,
                TURNED = COLUMNS < 8 ? COLUMNS : 8;
  const int j = threadIdx.x & 3;
  const i64 at =
      tile * TILE_BYTES(OUTPUTS) + (i64)start * TILE * 16 + token * 16 + j * 4;
  u32 old[TURN][2];
  float2 turn[TURNED][2];
  const int strip = FINISH == ROTARY ? start % THIRD : 0;
  const bool turns = FINISH == ROTARY && start < THIRD * 2 && strip < 8;
  if (FINISH == GATED || FINISH == ADDED)
#pragma unroll
    for (int i = 0; i < TURN * 2; i++)
      old[i / 2][i % 2] =
          *(const u32 *)(to.hidden + at + (i / 2 * TILE + i % 2 * 8) * 16);
  if (!ready())
    return;
  float total[2] = {0.f, 0.f}, square[2] = {0.f, 0.f};
#pragma unroll
  for (int m = 0; m < COLUMNS; m++) {
    // the channels that turn go last, when the others have left registers free
    const int n = FINISH == ROTARY ? COLUMNS - 1 - m : m;
    if (n == TURNED - 1 && turns)
#pragma unroll
      for (int i = 0; i < TURNED * 2; i++)
        turn[i / 2][i % 2] =
            to.phases[(i64)(to.rows[tile / to.row_tiles].prefix +
                            (tile % to.row_tiles - 1) * TILE + token +
                            i % 2 * 8) *
                          32 +
                      (strip + i / 2) * 4 + j];
    if (n && n % TURN == 0 && (FINISH == GATED || FINISH == ADDED))
#pragma unroll
      for (int i = 0; i < TURN * 2; i++)
        old[i / 2][i % 2] =
            *(const u32 *)(to.hidden + at +
                           ((n + i / 2) * TILE + i % 2 * 8) * 16);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float p = acc[n][h * 2], q = acc[n][h * 2 + 1];
      const u32 last =
          FP8 || FINISH == GATED ? *(const u32 *)(late + n * 8 + j * 2) : 0;
      if (FP8)
        p = p * weight_scale + low(last), q = q * weight_scale + high(last);
      if (FINISH == GELU)
        p = gelu(p), q = gelu(q);
      if (FINISH == ROTARY && n < TURNED && turns) {
        const float2 r = turn[n][h];
        const float t = p * r.x - q * r.y;
        q = p * r.y + q * r.x, p = t;
      }
      if (FINISH == ADDED)
        p += low(old[n % TURN][h]), q += high(old[n % TURN][h]);
      if (FINISH == GATED) {
        p = low(old[n % TURN][h]) + low(last) * p;
        q = high(old[n % TURN][h]) + high(last) * q;
        total[h] += p + q, square[h] += p * p + q * q;
      }
      *(u32 *)(to.out + at + (n * TILE + h * 8) * 16) = pack2(p, q);
    }
  }
  if (FINISH == GATED)
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int m = 1; m < 4; m <<= 1)
        total[h] += shuffle(total[h], m), square[h] += shuffle(square[h], m);
      if (j == 0)
        to.new_sums[((i64)tile * (OUTPUTS / 8 / COLUMNS) + start / COLUMNS) *
                        TILE +
                    token + h * 8] = make_float2(total[h], square[h]);
    }
}
// what the layer norm multiplies a token by and adds to it, on two halves
D void token_norm(u32 &inverse, u32 &minus, const float2 *sums, int parts) {
  float m = 0.f, q = 0.f;
#pragma unroll 8
  for (int i = 0; i < parts; i++) {
    const float2 v = sums[i * TILE];
    m += v.x, q += v.y;
  }
  m *= 1.f / INPUTS;
  q = rsqrt(q * (1.f / INPUTS) - m * m + 1e-6f);
  inverse = twice(q), minus = twice(-m * q);
}

#if WGMMA
// With NORM some warps take the layer norm of a chunk in place.
constexpr int WIDE = FP8 ? 16 : 8, STRIPS = CHUNK / WIDE,
              HELD = CHUNKS < RING ? CHUNKS : RING,
              PRODUCERS = NORM ? 64 * WG : 32;
struct S {
  __align__(16) A4 a[RING][WG][CHUNK / 8][TILE];
  __align__(16) A4 b[RING][STRIPS][OUT];
  __align__(16) u16 late[OUT]; // what the outputs meet at the end: the gate, or
                               // FP8's bias
  __align__(16) u16 affine[2][NORM ? INPUTS : 8]; // scale and shift
  // the chunk is here, normalized, and used
  __align__(16) u64 arrived[RING], ready[RING], empty[RING];
};
SHARED(project, sizeof(S))
#if FP8
D u32 fp8(u32 a, u32 b) { // two pairs of halves to four bytes
  u16 x, y;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(x) : "r"(a));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(y) : "r"(b));
  return x | (u32)y << 16;
}
#endif
extern "C" __global__ void
project(const char *x, const char *weight, const u16 *bias, char *out,
        const char *hidden, const u16 *gate, const float2 *sums, int parts,
        const u16 *scale, const u16 *shift, float2 *new_sums, const int *tiles,
        const Row *rows, const float2 *phases, int row_tiles,
        float weight_scale) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5,
            g = threadIdx.x >> 7, y = blockIdx.y;
  const char *w = weight + (i64)y * CHUNKS * sizeof(s.b[0]);
  // two arrivals fill a slot, its weights' and its inputs'
  u64 *const filled = NORM ? s.arrived : s.ready;
  if (threadIdx.x == WG * 128) {
#pragma unroll
    for (int i = 0; i < RING; i++) {
      barrier_init(&filled[i], 2);
      if (NORM)
        barrier_init(&s.ready[i], PRODUCERS);
      barrier_init(&s.empty[i], WG * 4);
    }
    barriers_ready();
#pragma unroll
    for (int i = 0; i < HELD; i++) {
      barrier_expect(&filled[i], sizeof(s.b[0]));
      bulk(s.b[i], w + (i64)i * sizeof(s.b[0]), sizeof(s.b[0]), &filled[i]);
    }
  }
  float acc[NW][4];
#pragma unroll
  for (int n = 0; n < NW; n++) {
    const u32 b = *(const u32 *)(bias + y * OUT + n * 8 + (lane & 3) * 2);
    acc[n][0] = acc[n][2] = FP8 ? 0.f : low(b);
    acc[n][1] = acc[n][3] = FP8 ? 0.f : high(b);
  }
  if ((FP8 || FINISH == GATED) && threadIdx.x < OUT / 8)
    *(A4 *)(s.late + threadIdx.x * 8) =
        ldg((FP8 ? bias : gate) + y * OUT + threadIdx.x * 8);
  if (NORM && threadIdx.x < INPUTS / 8) {
    *(A4 *)(s.affine[0] + threadIdx.x * 8) = ldg(scale + threadIdx.x * 8);
    *(A4 *)(s.affine[1] + threadIdx.x * 8) = ldg(shift + threadIdx.x * 8);
  }
  __syncthreads();
  wait_previous();
  const int count = tiles[0], first = blockIdx.x * WG;
  if (first >= count) {
    if (threadIdx.x == WG * 128)
#pragma unroll
      for (int i = 0; i < HELD; i++) {
        barrier_arrive(&filled[i]);
        barrier_wait(&filled[i], 0);
      }
    return;
  }
  if (g == WG || threadIdx.x >= WG * 128) { // the producers, a token each
    const int me = threadIdx.x - WG * 128, row = me & 63, mine = me >> 6;
    if (!NORM && me)
      return;
    const auto fetch = [&](int c) {
      const int slot = c % RING;
      barrier_expect(&filled[slot], sizeof(s.a[0]));
#pragma unroll
      for (int i = 0; i < WG; i++)
        bulk(s.a[slot][i],
             x + tiles[1 + min(first + i, count - 1)] * TILE_BYTES(INPUTS) +
                 c * TILE_BYTES(CHUNK),
             sizeof(s.a[0][0]), &filled[slot]);
    };
    if (me == 0)
#pragma unroll
      for (int i = 0; i < HELD; i++)
        fetch(i);
    // the thread that copies stays RING - 1 chunks ahead of the normalizing
    const auto refill = [&](int c) {
      const int slot = c % RING;
      barrier_wait(&s.empty[slot], c / RING - 1 & 1);
      barrier_expect(&filled[slot], sizeof(s.b[0]));
      bulk(s.b[slot], w + (i64)c * sizeof(s.b[0]), sizeof(s.b[0]),
           &filled[slot]);
      fetch(c);
    };
#if NORM
    u32 inverse, minus;
    token_norm(inverse, minus,
               sums +
                   (i64)tiles[1 + min(first + mine, count - 1)] * parts * TILE +
                   row,
               parts);
#pragma unroll 1
    for (int c = 0; c < CHUNKS; c++) {
      const int slot = c % RING;
      if (me == 0 && c + LEAD >= RING && c + LEAD < CHUNKS)
        refill(c + LEAD);
      barrier_wait(&s.arrived[slot], c / RING & 1);
#pragma unroll
      for (int k = 0; k < STRIPS; k++) {
        // a 16-byte piece of 8 channels, and with FP8 the next one with it. The
        // bytes land where this thread has read already.
        u32 v[4];
#pragma unroll
        for (int e = 0; e < WIDE / 8; e++) {
          const int strip = k * (WIDE / 8) + e;
          const A4 p = s.a[slot][mine][strip][row],
                   a = *(const A4 *)(s.affine[0] + (c * 8 + strip) * 8),
                   b = *(const A4 *)(s.affine[1] + (c * 8 + strip) * 8);
          const u32 h[4] = {fma2(fma2(p.x, inverse, minus), a.x, b.x),
                            fma2(fma2(p.y, inverse, minus), a.y, b.y),
                            fma2(fma2(p.z, inverse, minus), a.z, b.z),
                            fma2(fma2(p.w, inverse, minus), a.w, b.w)};
#if FP8
          v[e * 2] = fp8(h[0], h[1]), v[e * 2 + 1] = fp8(h[2], h[3]);
#else
          v[0] = h[0], v[1] = h[1], v[2] = h[2], v[3] = h[3];
#endif
        }
        const A4 r = {v[0], v[1], v[2], v[3]};
        s.a[slot][mine][k][row] = r;
      }
      publish_writes();
      barrier_arrive(&s.ready[slot]);
    }
#else
#pragma unroll 1
    for (int c = RING; c < CHUNKS; c++)
      refill(c);
#endif
    return;
  }
#pragma unroll 1
  for (int c = 0; c < CHUNKS; c++) {
    const int slot = c % RING;
    barrier_wait(&s.ready[slot], c / RING & 1);
    begin_wgmma();
#pragma unroll
    for (int u = 0; u < STRIPS; u += 2)
#if FP8
      wgmma8
#else
      wgmma
#endif
          (acc[0], describe(s.a[slot][g][u], TILE, 8),
           describe(s.b[slot][u], OUT, 8));
    commit_wgmma();
    if (c > 0) {
      FINISH_WGMMA(1);
      if (FIRST_LANE)
        barrier_arrive(&s.empty[(c - 1) % RING]);
    }
  }
  finish<NW>(acc, s.late, y * NW, tiles[1 + min(first + g, count - 1)],
             (wp & 3) * 16 + (lane >> 2),
             {out, hidden, new_sums, rows, phases, row_tiles}, weight_scale,
             [&] {
               FINISH_WGMMA(0);
               return first + g < count;
             });
}
#else
// WO warps next to each other take COLUMNS strips of outputs each, for MA times
// 16 tokens. The weights come from global memory straight to registers, UN
// units of 16 inputs ahead, and the sums are FP16 for two chunks at a time.
constexpr int COLUMNS = NW / WO, SPLIT = 4 / MA, THREADS = WG * SPLIT * WO * 32,
              UNITS = CHUNK / 16;
struct S {
  __align__(16) A4 a[RING][WG][CHUNK / 8][TILE];
  __align__(16) u16 late[OUT];
  // two channels of a unit's two strips, their scales and shifts
  __align__(16) A4 affine[NORM ? INPUTS / 16 : 1][4];
  float2 sums[WG][NORM ? 4 : 1][TILE];
};
SHARED(project, sizeof(S))
extern "C" __global__ void
project(const char *x, const char *weight, const u16 *bias, char *out,
        const char *hidden, const u16 *gate, const float2 *sums, int parts,
        const u16 *scale, const u16 *shift, float2 *new_sums, const int *tiles,
        const Row *rows, const float2 *phases, int row_tiles,
        float weight_scale) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, wo = wp % WO,
            across = wp / WO, g = across / SPLIT,
            token = across % SPLIT * MA * 16, y = blockIdx.y,
            fragment = wo * COLUMNS / 2;
  const A4 *w = (const A4 *)weight + (i64)y * CHUNKS * UNITS * (OUT / 16) * 32;
  float acc[MA][COLUMNS][4];
  u32 part[MA][COLUMNS][2];
#pragma unroll
  for (int n = 0; n < COLUMNS; n++) {
    const u32 b =
        *(const u32 *)(bias + (y * NW + wo * COLUMNS + n) * 8 + (lane & 3) * 2);
#pragma unroll
    for (int m = 0; m < MA; m++) {
      acc[m][n][0] = acc[m][n][2] = low(b);
      acc[m][n][1] = acc[m][n][3] = high(b);
      part[m][n][0] = part[m][n][1] = 0;
    }
  }
  if (FINISH == GATED && threadIdx.x < OUT / 8)
    *(A4 *)(s.late + threadIdx.x * 8) = ldg(gate + y * OUT + threadIdx.x * 8);
#if NORM
  for (int i = threadIdx.x; i < INPUTS / 4; i += THREADS) {
    const int at = i / 4 * 16 + i % 4 * 2;
    const A4 v = {*(const u32 *)(scale + at), *(const u32 *)(scale + at + 8),
                  *(const u32 *)(shift + at), *(const u32 *)(shift + at + 8)};
    s.affine[i / 4][i % 4] = v;
  }
#endif
  Fragments<UN, COLUMNS / 2> next;
  next.template load<OUT / 16>(w, 0, fragment);
  wait_previous();
  const int count = tiles[0], first = blockIdx.x * WG;
  if (first >= count)
    return;
  const auto stage = [&](int c) {
    if (c < CHUNKS)
#pragma unroll
      for (int i = threadIdx.x; i < WG * 8 * TILE; i += THREADS) {
        const int k = i / (8 * TILE), piece = i % (8 * TILE);
        cp16(s.a[c % RING][k][0] + piece,
             x + tiles[1 + min(first + k, count - 1)] * TILE_BYTES(INPUTS) +
                 c * TILE_BYTES(CHUNK) + piece * 16);
      }
    cp_commit();
  };
#pragma unroll
  for (int c = 0; c < RING - 1; c++)
    stage(c);
  const int tile = tiles[1 + min(first + g, count - 1)];
#if NORM
  // the threads share the adding, a quarter of a token's parts each
#pragma unroll
  for (int i = threadIdx.x; i < WG * 4 * TILE; i += THREADS) {
    const int k = i / (4 * TILE), quarter = i / TILE % 4;
    const float2 *from =
        sums + (i64)tiles[1 + min(first + k, count - 1)] * parts * TILE +
        i % TILE;
    float2 v = {0.f, 0.f};
    for (int n = quarter; n < parts; n += 4)
      v.x += from[n * TILE].x, v.y += from[n * TILE].y;
    s.sums[k][quarter][i % TILE] = v;
  }
  __syncthreads();
  u32 inverse[MA][2], minus[MA][2];
#pragma unroll
  for (int i = 0; i < MA * 2; i++)
    token_norm(inverse[i / 2][i % 2], minus[i / 2][i % 2],
               s.sums[g][0] + token + i * 8 + (lane >> 2), 4);
#endif
#pragma unroll 1
  for (int c = 0; c < CHUNKS; c++) {
    cp_wait_group<RING - 2>();
    __syncthreads(); // every warp is done with the last chunk's slot
    stage(c + RING - 1);
#pragma unroll
    for (int from = 0; from < UNITS; from += UN) {
      const Fragments<UN, COLUMNS / 2> now = next;
      if (c * UNITS + from + UN < CHUNKS * UNITS)
        next.template load<OUT / 16>(w, c * UNITS + from + UN, fragment);
#pragma unroll
      for (int u = 0; u < UN; u++) {
#if NORM
        const A4 f = s.affine[c * UNITS + from + u][lane & 3];
#endif
#pragma unroll
        for (int m = 0; m < MA; m++) {
          A4 a =
              rows16(s.a[c % RING][g][(from + u) * 2] + token + m * 16, TILE);
#if NORM
          a.x = fma2(fma2(a.x, inverse[m][0], minus[m][0]), f.x, f.z);
          a.y = fma2(fma2(a.y, inverse[m][1], minus[m][1]), f.x, f.z);
          a.z = fma2(fma2(a.z, inverse[m][0], minus[m][0]), f.y, f.w);
          a.w = fma2(fma2(a.w, inverse[m][1], minus[m][1]), f.y, f.w);
#endif
          multiply_unit<COLUMNS>(part[m], a, now.of[u]);
        }
      }
    }
    if (c % 2 || c == CHUNKS - 1)
#pragma unroll
      for (int m = 0; m < MA; m++)
        fold<COLUMNS>(acc[m], part[m]);
  }
  if (first + g >= count)
    return;
#pragma unroll
  for (int m = 0; m < MA; m++)
    finish<COLUMNS>(acc[m], s.late + wo * COLUMNS * 8, y * NW + wo * COLUMNS,
                    tile, token + m * 16 + (lane >> 2),
                    {out, hidden, new_sums, rows, phases, row_tiles}, 1.f,
                    [] { return true; });
}
#endif
#endif

#ifdef QUERIES
// Attention of QUERIES tiles of a row, one head of 64 channels a block, over
// the keys of the voice and then of the row itself. `groups` lists the first
// tile of every QUERIES neighbours; the last ones of a row may lie past its
// end.
constexpr int HEADS = 16, WIDTH = 1024, PIECE = 64 * TILE * 2;
// Where the keys of a row are: whole tiles of the voice, then of the target.
// The values lie HEADS pieces after them.
struct Keys {
  int before, blocks, prefix, tokens;
  const char *voice, *target;
  __device__ __forceinline__ Keys(const Row &r, const char *projected,
                                  i64 voice_offset, int row, int row_tiles,
                                  int head)
      : before((r.prefix + TILE - 1) / TILE),
        blocks(before + (r.tokens + TILE - 1) / TILE), prefix(r.prefix),
        tokens(r.tokens), voice(r.voice + voice_offset + head * PIECE),
        target(projected + ((i64)row * row_tiles + 1) * TILE_BYTES(3 * WIDTH) +
               (HEADS + head) * PIECE) {}
  __device__ __forceinline__ const char *tile(int b) const {
    return b < before ? voice + b * TILE_BYTES(2 * WIDTH)
                      : target + (b - before) * TILE_BYTES(3 * WIDTH);
  }
  // how many keys of tile b there are
  __device__ __forceinline__ int valid(int b) const {
    return b < before ? prefix - b * TILE : tokens - (b - before) * TILE;
  }
};
D void hide(float (*score)[4], int valid) {
  const int j = threadIdx.x & 3; // signed, as valid may be negative
  if (valid < TILE)
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++)
        if (n * 8 + j * 2 + (e & 1) >= valid)
          score[n][e] = -1e30f;
}
// Scores of COUNT * 8 keys to weights, 2 ^ (score - peak) with the highest
// score so far. They stay unnormalized: when these keys raise the peak, what
// the keys before summed decays, and `total` divides the output at the end.
template <int COUNT>
D void weigh(const float (*score)[4], A4 *weight, float *peak, float *total,
             float (*sum)[4]) {
  constexpr float SCALE = 1.4426950408889634f / 8.f;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    float top = score[0][h * 2];
#pragma unroll
    for (int n = 0; n < COUNT; n++)
      top = fmaxf(top, fmaxf(score[n][h * 2], score[n][h * 2 + 1]));
    top = fmaxf(top, shuffle(top, 1));
    top = fmaxf(top, shuffle(top, 2)) * SCALE;
    top = fmaxf(top, peak[h]);
    const float decay = exp2_fast(peak[h] - top);
    peak[h] = top;
    float part = 0.f;
#pragma unroll
    for (int n = 0; n < COUNT; n++) {
      const float *c = score[n] + h * 2;
      const float p = exp2_fast(c[0] * SCALE - top),
                  q = exp2_fast(c[1] * SCALE - top);
      part += p + q;
      (&weight[n / 2].x)[n % 2 * 2 + h] = pack2(p, q);
    }
#pragma unroll
    for (int n = 0; n < 8; n++)
      sum[n][h * 2] *= decay, sum[n][h * 2 + 1] *= decay;
    part += shuffle(part, 1);
    part += shuffle(part, 2);
    total[h] = total[h] * decay + part;
  }
}
// `at` is the piece of the thread's first token and channels
D void divide(const float (*sum)[4], const float *total, char *at) {
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const float inverse = __fdiv_rn(1.f, total[h]);
#pragma unroll
    for (int n = 0; n < 8; n++)
      *(u32 *)(at + (n * TILE + h * 8) * 16) =
          pack2(sum[n][h * 2] * inverse, sum[n][h * 2 + 1] * inverse);
  }
}
#if WGMMA
// Two tiles of keys a round. The warpgroups take a tile of queries each and run
// out of step, so one multiplies while the other normalizes.
struct S {
  __align__(16) char query[QUERIES][PIECE];
  __align__(16) char key[RING][2][PIECE], value[RING][2][PIECE];
  __align__(16) u64 ready, full[RING], empty[RING];
};
SHARED(attend, sizeof(S))
// The warpgroups multiply in turn, so that they do not all normalize at once:
// warpgroup g goes on when the one before it has arrived at barrier g + 1.
D void take_turn(int g) {
  if (QUERIES > 1)
    asm volatile("bar.sync %0, 256;" ::"r"(g + 1) : "memory");
}
D void pass_turn(int g) {
  if (QUERIES > 1)
    asm volatile("bar.arrive %0, 256;" ::"r"((g + 1) % QUERIES + 1) : "memory");
}
D void multiply_keys(float (*score)[4], const S &s, int g, int slot) {
#pragma unroll
  for (int k = 0; k < 2; k++)
#pragma unroll
    for (int u = 0; u < 4; u++)
      (u ? wgmma : wgmma_zero)(
          score[k * 8], describe(s.query[g] + u * 2 * TILE * 16, TILE, 8),
          describe(s.key[slot][k] + u * 2 * TILE * 16, TILE, 8));
}
extern "C" __global__ void attend(const char *projected, char *out,
                                  i64 voice_offset, const int *groups,
                                  const Row *rows, int row_tiles) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5,
            g = threadIdx.x >> 7, j = lane & 3, head = blockIdx.y;
  if (threadIdx.x == QUERIES * 128) {
    barrier_init(&s.ready, 1);
#pragma unroll
    for (int i = 0; i < RING; i++) {
      barrier_init(&s.full[i], 1);
      barrier_init(&s.empty[i], QUERIES * 4);
    }
    barriers_ready();
  }
  __syncthreads();
  wait_previous();
  if (blockIdx.x >= groups[0])
    return;
  const int tile = groups[1 + blockIdx.x], row = tile / row_tiles;
  const Keys keys(rows[row], projected, voice_offset, row, row_tiles, head);
  const int rounds = (keys.blocks + 1) / 2;
  if (g == QUERIES) { // one warp issues the copies
    if (lane)
      return;
    barrier_expect(&s.ready, sizeof(s.query));
#pragma unroll
    for (int i = 0; i < QUERIES; i++)
      bulk(s.query[i],
           projected + (tile + i) * TILE_BYTES(3 * WIDTH) + head * PIECE, PIECE,
           &s.ready);
#pragma unroll 1
    for (int i = 0; i < rounds; i++) {
      const int slot = i % RING;
      if (i >= RING)
        barrier_wait(&s.empty[slot], i / RING - 1 & 1);
      barrier_expect(&s.full[slot], 4 * PIECE);
#pragma unroll
      for (int k = 0; k < 2; k++) {
        // an odd one out comes twice
        const char *from = keys.tile(min(i * 2 + k, keys.blocks - 1));
        bulk(s.key[slot][k], from, PIECE, &s.full[slot]);
        bulk(s.value[slot][k], from + HEADS * PIECE, PIECE, &s.full[slot]);
      }
    }
    return;
  }
  float score[16][4], sum[8][4], peak[2] = {-1e30f, -1e30f},
                                 total[2] = {0.f, 0.f};
  A4 weight[8];
#pragma unroll
  for (int n = 0; n < 8; n++)
    sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.f;
  barrier_wait(&s.ready, 0);
  barrier_wait(&s.full[0], 0);
  if (g)
    take_turn(g);
  begin_wgmma();
  multiply_keys(score, s, g, 0);
  commit_wgmma();
  pass_turn(g);
  FINISH_WGMMA(0);
#pragma unroll 1
  for (int i = 0; i < rounds; i++) {
    const int slot = i % RING, next = (i + 1) % RING;
#pragma unroll
    for (int k = 0; k < 2; k++)
      hide(score + k * 8, keys.valid(i * 2 + k));
    weigh<16>(score, weight, peak, total, sum);
    if (i + 1 < rounds)
      barrier_wait(&s.full[next], (i + 1) / RING & 1);
    take_turn(g);
    begin_wgmma();
#pragma unroll
    for (int u = 0; u < 8; u++)
      wgmma_across(sum[0], weight[u],
                   describe(s.value[slot][u / 4] + u % 4 * 16 * 16, 8, 64));
    // after the last keys too, for nothing: a branch here would make every
    // wgmma wait for the one before
    multiply_keys(score, s, g, next);
    commit_wgmma();
    if (i + 1 < rounds || g + 1 < QUERIES)
      pass_turn(g);
    FINISH_WGMMA(0);
    if (FIRST_LANE)
      barrier_arrive(&s.empty[slot]);
  }
  if ((tile % row_tiles - 1 + g) * TILE < keys.tokens)
    divide(sum, total,
           out + (tile + g) * TILE_BYTES(WIDTH) + head * PIECE +
               ((wp & 3) * 16 + (lane >> 2)) * 16 + j * 4);
}
#else
// A tile of keys a round. A warp takes 16 queries, which stay in registers.
struct S {
  __align__(16) A4 key[RING][8][TILE], value[RING][8][TILE];
};
SHARED(attend, sizeof(S))
extern "C" __global__ void attend(const char *projected, char *out,
                                  i64 voice_offset, const int *groups,
                                  const Row *rows, int row_tiles) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, j = lane & 3,
            head = blockIdx.y;
  wait_previous();
  if (blockIdx.x >= groups[0])
    return;
  const int tile = groups[1 + blockIdx.x], row = tile / row_tiles;
  const Keys keys(rows[row], projected, voice_offset, row, row_tiles, head);
  const auto stage = [&](int b) {
    if (b < keys.blocks) {
      const char *from = keys.tile(b);
#pragma unroll
      for (int i = threadIdx.x; i < 8 * TILE; i += 128) {
        cp16(s.key[b % RING][0] + i, from + i * 16);
        cp16(s.value[b % RING][0] + i, from + HEADS * PIECE + i * 16);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int b = 0; b < RING - 1; b++)
    stage(b);
  const int at = (wp * 16 + (lane >> 2)) * 16 + j * 4;
  A4 query[4], weight[4];
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const char *q = projected + tile * TILE_BYTES(3 * WIDTH) + head * PIECE +
                    u * 2 * TILE * 16 + at;
    query[u] = {*(const u32 *)q, *(const u32 *)(q + 8 * 16),
                *(const u32 *)(q + TILE * 16),
                *(const u32 *)(q + (TILE + 8) * 16)};
  }
  float score[8][4], sum[8][4], peak[2] = {-1e30f, -1e30f},
                                total[2] = {0.f, 0.f};
  u32 part[8][2];
#pragma unroll
  for (int n = 0; n < 8; n++) {
    sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.f;
    part[n][0] = part[n][1] = 0;
  }
#pragma unroll 1
  for (int b = 0; b < keys.blocks; b++) {
    const int slot = b % RING;
    cp_wait_group<RING - 2>();
    __syncthreads(); // every warp is done with the last keys' slot
    stage(b + RING - 1);
#pragma unroll
    for (int u = 0; u < 4; u++) {
      A4 k[4];
#pragma unroll
      for (int n = 0; n < 4; n++)
        k[n] = rows16(s.key[slot][u * 2] + n * 16, TILE);
      multiply_unit<8>(part, query[u], k);
    }
#pragma unroll
    for (int n = 0; n < 8; n++)
      score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.f;
    fold<8>(score, part);
    hide(score, keys.valid(b));
    weigh<8>(score, weight, peak, total, sum);
#pragma unroll
    for (int u = 0; u < 4; u++)
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        const A4 v = columns16(s.value[slot][n] + u * 16, TILE);
        mma16(part[n], weight[u], v.x, v.y);
        mma16(part[n + 1], weight[u], v.z, v.w);
      }
    fold<8>(sum, part);
  }
  divide(sum, total, out + tile * TILE_BYTES(WIDTH) + head * PIECE + at);
}
#endif
#endif

#ifdef TAPS
// One group of the position convolutions, 64 channels to 64 over TAPS frames,
// for WG tiles a block, then Mish. A window of 64 frames slides one frame a tap
// over the input, which only moves its address. LAST adds what came before both
// convolutions and leaves the sums of the first layer norm. The weights come
// SPAN taps at a time; an even number of them, with zeros for the last.
constexpr int GROUPS = 16, REACH = (TAPS - 1) / 2, WINDOW = TILE + TAPS,
              PIECE = 64 * TILE * 2, WIDTH = 1024;
D float mish(float x) {
  const float e = exp_fast(fminf(x, 20.f)), t = e * (e + 2.f);
  return x * __fdiv_rn(t, t + 2.f);
}
// a thread's share of the window of a tile
D void fill(A4 (*window)[WINDOW], const char *x, int tile, int row_tiles,
            const Row *rows, int group) {
  const int inside = tile % row_tiles, tokens = rows[tile / row_tiles].tokens;
  const char *from = x + tile * TILE_BYTES(WIDTH) + group * PIECE;
  for (int i = threadIdx.x & 127; i < 8 * WINDOW; i += 128) {
    const int strip = i / WINDOW, f = i % WINDOW - REACH,
              t = f < 0 ? -1 : f / TILE,
              frame = (inside - 1) * TILE + f; // of the target
    A4 v = {0, 0, 0, 0};
    if (inside + t >= 0 && frame < tokens)
      v = ldg(from + t * TILE_BYTES(WIDTH) + strip * TILE * 16 +
              (f - t * TILE) * 16);
    window[strip][i % WINDOW] = v;
  }
}
// Mish of a thread's sums; `ready` is as in finish()
template <class Ready>
D void finish(const float (*acc)[4], int group, int tile, int token, char *out,
              const char *before, float2 *sums, Ready ready) {
  const i64 at = tile * TILE_BYTES(WIDTH) + group * PIECE + token * 16 +
                 (threadIdx.x & 3) * 4;
#if LAST
  u32 old[8][2]; // loaded before the first store
#pragma unroll
  for (int n = 0; n < 16; n++)
    old[n / 2][n % 2] =
        *(const u32 *)(before + at + (n / 2 * TILE + n % 2 * 8) * 16);
#endif
  if (!ready())
    return;
  float total[2] = {0.f, 0.f}, square[2] = {0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float p = mish(acc[n][h * 2]), q = mish(acc[n][h * 2 + 1]);
#if LAST
      p += low(old[n][h]), q += high(old[n][h]);
      total[h] += p + q, square[h] += p * p + q * q;
#endif
      *(u32 *)(out + at + (n * TILE + h * 8) * 16) = pack2(p, q);
    }
#if LAST
    // the sums of this group's 64 channels go to one of SUMS parts
#pragma unroll
  for (int h = 0; h < 2; h++) {
#pragma unroll
    for (int m = 1; m < 4; m <<= 1)
      total[h] += shuffle(total[h], m), square[h] += shuffle(square[h], m);
    if ((threadIdx.x & 3) == 0)
      sums[((i64)tile * GROUPS + group) * TILE + token + h * 8] =
          make_float2(total[h], square[h]);
  }
#endif
}
#if WGMMA
constexpr int CHUNKS = TAPS / SPAN, HELD = CHUNKS < RING ? CHUNKS : RING;
struct S {
  __align__(16) A4 window[WG][8][WINDOW];
  __align__(16) A4 b[RING][SPAN][8][64];
  __align__(16) u64 weight[RING], ready, empty[RING];
};
SHARED(position, sizeof(S))
extern "C" __global__ void position(const char *x, const char *weight,
                                    const u16 *bias, char *out,
                                    const char *before, float2 *sums,
                                    const int *tiles, const Row *rows,
                                    int row_tiles) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5,
            g = threadIdx.x >> 7, group = blockIdx.y, j = lane & 3;
  const char *w = weight + (i64)group * CHUNKS * sizeof(s.b[0]);
  if (threadIdx.x == WG * 128) {
    barrier_init(&s.ready, WG * 128);
#pragma unroll
    for (int i = 0; i < RING; i++) {
      barrier_init(&s.weight[i], 1);
      barrier_init(&s.empty[i], WG * 4);
    }
    barriers_ready();
#pragma unroll
    for (int i = 0; i < HELD; i++) {
      barrier_expect(&s.weight[i], sizeof(s.b[0]));
      bulk(s.b[i], w + (i64)i * sizeof(s.b[0]), sizeof(s.b[0]), &s.weight[i]);
    }
  }
  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const u32 b = *(const u32 *)(bias + group * 64 + n * 8 + j * 2);
    acc[n][0] = acc[n][2] = low(b), acc[n][1] = acc[n][3] = high(b);
  }
  __syncthreads();
  wait_previous();
  const int count = tiles[0], first = blockIdx.x * WG;
  if (first >= count) {
    if (threadIdx.x == WG * 128)
#pragma unroll
      for (int i = 0; i < HELD; i++)
        barrier_wait(&s.weight[i], 0);
    return;
  }
  if (g == WG) {
    if (lane)
      return;
#pragma unroll 1
    for (int c = RING; c < CHUNKS; c++) {
      const int slot = c % RING;
      barrier_wait(&s.empty[slot], c / RING - 1 & 1);
      barrier_expect(&s.weight[slot], sizeof(s.b[0]));
      bulk(s.b[slot], w + (i64)c * sizeof(s.b[0]), sizeof(s.b[0]),
           &s.weight[slot]);
    }
    return;
  }
  const int tile = tiles[1 + min(first + g, count - 1)];
  fill(s.window[g], x, tile, row_tiles, rows, group);
  publish_writes();
  barrier_arrive(&s.ready);
  barrier_wait(&s.ready, 0);
#pragma unroll 1
  for (int c = 0; c < CHUNKS; c++) {
    const int slot = c % RING;
    barrier_wait(&s.weight[slot], c / RING & 1);
    begin_wgmma();
#pragma unroll
    for (int i = 0; i < SPAN * 4; i++)
      wgmma(acc[0],
            describe(&s.window[g][i % 4 * 2][c * SPAN + i / 4], WINDOW, 8),
            describe(s.b[slot][i / 4][i % 4 * 2], 64, 8));
    commit_wgmma();
    if (c > 0) {
      FINISH_WGMMA(1);
      if (FIRST_LANE)
        barrier_arrive(&s.empty[(c - 1) % RING]);
    }
  }
  finish(acc, group, tile, (wp & 3) * 16 + (lane >> 2), out, before, sums, [&] {
    FINISH_WGMMA(0);
    return first + g < count;
  });
}
#else
// The weights come straight to registers, UN units of 16 channels ahead.
constexpr int UNITS = TAPS * 4;
struct S {
  __align__(16) A4 window[WG][8][WINDOW];
};
SHARED(position, sizeof(S))
extern "C" __global__ void position(const char *x, const char *weight,
                                    const u16 *bias, char *out,
                                    const char *before, float2 *sums,
                                    const int *tiles, const Row *rows,
                                    int row_tiles) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  S &s = *(S *)raw;
  const int lane = threadIdx.x & 31, token = (threadIdx.x >> 5 & 3) * 16,
            g = threadIdx.x >> 7, group = blockIdx.y;
  const A4 *w = (const A4 *)weight + (i64)group * UNITS * 4 * 32;
  float acc[8][4];
  u32 part[8][2];
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const u32 b = *(const u32 *)(bias + group * 64 + n * 8 + (lane & 3) * 2);
    acc[n][0] = acc[n][2] = low(b), acc[n][1] = acc[n][3] = high(b);
    part[n][0] = part[n][1] = 0;
  }
  Fragments<UN, 4> next;
  next.load<4>(w, 0, 0);
  wait_previous();
  const int count = tiles[0], first = blockIdx.x * WG;
  if (first >= count)
    return;
  const int tile = tiles[1 + min(first + g, count - 1)];
  fill(s.window[g], x, tile, row_tiles, rows, group);
  __syncthreads();
#pragma unroll 1
  for (int c = 0; c < UNITS; c += UN) {
    const Fragments<UN, 4> now = next;
    if (c + UN < UNITS)
      next.load<4>(w, c + UN, 0);
#pragma unroll
    for (int u = 0; u < UN; u++)
      multiply_unit<8>(
          part,
          rows16(s.window[g][(c + u) % 4 * 2] + (c + u) / 4 + token, WINDOW),
          now.of[u]);
    if ((c / UN + 1) % 2 == 0 || c + UN >= UNITS)
      fold<8>(acc, part);
  }
  finish(acc, group, tile, token + (lane >> 2), out, before, sums,
         [&] { return first + g < count; });
}
#endif
#endif

#ifdef STEP
// mel += velocity * size, FP32, and its FP16 copy for the next step. With
// guidance, row r + `apart` holds the velocity without the prompt.
SHARED(integrate, 0)
extern "C" __global__ void integrate(const u16 *velocity, float *mel, u16 *next,
                                     const int *tiles, const Row *rows,
                                     int row_tiles, int apart, float size,
                                     float guidance) {
  launch_next();
  wait_previous();
  if (blockIdx.x >= tiles[0])
    return;
  const int tile = tiles[1 + blockIdx.x], row = tile / row_tiles,
            first = (tile % row_tiles - 1) * TILE;
  if (apart && row >= apart)
    return;
  const Row r = rows[row];
  // 128 channels, 100 of them in use
  const i64 at = (i64)tile * TILE * 128,
            other = (i64)apart * row_tiles * TILE * 128;
  for (int i = threadIdx.x; i < 13 * TILE * 8; i += blockDim.x) {
    const int frame = first + i / 8 % TILE;
    float v = h2f(velocity[at + i]);
    if (apart) {
      const float w = h2f(velocity[at + other + i]);
      v = w + (v - w) * (1.f + guidance);
    }
    const float y =
        frame < r.still || frame >= r.tokens ? 0.f : mel[at + i] + v * size;
    mel[at + i] = y;
    next[at + i] = f2h(y);
    if (apart)
      next[at + other + i] = f2h(y);
  }
}
#endif

#ifdef CACHE
// The block cache. The front blocks run on every step; while what they add has
// hardly changed since a row last ran the others, the row takes what those
// added then. Three kernels: `compare` measures the change, `choose` lists the
// tiles of the rows that run on, and `settle` stores or adds the last addition.
constexpr int STRIPS = 128, SLICES = 8;
struct Measured {
  float2 warp[8];
};
struct Chosen {
  int tiles[256];
};
struct Added {
  float2 token[4][TILE];
};
SHARED(compare, sizeof(Measured))
SHARED(choose, sizeof(Chosen))
SHARED(settle, sizeof(Added))
// |front - input - last| and |last|, summed over every `stride`-th token
extern "C" __global__ void compare(const char *input, const char *front,
                                   const char *last, float2 *change,
                                   const int *tiles, const Row *rows,
                                   int row_tiles, int stride) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  Measured &s = *(Measured *)raw;
  wait_previous();
  if (blockIdx.x >= tiles[0])
    return;
  const int tile = tiles[1 + blockIdx.x], first = (tile % row_tiles - 1) * TILE,
            tokens = rows[tile / row_tiles].tokens, picked = TILE / stride;
  const i64 at = tile * TILE_BYTES(STRIPS * 8);
  float2 sum = {0.f, 0.f};
  for (int i = threadIdx.x; i < STRIPS * picked; i += blockDim.x) {
    const int token = i % picked * stride;
    if (first + token >= tokens)
      continue;
    const i64 from = at + (i / picked * TILE + token) * 16;
    const A4 a = ldg(input + from), b = ldg(front + from), c = ldg(last + from);
    float x[8], y[8], z[8];
    halves(x, a), halves(y, b), halves(z, c);
#pragma unroll
    for (int n = 0; n < 8; n++)
      sum.x += fabsf(y[n] - x[n] - z[n]), sum.y += fabsf(z[n]);
  }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1)
    sum.x += shuffle(sum.x, m), sum.y += shuffle(sum.y, m);
  if (threadIdx.x % 32 == 0)
    s.warp[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 1; i < 8; i++)
      sum.x += s.warp[i].x, sum.y += s.warp[i].y;
    change[tile] = sum;
  }
}
// a thread for each row
extern "C" __global__ void choose(const float2 *change, Row *rows, int *work,
                                  int count, int row_tiles, int all,
                                  float threshold) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  Chosen &s = *(Chosen *)raw;
  wait_previous();
  const int row = threadIdx.x;
  int own = 0;
  if (row < count) {
    own = (rows[row].tokens + TILE - 1) / TILE;
    float x = 0.f, y = 1e-6f;
    for (int i = 0; i < own; i++) {
      const float2 v = change[row * row_tiles + 1 + i];
      x += v.x, y += v.y;
    }
    const bool reuse = !all && x < threshold * y;
    rows[row].reuse = reuse;
    s.tiles[row] = reuse ? 0 : own;
  }
  __syncthreads();
  int before = 0, total = 0;
  for (int i = 0; i < count; i++) {
    before += i < row ? s.tiles[i] : 0;
    total += s.tiles[i];
  }
  if (row < count)
    for (int i = 0; i < s.tiles[row]; i++)
      work[1 + before + i] = row * row_tiles + 1 + i;
  if (row == 0)
    work[0] = total;
}
// 16 strips of a tile a block, four of them a thread
extern "C" __global__ void settle(const char *input, const char *front,
                                  char *hidden, char *middle, char *last,
                                  float2 *sums, const int *tiles,
                                  const Row *rows, int row_tiles, int stride) {
  launch_next();
  extern __shared__ __align__(16) char raw[];
  Added &s = *(Added *)raw;
  wait_previous();
  if (blockIdx.x >= tiles[0])
    return;
  const int tile = tiles[1 + blockIdx.x], slice = blockIdx.y,
            token = threadIdx.x % TILE, k = threadIdx.x / TILE;
  const bool reuse = rows[tile / row_tiles].reuse;
  const i64 at =
      tile * TILE_BYTES(STRIPS * 8) + ((slice * 4 + k) * 4 * TILE + token) * 16;
  float2 sum = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const i64 here = at + i * TILE * 16;
    const A4 a = ldg(front + here), b = ldg((reuse ? middle : hidden) + here);
    float x[8], y[8], v[8];
    halves(x, a), halves(y, b);
#pragma unroll
    for (int n = 0; n < 8; n++) {
      v[n] = reuse ? x[n] + y[n] : y[n] - x[n];
      const float h = reuse ? v[n] : y[n];
      sum.x += h, sum.y += h * h;
    }
    *(A4 *)((reuse ? hidden : middle) + here) = pack(v);
    if (!reuse && token % stride == 0) {
      const A4 c = ldg(input + here);
      halves(y, c);
#pragma unroll
      for (int n = 0; n < 8; n++)
        v[n] = x[n] - y[n];
      *(A4 *)(last + here) = pack(v);
    }
  }
  s.token[k][token] = sum;
  __syncthreads();
  if (k == 0) {
#pragma unroll
    for (int i = 1; i < 4; i++)
      sum.x += s.token[i][token].x, sum.y += s.token[i][token].y;
    sums[((i64)tile * SLICES + slice) * TILE + token] = sum;
  }
}
#endif

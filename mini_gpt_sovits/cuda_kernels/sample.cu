// The draw of one row, the same as top_k_triton.draw_top_k_kernel's: repetition
// penalty, top-k, top-p, temperature and a Gumbel draw. The radix
// select finds the smallest kept score, so the double-precision noise is only
// computed for ids that can win.
#define INFINITY __int_as_float(0x7f800000)
struct SampleS {
  u32 count[256];
  u32 mass[256];
  u32 top[256];
  float red[256];
  int best[256];
  u32 pick[4];
  float value[4];
  double race[256];
};
SHARED(sample, sizeof(SampleS))
D u32 order(float f) {
  u32 u = __float_as_uint(f);
  return u ^ ((u32)((int)u >> 31) | 0x80000000u);
}
D float unorder(u32 u) {
  return __uint_as_float(u ^ (((u >> 31) - 1) | 0x80000000u));
}
D u32 rotl(u32 x, int r) { return (x << r) | (x >> (32 - r)); }
D u32 mix(u32 h, u32 k) {
  k *= 0xCC9E2D51u;
  k = rotl(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = rotl(h, 13);
  return h * 5 + 0xE6546B64u;
}
D u32 fmix(u32 h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}
extern "C" __global__ void
sample(const float *logits, const i64 *slots, u8 *seen, const float *parameters,
       const i64 *top_ks, const i64 *seeds, const u8 *seeded, i64 *counts,
       i64 *rng_counter, i64 *output, int vocabulary, int eos, int pool_rows) {
  launch_dependent_grids();
  extern __shared__ __align__(16) char raw[];
  SampleS &s = *(SampleS *)raw;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int n = vocabulary;
  const i64 slot = slots[row];
  const float penalty = parameters[slot], top_p = parameters[pool_rows + slot],
              temperature = parameters[2 * pool_rows + slot];
  const i64 top_k = top_ks[slot], step = counts[slot];
  const bool fixed_seed = seeded[slot];
  const u64 seed = fixed_seed ? (u64)seeds[slot] : (u64)0;
  bool said[5];
#pragma unroll
  for (int i = 0; i < 5; i++) {
    int id = tid + i * 256;
    said[i] = id < n && seen[slot * n + id];
  }
  if (tid < 256) {
    s.count[tid] = 0;
    s.mass[tid] = 0;
    s.top[tid] = 0;
  }
  wait_on_dependent_grids();
  const u64 key64 = fixed_seed ? seed
                               : (u64) * (volatile i64 *)rng_counter +
                                     (u64)row * 2654435761ull;
  float x[5];
  float mx = -INFINITY;
  int arg = n;
#pragma unroll
  for (int i = 0; i < 5; i++) {
    int id = tid + i * 256;
    x[i] = -INFINITY;
    if (id < n) {
      float v = logits[(i64)row * n + id];
      if (said[i])
        v = v < 0.f ? v * penalty : __fdiv_rn(v, penalty);
      x[i] = v;
      if (v > mx) {
        mx = v;
        arg = id;
      }
    }
  }
  s.red[tid] = mx;
  s.best[tid] = arg;
  __syncthreads();
  // greedy id: the largest score, smallest id on a tie
  if (tid < 32) {
    float m = -INFINITY;
    int a = n;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = s.red[i * 32 + tid];
      int b = s.best[i * 32 + tid];
      if (v > m || (v == m && b < a)) {
        m = v;
        a = b;
      }
    }
#pragma unroll
    for (int b = 1; b < 32; b <<= 1) {
      float v = shuffle(m, b);
      int c = __float_as_int(shuffle(__int_as_float(a), b));
      if (v > m || (v == m && c < a)) {
        m = v;
        a = c;
      }
    }
    if (tid == 0) {
      s.value[0] = m;
      s.pick[0] = a;
    }
  }
  __syncthreads();
  const float peak = s.value[0];
  const int greedy = s.pick[0];
  // radix select of the k-th largest score, 8 bits a pass
  int k = top_k < n ? (int)top_k : n;
  u32 prefix = 0;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = 0; i < 5; i++) {
      if (tid + i * 256 < n) {
        u32 u = order(x[i]);
        if (shift == 24 || (u >> (shift + 8)) == (prefix >> (shift + 8)))
          atomicAdd(&s.count[255 - ((u >> shift) & 255)], 1u);
      }
    }
    __syncthreads();
    if (tid <
        256) { // running count from the top digit down, one warp per 32 digits
      u32 c = s.count[tid], w = c;
#pragma unroll
      for (int b = 1; b < 32; b <<= 1) {
        u32 v = __shfl_up_sync(0xffffffffu, w, b);
        if ((tid & 31) >= b)
          w += v;
      }
      if ((tid & 31) == 31)
        s.mass[tid >> 5] = w;
      __syncthreads();
      u32 before = 0;
#pragma unroll
      for (int i = 0; i < 7; i++)
        if (i < (tid >> 5))
          before += s.mass[i];
      w += before;
      if (w >= (u32)k && w - c < (u32)k) {
        s.pick[1] = 255 - tid;
        s.pick[2] = w - c;
      }
      s.count[tid] = 0;
    }
    __syncthreads();
    prefix |= s.pick[1] << shift;
    k -= s.pick[2];
    __syncthreads();
  }
  float pivot = unorder(prefix);
  if (top_p < 1.f) {
    // the nucleus of the whole row: a score stays when the mass above it plus
    // its own probability is within top_p; the largest always stays
    float z = 0.f;
#pragma unroll
    for (int i = 0; i < 5; i++)
      z += tid + i * 256 < n ? expf(x[i] - peak) : 0.f;
    s.red[tid] = z;
    __syncthreads();
    z = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++)
      z += s.red[i * 32 + (tid & 31)];
#pragma unroll
    for (int b = 1; b < 32; b <<= 1)
      z += shuffle(z, b);
    const float unit = 1073741824.f / z;
    const u32 budget = (u32)(top_p * 1073741824.f);
    u32 above = 0;
    prefix = 0;
    if (tid < 8)
      s.mass[tid] = 0;
    __syncthreads();
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
      for (int i = 0; i < 5; i++) {
        if (tid + i * 256 < n) {
          u32 u = order(x[i]);
          if (shift == 24 || (u >> (shift + 8)) == (prefix >> (shift + 8))) {
            int d = 255 - ((u >> shift) & 255);
            atomicAdd(&s.mass[d], (u32)(expf(x[i] - peak) * unit));
            atomicMax(&s.top[d], u);
          }
        }
      }
      __syncthreads();
      if (tid == 0) { // the lowest digit whose largest score still fits
        u32 run = above, chosen = 0, base = above;
        bool any = false;
        for (int d = 0; d < 256; d++) {
          u32 t = s.top[d];
          if (!t)
            continue;
          u32 own = (u32)(expf(unorder(t) - peak) * unit);
          if (!any || run + own <= budget) {
            chosen = 255 - d;
            base = run;
            any = true;
          }
          run += s.mass[d];
        }
        s.pick[1] = chosen;
        s.pick[2] = base;
      }
      __syncthreads();
      prefix |= s.pick[1] << shift;
      above = s.pick[2];
      s.mass[tid] = 0;
      s.top[tid] = 0;
      __syncthreads();
    }
    pivot = fmaxf(pivot, unorder(prefix));
  }
  // log(softmax) + Gumbel noise over the kept ids; the normalizer does not
  // change the argmax
  double race = -INFINITY;
  int draw = n;
  u32 h = mix(mix(mix(0u, (u32)key64), (u32)(key64 >> 32)), (u32)step);
#pragma unroll
  for (int i = 0; i < 5; i++) {
    int id = tid + i * 256;
    if (id < n && x[i] >= pivot) {
      double uniform = (double)fmix(mix(h, (u32)id) ^ 16u) / 4294967295.0;
      double l = fmin(fmax(log(uniform), -1.7976931348623157e308),
                      -2.3283064365386963e-10);
      double v = (double)__fdiv_rn(x[i] - peak, temperature) - log(-l);
      if (v > race) {
        race = v;
        draw = id;
      }
    }
  }
  s.race[tid] = race;
  s.best[tid] = draw;
  __syncthreads();
  if (tid < 32) {
#pragma unroll
    for (int i = 1; i < 8; i++) {
      double v = s.race[i * 32 + tid];
      int b = s.best[i * 32 + tid];
      if (v > race || (v == race && b < draw)) {
        race = v;
        draw = b;
      }
    }
#pragma unroll
    for (int b = 1; b < 32; b <<= 1) {
      double v = __shfl_xor_sync(0xffffffffu, race, b);
      int c = __shfl_xor_sync(0xffffffffu, draw, b);
      if (v > race || (v == race && c < draw)) {
        race = v;
        draw = c;
      }
    }
    if (tid == 0) {
      const int token = greedy == eos ? eos : draw;
      if (slot != pool_rows - 1) {
        seen[slot * n + token] = 1;
        counts[slot] = step + 1;
      } // graph padding rows share one scratch slot
      if (row == 0)
        *rng_counter = *rng_counter + 1;
      output[row] = token;
    }
  }
}

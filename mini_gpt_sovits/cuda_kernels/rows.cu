// Bookkeeping around the decoder's graphs. admit, settle, begin and advance
// never start the next kernel early: the decoder's kernels read slots, lengths
// and pool rows before they wait. The host writes one block of pinned memory
// per launch; admit and begin read it, and the draws go straight back to pinned
// memory.
#define HEAD 16  // int64 words before the first row
#define ENTRY 16 // int64 words of a row entering the decoder
#define PLAN                                                                   \
  10 // int64 words of a row in a burst: pool row, length, address of its draws,
     // unused, KV slots
enum {
  POOL_ROW,
  PHONES,
  HISTORY,
  LENGTH,
  BUDGET,
  TOP_K,
  SEED,
  SEEDED,
  PHONE_IDS,
  FEATURES,
  FEATURE_STRIDE,
  SEMANTIC_IDS,
  PENALTY_TOP_P,
  TEMPERATURE,
  DRAW,
  UNUSED
};
SHARED(admit, 0)
// one block a row: its sampling state, its KV slots and the history the
// repetition penalty starts from
extern "C" __global__ void
admit(const i64 *host, i64 *entries, i64 *locations, int *counts,
      i64 *pool_rows, i64 *phone_counts, i64 *generated, i64 *budgets,
      u8 *finished, u8 *seen, float *knobs, i64 *top_ks, i64 *seeds, u8 *seeded,
      int *slot_table, int slot_stride, int capacity, int rows, int host_rows,
      int host_slots, int vocabulary, int knob_stride, int scratch) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const bool used = row < (int)host[0];
  i64 e[ENTRY];
#pragma unroll
  for (int i = 0; i < ENTRY; i++)
    e[i] = used ? host[HEAD + row * ENTRY + i] : 0;
  const int *slots =
      (const int *)(host + HEAD + host_rows * ENTRY) + row * host_slots;
  wait_on_dependent_grids();
  if (tid < ENTRY)
    entries[row * ENTRY + tid] = e[tid];
  if (tid == 0) {
    counts[row] = (int)e[LENGTH];
    counts[rows + row] = (int)e[PHONES];
    pool_rows[row] = used ? e[POOL_ROW] : scratch;
  }
  if (!used)
    return;
  const i64 pool = e[POOL_ROW];
  if (tid == 0) {
    phone_counts[pool] = e[PHONES];
    generated[pool] = 0;
    budgets[pool] = e[BUDGET];
    finished[pool] = 0;
    top_ks[pool] = e[TOP_K];
    seeds[pool] = e[SEED];
    seeded[pool] = (u8)e[SEEDED];
    knobs[pool] = __int_as_float((int)e[PENALTY_TOP_P]);
    knobs[knob_stride + pool] = __int_as_float((int)(e[PENALTY_TOP_P] >> 32));
    knobs[2 * knob_stride + pool] = __int_as_float((int)e[TEMPERATURE]);
  }
  for (int i = tid; i < (int)e[LENGTH]; i += blockDim.x) {
    int slot = slots[i];
    locations[(i64)row * capacity + i] = slot;
    slot_table[pool * slot_stride + i] = slot;
  }
  for (int i = tid; i < vocabulary; i += blockDim.x)
    seen[pool * vocabulary + i] = 0;
  __syncthreads();
  const i64 *history = (const i64 *)e[SEMANTIC_IDS];
  for (int i = tid; i < (int)e[HISTORY]; i += blockDim.x)
    seen[pool * vocabulary + history[i]] = 1;
}

SHARED(gather, 0)
// BERT features [1024, phones] of each row to [phones, 1024], 16 channels a
// block
extern "C" __global__ void gather(const i64 *entries, u16 *features,
                                  int capacity) {
  launch_dependent_grids();
  wait_on_dependent_grids();
  const i64 *e = entries + blockIdx.y * ENTRY;
  const int phones = (int)e[PHONES];
  const u16 *source = (const u16 *)e[FEATURES];
  const i64 stride = e[FEATURE_STRIDE];
  for (int i = threadIdx.x; i < 16 * phones; i += blockDim.x) {
    int c = blockIdx.x * 16 + (i & 15), t = i >> 4;
    features[((i64)blockIdx.y * capacity + t) * 1024 + c] =
        source[c * stride + t];
  }
}

SHARED(prompt, 0)
// input embeddings, 16 tokens a block: phones with their BERT projection, then
// semantic ids, each counting positions from zero
extern "C" __global__ void prompt(const i64 *entries, const u16 *projected,
                                  const u16 *text, const u16 *audio,
                                  const u16 *table, const u16 *text_alpha,
                                  const u16 *audio_alpha, u16 *out,
                                  int capacity) {
  launch_dependent_grids();
  const int c = threadIdx.x * 2;
  const float scales[2] = {h2f(*text_alpha), h2f(*audio_alpha)};
  wait_on_dependent_grids();
  const i64 *e = entries + blockIdx.y * ENTRY;
  const int phones = (int)e[PHONES], length = (int)e[LENGTH];
  const i64 *phone_ids = (const i64 *)e[PHONE_IDS];
  const i64 *semantic_ids = (const i64 *)e[SEMANTIC_IDS];
  for (int t = blockIdx.x * 16; t < length && t < (blockIdx.x + 1) * 16; t++) {
    const bool phone = t < phones;
    const int position = phone ? t : t - phones;
    const i64 cell = ((i64)blockIdx.y * capacity + t) * 512 + c;
    u32 x = *(const u32 *)(phone ? text + phone_ids[t] * 512 + c
                                 : audio + semantic_ids[position] * 512 + c),
        y = *(const u32 *)(table + (i64)position * 512 + c),
        z = phone ? *(const u32 *)(projected + cell) : 0;
    const float scale = scales[!phone];
    u32 v[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float a = h2f((x >> (16 * i)) & 0xffff);
      if (phone)
        a = h2f(f2h(a + h2f((z >> (16 * i)) & 0xffff)));
      v[i] = f2h(a + h2f(f2h(scale * h2f((y >> (16 * i)) & 0xffff))));
    }
    *(u32 *)(out + cell) = v[0] | v[1] << 16;
  }
}

SHARED(settle, 0)
// the first draw of each row is its next input
extern "C" __global__ void settle(const i64 *entries, const i64 *draws,
                                  i64 *last, int rows) {
  wait_on_dependent_grids();
  const int row = threadIdx.x;
  if (row >= rows)
    return;
  const i64 *e = entries + row * ENTRY;
  if (!e[LENGTH])
    return;
  last[e[POOL_ROW]] = draws[row];
  *(i64 *)e[DRAW] = draws[row];
}

SHARED(begin, 0)
// the first step's inputs of a burst, one thread a row. Finished and unused
// rows decode the scratch row.
extern "C" __global__ void begin(const i64 *host, i64 *plan, i64 *inputs,
                                 const i64 *last, const u8 *finished,
                                 const i64 *generated, const i64 *budgets,
                                 int *slot_table, int slot_stride, int stride,
                                 int capacity, int steps, int scratch,
                                 int eos) {
  const int row = threadIdx.x;
  if (row >= capacity) {
    wait_on_dependent_grids();
    return;
  }
  const bool used = row < (int)host[0];
  i64 p[PLAN];
#pragma unroll
  for (int i = 0; i < PLAN; i++)
    p[i] = used ? host[HEAD + row * PLAN + i] : 0;
  wait_on_dependent_grids();
#pragma unroll
  for (int i = 0; i < PLAN; i++)
    plan[row * PLAN + i] = p[i];
  const i64 pool = p[0];
  bool active = used;
  i64 token = 0;
  if (used) {
    for (int i = 0; i < steps; i++)
      slot_table[pool * slot_stride + p[1] + i] = (int)p[4 + i];
    token = last[pool];
    active = !finished[pool] && generated[pool] < budgets[pool] && token != eos;
  }
  inputs[row] = active ? pool : scratch;
  inputs[stride + row] = active ? token : 0;
  inputs[2 * stride + row] = active ? p[1] + 1 : 1;
  inputs[3 * stride + row] = active ? p[4] : 0;
}

SHARED(advance, 0)
// hand each row's draw to the host (-1 for a row that did not decode), retire
// rows at EOS or at their budget and set up the next step
extern "C" __global__ void advance(const i64 *plan, i64 *inputs,
                                   const i64 *draws, i64 *last, u8 *finished,
                                   const i64 *generated, const i64 *budgets,
                                   int stride, int capacity, int step,
                                   int steps, int scratch, int eos) {
  const int row = threadIdx.x;
  wait_on_dependent_grids();
  if (row >= capacity)
    return;
  const i64 *p = plan + row * PLAN;
  const i64 pool = inputs[row], token = draws[row];
  const bool active = pool != scratch;
  if (p[2])
    ((i64 *)p[2])[step] = active ? token : -1;
  if (!active)
    return;
  last[pool] = token;
  const bool done = token == eos || generated[pool] >= budgets[pool];
  if (done)
    finished[pool] = 1;
  if (step + 1 < steps) {
    inputs[row] = done ? scratch : pool;
    inputs[stride + row] = done ? 0 : token;
    inputs[2 * stride + row] = done ? 1 : inputs[2 * stride + row] + 1;
    inputs[3 * stride + row] = done ? 0 : p[5 + step];
  }
}

// Hopper's asynchronous matrix multiply and the weights it reads, for conv.cu
// and resblock.cu. The wgmma itself depends on the number of channels, so
// cuda_kernels.py writes it.
D u32 address(const void *p) { return (u32)__cvta_generic_to_shared(p); }
D u64 describe(const void *p, int leading, int stride) {
  return (u64)(address(p) & 0x3ffff) >> 4 | (u64)leading << 16 |
         (u64)stride << 32;
}
// wgmma reads shared memory through another path than ordinary writes
D void publish_writes() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
D void begin_wgmma() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
D void commit_wgmma() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
#define FINISH_WGMMA(left)                                                     \
  asm volatile("wgmma.wait_group.sync.aligned " #left ";" ::: "memory")

// Weights pass through a ring of slots. One thread copies a chunk with the TMA
// unit, which writes the way wgmma reads, and the slot's barrier flips when the
// bytes have landed.
template <class S> D void stage(S &s, int slot, const char *from) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   address(&s.arrived[slot])),
               "r"((u32)sizeof(s.weight[0]))
               : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
               "bytes [%0], [%1], %2, [%3];" ::"r"(address(s.weight[slot])),
               "l"(from), "r"((u32)sizeof(s.weight[0])),
               "r"(address(&s.arrived[slot]))
               : "memory");
}
template <class S> D void await(S &s, int slot, u32 parity) {
  u32 done;
  do
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, "
                 "[%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(address(&s.arrived[slot])), "r"(parity)
                 : "memory");
  while (!done);
}
template <int HELD, class S> D void stage_first(S &s, const char *from) {
  if (threadIdx.x)
    return;
#pragma unroll
  for (int i = 0; i < HELD; i++)
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&s.arrived[i]))
        : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
  for (int i = 0; i < HELD; i++)
    stage(s, i, from + (i64)i * sizeof(s.weight[0]));
}
// for a block with nothing to do: a copy still under way would land in the next
// block's shared memory
template <int HELD, class S> D void await_first(S &s) {
  if (threadIdx.x)
    return;
#pragma unroll
  for (int i = 0; i < HELD; i++)
    await(s, i, 0);
}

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

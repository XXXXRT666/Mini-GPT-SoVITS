// Hopper's asynchronous matrix multiply and the weights it reads, for conv.cu,
// resblock.cu and dit.cu. WGMMA is the number of output channels of a multiply.
namespace gmma = cute::SM90::GMMA;
typedef cutlass::arch::ClusterTransactionBarrier Barrier;
using cute::warpgroup_arrive, cute::warpgroup_commit_batch,
    cute::warpgroup_wait;
using cutlass::arch::fence_view_async_shared;

#define ATOM_(channels, inputs, types, ...)                                    \
  gmma::MMA_64x##channels##x##inputs##_F32##types<__VA_ARGS__>
#define ATOM(channels, inputs, types, ...)                                     \
  ATOM_(channels, inputs, types, __VA_ARGS__)
constexpr gmma::Major ROWS_FIRST = gmma::Major::K,
                      COLUMNS_FIRST = gmma::Major::MN;
template <class Atom, int... I, class... Operands>
D void multiply_add(float *d, cute::integer_sequence<int, I...>,
                    gmma::ScaleOut keep, const Operands &...operands) {
  Atom::fma(operands..., d[I]..., keep);
}
typedef cute::make_integer_sequence<int, WGMMA / 2> Sums64;
// 64 rows by WGMMA channels, both operands in shared memory: d += a b, or d = a
// b without `keep`
D void wgmma(float *d, u64 a, u64 b,
             gmma::ScaleOut keep = gmma::ScaleOut::One) {
  multiply_add<ATOM(WGMMA, 16, F16F16_SS, ROWS_FIRST, ROWS_FIRST)>(
      d, Sums64(), keep, (uint64_t)a, (uint64_t)b);
}
// the same in E4M3
D void wgmma8(float *d, u64 a, u64 b) {
  multiply_add<ATOM(WGMMA, 32, E4M3E4M3_SS_TN)>(
      d, Sums64(), gmma::ScaleOut::One, (uint64_t)a, (uint64_t)b);
}
// the first operand from registers, the second one by columns
D void wgmma_across(float *d, const A4 &a, u64 b) {
  multiply_add<ATOM(WGMMA, 16, F16F16_RS, ROWS_FIRST, COLUMNS_FIRST)>(
      d, Sums64(), gmma::ScaleOut::One, a.x, a.y, a.z, a.w, (uint64_t)b);
}
D u64 describe(const void *p, int leading, int stride) {
  return (u64)(cute::cast_smem_ptr_to_uint(p) & 0x3ffff) >> 4 |
         (u64)leading << 16 | (u64)stride << 32;
}
D void bulk(void *to, const void *from, u32 bytes, Barrier &landed) {
  cute::SM90_BULK_COPY_G2S::copy(from, (uint64_t *)&landed, to, bytes);
}

// Weights pass through a ring of slots. One thread copies a chunk with the TMA
// unit, which writes the way wgmma reads, and the slot's barrier flips when the
// bytes have landed.
template <class S> D void stage(S &s, int slot, const char *from) {
  s.arrived[slot].arrive_and_expect_tx(sizeof(s.weight[0]));
  bulk(s.weight[slot], from, sizeof(s.weight[0]), s.arrived[slot]);
}
template <int HELD, class S> D void stage_first(S &s, const char *from) {
  if (threadIdx.x)
    return;
#pragma unroll
  for (int i = 0; i < HELD; i++)
    s.arrived[i].init(1);
  cutlass::arch::fence_barrier_init();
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
    s.arrived[i].wait(0);
}

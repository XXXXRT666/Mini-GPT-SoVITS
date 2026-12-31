// What every kernel here shares, included in front of each source. The machine
// instructions come from CUTLASS.
#include <cuda/std/cstdint>
// NVRTC has no <stdint.h>, whose names CUTLASS takes for granted
using ::cuda::std::int16_t, ::cuda::std::int32_t, ::cuda::std::int64_t,
    ::cuda::std::int8_t, ::cuda::std::uint16_t, ::cuda::std::uint32_t,
    ::cuda::std::uint64_t, ::cuda::std::uint8_t, ::cuda::std::uintptr_t;
#include <cute/arch/copy.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>
#if __CUDA_ARCH__ >= 890
#include <cute/arch/mma_sm89.hpp>
#include <cutlass/float8.h> // for the conversion to E4M3
#endif
#include <cutlass/array.h> // which cutlass/arch/barrier.h needs before it
#include <cutlass/half.h>
#if __CUDA_ARCH__ == 900 // for wgmma.cu
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>
#include <cute/util/type_traits.hpp>
#include <cutlass/arch/barrier.h>
#endif
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef long long i64;
typedef unsigned long long u64;
typedef uint4 A4;
#define D static __device__ __forceinline__
// the shared memory of a kernel, which the host reads before the first launch
#define SHARED(name, bytes)                                                    \
  extern "C" __constant__ const int name##_shared = bytes;

// Programmatic dependent launch, from Hopper on. A kernel starts the next one
// at once with launch_dependent_grids(), reads what no running kernel writes
// (weights, tables), and calls wait_on_dependent_grids() before it touches
// anything else. A file calls both or neither: without the wait its kernels are
// launched in the ordinary way. These two are not from CUTLASS, where they do
// nothing on Blackwell unless asked and whose header for them takes as long to
// compile as all others here together.
D void launch_dependent_grids() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
D void wait_on_dependent_grids() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

D A4 ldg(const void *p) { return *(const A4 *)p; }
// a 16-byte copy from global to shared memory that skips the registers
D void cp16(void *d, const void *g) {
  cute::SM80_CP_ASYNC_CACHEGLOBAL<A4>::copy(*(const A4 *)g, *(A4 *)d);
}

D float h2f(u32 h) { return cutlass::half_t::bitcast((u16)h); }
D u32 f2h(float f) { return cutlass::half_t(f).raw(); }
D void halves(float *f, const A4 &v) {
  f[0] = h2f(v.x & 0xffff), f[1] = h2f(v.x >> 16), f[2] = h2f(v.y & 0xffff),
  f[3] = h2f(v.y >> 16);
  f[4] = h2f(v.z & 0xffff), f[5] = h2f(v.z >> 16), f[6] = h2f(v.w & 0xffff),
  f[7] = h2f(v.w >> 16);
}
D A4 pack(const float *f) {
  A4 v = {f2h(f[0]) | f2h(f[1]) << 16, f2h(f[2]) | f2h(f[3]) << 16,
          f2h(f[4]) | f2h(f[5]) << 16, f2h(f[6]) | f2h(f[7]) << 16};
  return v;
}
D float leaky(float x, float slope) { return x >= 0.f ? x : x * slope; }
D float shuffle(float x, int m) { return __shfl_xor_sync(0xffffffff, x, m); }
D void mma(float *c, const A4 &a, u32 b0, u32 b1) {
  cute::SM80_16x8x16_F32F16F16F32_TN::fma(c[0], c[1], c[2], c[3], a.x, a.y, a.z,
                                          a.w, b0, b1, c[0], c[1], c[2], c[3]);
}
// The same product summed in FP16, which GeForce GPUs do twice as fast. Two
// neighbouring sums share a register.
D void mma16(u32 *c, const A4 &a, u32 b0, u32 b1) {
  cute::SM80_16x8x16_F16F16F16F16_TN::fma(c[0], c[1], a.x, a.y, a.z, a.w, b0,
                                          b1, c[0], c[1]);
}
D void add_half(float *sums, const u32 *c) {
  sums[0] += h2f(c[0] & 0xffff), sums[1] += h2f(c[0] >> 16);
  sums[2] += h2f(c[1] & 0xffff), sums[3] += h2f(c[1] >> 16);
}

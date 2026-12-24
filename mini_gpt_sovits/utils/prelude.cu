// What every kernel here shares; cuda_kernels.py puts it in front of each
// source.
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef long long i64;
typedef unsigned long long u64;
#define D static __device__ __forceinline__
// the shared memory of a kernel, which the host reads before the first launch
#define SHARED(name, bytes)                                                    \
  extern "C" __constant__ const int name##_shared = bytes;

// Programmatic dependent launch, on targets that have it (DEPENDENT). A kernel
// starts the next one at once, reads what no running kernel writes (weights,
// tables), and waits before it touches anything else. A file calls both or
// neither: without the wait its kernels are launched in the ordinary way.
D void launch_next() {
#if DEPENDENT
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
D void wait_previous() {
#if DEPENDENT
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

struct __align__(16) A4 { u32 x, y, z, w; };
D A4 ldg(const void *p) {
  A4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
// a 16-byte copy from global to shared memory that skips the registers
D void cp16(void *d, const void *g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                   (u32)__cvta_generic_to_shared(d)),
               "l"(g)
               : "memory");
}
D void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }

D float h2f(u32 h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)h));
  return f;
}
D u32 f2h(float f) {
  u16 h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}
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
D float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
D float exp_fast(float x) { return exp2_fast(x * 1.4426950408889634f); }
D float rsqrt(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
D float shuffle(float x, int m) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(m));
  return y;
}
D void mma(float *c, const A4 &a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// The same product summed in FP16, which GeForce GPUs do twice as fast. Two
// neighbouring sums share a register.
D void mma16(u32 *c, const A4 &a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
               "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
D void add_half(float *sums, const u32 *c) {
  sums[0] += h2f(c[0] & 0xffff), sums[1] += h2f(c[0] >> 16);
  sums[2] += h2f(c[1] & 0xffff), sums[3] += h2f(c[1] >> 16);
}

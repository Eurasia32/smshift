// Runtime GROW helper library for closed-source cuBLASLt sm_90 nvjet persistent GEMM kernels.
// Uses Hopper QMD V04_00 sibling QMD dispatch (same mechanism as smshift) to spawn Cluster
// siblings onto reclaimed TPCs while the original nvjet launch is still running.
//
// Safety invariants enforced:
//   1. Atomically validates & copies clean pre-upload QMD snapshot from nvjet_yield.so's 64-slot
//      segregated ring under a single mutex into a private per-spawn slot.
//   2. Verifies exact per-kernel (counter_off, sib_off, do_grow==1) via PROGRAM_ADDRESS binding
//      and enforces SM 0 TPC enabled + revoke_qmd[0]==0.
//   3. Verifies device-side started_qmd[(target_qmd_va>>11)&0xFF] == target_qmd_va via
//      ld.global.acquire.sys.u64 BEFORE and AFTER copying CB0 (0xBAD9 if unstarted/reused).
//   4. Double-checks target_qmd[46], CB0[0x38], CB0[0x118]==prog_addr, CB0[0x210]==expected_gy,
//      and CB0[counter_off] before & after copying CB0 into native HBM3 sib_cb (with header
//      self-pointer relocation for CB0[0xc0] TMA descriptors).
//   5. Increments active_sib_warps + __threadfence_system() BEFORE atomicAdd(ctr_ptr) (defeats early EXIT).
//   6. Any error or zero-work fallback launches a clean k_empty_sib<<<1,32>>> QMD template.
//
// Build: nvcc -O2 -arch=sm_90a --shared -Xcompiler -fPIC nvjet_grow.cu -o libnvjet_grow.so -lcuda -ldl
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define SIB_MAGIC 0x51b1a0c1u

typedef void (*fn_arm_t)(uint32_t, uint32_t, uint32_t, uint32_t, int, uint32_t);
typedef int (*fn_copy_snap_t)(uint64_t, int, uint32_t*, uint32_t*, uint32_t*);
typedef void (*fn_cap_qmd_t)(void*);
typedef uint64_t (*fn_u64_t)(void);

static fn_arm_t g_arm_fn = nullptr;
static fn_copy_snap_t g_copy_snap_fn = nullptr;
static fn_cap_qmd_t g_cap_fn = nullptr;
static fn_u64_t g_ctrl_dp_fn = nullptr;

static bool g_inited = false;
static void* g_qbuf_h = nullptr;
static uint64_t g_qbuf_d = 0;
static uint64_t g_empty_qmd_d = 0;
static uint64_t g_cb_pool_d = 0;  // 2 MB HBM3 device memory pool for 256 x 8 KB sib_cb (TMA-safe!)
static unsigned g_next_sib = 0;
static unsigned* g_scratch = nullptr;
static unsigned* g_sink = nullptr;
static cudaStream_t g_probe_stream = nullptr;
static int g_tpc_sm0[128];
static int g_tpc_sm1[128];
static int g_sm0_tpc = -1;

__device__ static unsigned dev_smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

__global__ static void k_empty_sib() {}

__global__ static void k_mark_sms(unsigned* bits, unsigned long iters, unsigned* sink) {
  if (threadIdx.x == 0) atomicOr(&bits[dev_smid() / 32], 1u << (dev_smid() % 32));
  unsigned acc = threadIdx.x;
  for (unsigned long i = 0; i < iters; i++) acc = acc * 1664525u + 1013904223u;
  if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

__device__ static unsigned long long cb_addr(const unsigned* q, int i) {
  return ((unsigned long long)(q[48 + 2 * i + 1] & 0x7FFFFu) << 38) | ((unsigned long long)q[48 + 2 * i] << 6);
}
__device__ static unsigned cb_size(const unsigned* q, int i) { return (q[48 + 2 * i + 1] >> 19) << 4; }
__device__ static void set_cb_addr(unsigned* q, int i, unsigned long long a) {
  q[48 + 2 * i] = (unsigned)(a >> 6);
  q[48 + 2 * i + 1] = (q[48 + 2 * i + 1] & ~0x7FFFFu) | (unsigned)((a >> 38) & 0x7FFFFu);
}
__device__ static unsigned long long read_u64_vol(const volatile unsigned* p, unsigned byte_off) {
  unsigned lo = p[byte_off / 4];
  unsigned hi = p[byte_off / 4 + 1];
  return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ static unsigned long long read_u64_sys(const volatile unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.global.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__global__ static void k_nvjet_grow(const unsigned* snap_qmd, const unsigned* empty_qmd,
                                    unsigned long long target_qmd_va,
                                    const volatile unsigned long long* started_qmd_table,
                                    unsigned* sib_qmd, unsigned* sib_cb,
                                    uint4 mask, unsigned num_clusters, unsigned counter_off,
                                    unsigned sib_cb_off, int* active_sib_warps, unsigned* dbg_out) {
  const unsigned long long a0 = cb_addr(snap_qmd, 0);
  const unsigned sz = cb_size(snap_qmd, 0);
  const unsigned cga_w = snap_qmd[67] & 0x3Fu;
  const unsigned cga_h = (snap_qmd[67] >> 8) & 0x3Fu;
  const unsigned cga_sz = (cga_w ? cga_w : 1u) * (cga_h ? cga_h : 1u);
  // CTA_THREAD_DIMENSION0/1/2 (QMD V04_00 bits 1152..1199); every sibling warp decrements active_sib_warps
  const unsigned td0 = snap_qmd[36] & 0xFFFFu, td1 = snap_qmd[36] >> 16, td2 = snap_qmd[37] & 0xFFFFu;
  const unsigned threads_per_cta = td0 * (td1 ? td1 : 1u) * (td2 ? td2 : 1u);
  const unsigned warps_per_cta = (threads_per_cta + 31u) / 32u;
  const unsigned expected_w46 = snap_qmd[46];
  const unsigned expected_gy = snap_qmd[33] & 0xFFFFu;
  const unsigned long long expected_prog =
      ((unsigned long long)(snap_qmd[39] & 0x01FFFFFFu) << 32) | (unsigned long long)snap_qmd[38];

  // Truly safe noop: replaces sib_qmd with clean k_empty_sib<<<1,32>>> template.
  // Never reads sib_cb, never accesses user memory, never touches active_sib_warps.
  auto make_safe_noop = [&](unsigned code0, unsigned detail1, unsigned orig_stride_val) {
    for (int i = 0; i < 96; i++) sib_qmd[i] = empty_qmd[i];
    sib_qmd[5] = sib_qmd[6] = sib_qmd[7] = sib_qmd[9] = 0;
    sib_qmd[8] = (unsigned)((unsigned long long)sib_qmd >> 8);
    sib_qmd[44] = sib_qmd[45] = sib_qmd[46] = sib_qmd[47] = 0;
    sib_qmd[10] &= ~((1u << 0) | (1u << 16));
    sib_qmd[11] &= ~((1u << 0) | (1u << 16));
    sib_qmd[32] = 1u;
    sib_qmd[33] = (sib_qmd[33] & 0xFFFF0000u) | 1u;
    sib_qmd[34] = (sib_qmd[34] & 0xFFFF0000u) | 1u;
    __threadfence_system();
    if (dbg_out) {
      dbg_out[0] = code0;
      dbg_out[1] = detail1;
      dbg_out[2] = orig_stride_val;
      dbg_out[3] = 0u;
      dbg_out[4] = 0u;
      dbg_out[5] = warps_per_cta;
    }
  };

  if (!a0 || sz == 0 || sz > 8192 || sib_cb_off + 16 > sz || warps_per_cta == 0 || expected_gy == 0) {
    make_safe_noop(0xBAD1u, sz, 0u);
    return;
  }

  // Device-side proof that target_qmd_va has actually started executing on SM 0
  // (closes the entire pre-launch window, including prior ops and cuBLASLt's pre-GEMM memset!).
  const unsigned sidx = (unsigned)((target_qmd_va >> 11) & 0xFFULL);
  if (started_qmd_table) {
    unsigned long long st_before = read_u64_sys(&started_qmd_table[sidx]);
    if (st_before != target_qmd_va) {
      make_safe_noop(0xBAD9u, (unsigned)st_before, sidx);
      return;
    }
  }

  // Verify QMD word 46, CB0[0x38]==target_qmd_va, CB0[0x118]==prog_addr, AND CB0[0x210]==expected_gy
  // BEFORE copying CB0 (defeats QMD VA reuse AND stale/uncommitted CB0).
  const volatile unsigned* vqmd = (const volatile unsigned*)target_qmd_va;
  unsigned w46_before = vqmd[46];
  if (w46_before != expected_w46) {
    make_safe_noop(0xBAD5u, w46_before, expected_w46);
    return;
  }
  const volatile unsigned* vfrom = (const volatile unsigned*)a0;
  unsigned long long cb38_before = read_u64_vol(vfrom, 0x38);
  if (cb38_before != target_qmd_va) {
    make_safe_noop(0xBAD2u, (unsigned)cb38_before, 0u);
    return;
  }
  unsigned long long prog_before = read_u64_vol(vfrom, 0x118);
  unsigned stride_before = vfrom[0x210 / 4];
  if (prog_before != expected_prog || stride_before != expected_gy) {
    make_safe_noop(0xBAD7u, stride_before, expected_gy);
    return;
  }

  // Copy CB0 -> private HBM sib_cb
  for (unsigned i = 0; i < sz / 4; i++) sib_cb[i] = vfrom[i];
  __threadfence();

  // Verify started_qmd, QMD word 46, CB0[0x38], CB0[0x118], CB0[0x210], AND CB0[counter_off]
  // STILL match AFTER copying (proves target launch stayed live & CB0 untorn during the copy!).
  if (started_qmd_table) {
    unsigned long long st_after = read_u64_sys(&started_qmd_table[sidx]);
    if (st_after != target_qmd_va) {
      make_safe_noop(0xBAD9u, (unsigned)st_after, sidx);
      return;
    }
  }
  unsigned w46_after = vqmd[46];
  if (w46_after != expected_w46) {
    make_safe_noop(0xBAD6u, w46_after, expected_w46);
    return;
  }
  unsigned long long cb38_after = read_u64_vol(vfrom, 0x38);
  unsigned long long cb38_copied = ((unsigned long long)sib_cb[0x38 / 4 + 1] << 32) | (unsigned long long)sib_cb[0x38 / 4];
  if (cb38_after != target_qmd_va || cb38_copied != target_qmd_va) {
    make_safe_noop(0xBAD3u, (unsigned)cb38_after, 0u);
    return;
  }

  // Read counter ptr, orig_stride, total_tiles from our private verified sib_cb copy
  unsigned long long ctr_ptr =
      ((unsigned long long)sib_cb[counter_off / 4 + 1] << 32) | (unsigned long long)sib_cb[counter_off / 4];
  unsigned long long ctr_after = read_u64_vol(vfrom, counter_off);
  unsigned long long prog_copied =
      ((unsigned long long)sib_cb[0x118 / 4 + 1] << 32) | (unsigned long long)sib_cb[0x118 / 4];
  unsigned orig_stride = sib_cb[0x210 / 4];
  unsigned stride_after = vfrom[0x210 / 4];
  unsigned total_tiles = sib_cb[0x214 / 4];
  if (prog_copied != expected_prog || orig_stride != expected_gy || stride_after != expected_gy ||
      ctr_after != ctr_ptr || total_tiles == 0 || total_tiles >= 10000000u) {
    make_safe_noop(0xBAD8u, orig_stride, total_tiles);
    return;
  }
  if (!ctr_ptr || (ctr_ptr & 3ULL) != 0) {
    make_safe_noop(0xBAD4u, orig_stride, 0u);
    return;
  }

  // Peek remaining dynamic tiles to pick actual_clusters BEFORE incrementing active_sib_warps
  unsigned cur_raw = *(volatile const unsigned*)ctr_ptr;
  unsigned cur_tile = cur_raw + 2u * orig_stride;
  if (cur_tile >= total_tiles) {
    // Original launch already finished dynamic tiles -> launch empty noop without touching active_sib_warps
    make_safe_noop(total_tiles, total_tiles, orig_stride);
    return;
  }

  unsigned rem_tiles = total_tiles - cur_tile;
  unsigned max_useful = (rem_tiles + 1u) / 2u;
  unsigned actual_clusters = num_clusters < max_useful ? num_clusters : max_useful;
  if (actual_clusters == 0) actual_clusters = 1u;

  // Populate sibling QMD from clean snapshot (sanitize HW_ONLY_*, dep/release, PDL latch IDs)
  for (int i = 0; i < 96; i++) sib_qmd[i] = snap_qmd[i];
  sib_qmd[5] = sib_qmd[6] = sib_qmd[7] = sib_qmd[9] = 0;
  sib_qmd[8] = (unsigned)((unsigned long long)sib_qmd >> 8);
  sib_qmd[44] = sib_qmd[45] = sib_qmd[46] = sib_qmd[47] = 0;
  sib_qmd[0] |= (1u << 31);  // TPC_DISABLE_MASK_VALID
  sib_qmd[76] = mask.x; sib_qmd[77] = mask.y; sib_qmd[78] = mask.z; sib_qmd[79] = mask.w;
  sib_qmd[10] &= ~((1u << 0) | (1u << 16));
  sib_qmd[11] &= ~((1u << 0) | (1u << 16));
  for (int b = 0; b < 8; b++) {
    if (((sib_qmd[13] >> (4 * b)) & 1u) && cb_addr(sib_qmd, b) == a0)
      set_cb_addr(sib_qmd, b, (unsigned long long)sib_cb);
  }

  // Increment active_sib_warps + fence FIRST, BEFORE atomicAdd(ctr_ptr)!
  int add_warps = (int)(actual_clusters * cga_sz * warps_per_cta);
  atomicAdd(active_sib_warps, add_warps);
  __threadfence_system();

  unsigned claimed_raw = atomicAdd((unsigned*)ctr_ptr, 2u * actual_clusters);
  unsigned sib_base = claimed_raw + 2u * orig_stride;

  // Relocate CB0 self-pointers in header [0x00..0x208] (critically sib_cb[0xc0], which Hopper
  // nvjet uses via ULDC.64 c[0x0][0xc0] + 0x2c0/0x440 for TMA load/store tensor map descriptors!).
  // Without this relocation, sibling TMA fetches from orig_CB0 which wraps & gets overwritten under
  // high-rate Decode launches, causing Xid 13 (Illegal Instruction Parameter) on warps 8..11.
  unsigned hdr_end = sz < 0x210u ? sz : 0x210u;
  for (unsigned off = 0; off + 8 <= hdr_end; off += 8) {
    unsigned long long v = ((unsigned long long)sib_cb[off / 4 + 1] << 32) | (unsigned long long)sib_cb[off / 4];
    if (v >= a0 && v < a0 + (unsigned long long)sz) {
      unsigned long long nv = (unsigned long long)sib_cb + (v - a0);
      sib_cb[off / 4 + 0] = (unsigned)(nv & 0xFFFFFFFFULL);
      sib_cb[off / 4 + 1] = (unsigned)(nv >> 32);
    }
  }

  // Populate sibling private CB0 extensions
  sib_cb[0x210 / 4] = actual_clusters;
  sib_cb[sib_cb_off / 4 + 0] = SIB_MAGIC;
  sib_cb[sib_cb_off / 4 + 1] = sib_base;
  sib_cb[sib_cb_off / 4 + 2] = orig_stride;

  sib_qmd[33] = (sib_qmd[33] & 0xFFFF0000u) | (actual_clusters & 0xFFFFu);
  __threadfence_system();

  if (dbg_out) {
    dbg_out[0] = sib_base;
    dbg_out[1] = total_tiles;
    dbg_out[2] = orig_stride;
    dbg_out[3] = (unsigned)add_warps;
    dbg_out[4] = actual_clusters;
    dbg_out[5] = warps_per_cta;
  }
}

__global__ static void k_nop(unsigned* p) { p[0] += 1; }

static void probe_mask(const unsigned m[4], unsigned out[8]) {
  cudaMemsetAsync(g_scratch, 0, 32, g_probe_stream);
  g_arm_fn(m[0], m[1], m[2], m[3], 0, 0);
  k_mark_sms<<<2048, 128, 0, g_probe_stream>>>(g_scratch, 2000, g_sink);
  cudaMemcpyAsync(out, g_scratch, 32, cudaMemcpyDeviceToHost, g_probe_stream);
  cudaStreamSynchronize(g_probe_stream);
}

extern "C" {

__attribute__((visibility("default"))) int nvjet_grow_init(void) {
  if (g_inited) return 0;
  cudaFree(0);
  g_arm_fn = (fn_arm_t)dlsym(RTLD_DEFAULT, "nvjet_arm_qmd_edit");
  g_copy_snap_fn = (fn_copy_snap_t)dlsym(RTLD_DEFAULT, "nvjet_copy_grow_snapshot");
  g_cap_fn = (fn_cap_qmd_t)dlsym(RTLD_DEFAULT, "nvjet_arm_capture_next_qmd");
  g_ctrl_dp_fn = (fn_u64_t)dlsym(RTLD_DEFAULT, "nvjet_ctrl_dp");
  if (!g_arm_fn || !g_copy_snap_fn || !g_cap_fn || !g_ctrl_dp_fn) return -1;

  const size_t kBufSz = 4u << 20;
  void* h = MAP_FAILED;
  const uint64_t hints[] = {0x400000000ULL, 0x500000000ULL, 0x3000000000ULL, 0x4000000000ULL, 0x5000000000ULL};
  for (uint64_t hint : hints) {
    void* p = mmap((void*)hint, kBufSz, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != MAP_FAILED) { h = p; break; }
  }
  if (h == MAP_FAILED) return -3;
  memset(h, 0, kBufSz);
  CUdeviceptr dp = 0;
  if (cuMemHostRegister(h, kBufSz, CU_MEMHOSTREGISTER_DEVICEMAP) != CUDA_SUCCESS ||
      cuMemHostGetDevicePointer(&dp, h, 0) != CUDA_SUCCESS || (dp >> 40))
    return -4;
  g_qbuf_h = h;
  g_qbuf_d = (uint64_t)dp;
  g_empty_qmd_d = g_qbuf_d;  // first 512 B holds clean k_empty_sib QMD template

  void* cb_dev = nullptr;
  if (cudaMalloc(&cb_dev, 256ULL * 8192ULL) != cudaSuccess || !cb_dev) return -6;
  cudaMemset(cb_dev, 0, 256ULL * 8192ULL);
  g_cb_pool_d = (uint64_t)cb_dev;

  cudaMalloc(&g_scratch, 4096);
  cudaMalloc(&g_sink, 16384 * 4);
  cudaStreamCreateWithFlags(&g_probe_stream, cudaStreamNonBlocking);

  // Capture clean QMD V04_00 template of k_empty_sib<<<1, 32>>> for truly safe noop fallbacks
  g_cap_fn(g_qbuf_h);
  k_empty_sib<<<1, 32, 0, g_probe_stream>>>();
  cudaStreamSynchronize(g_probe_stream);
  if (((const uint8_t*)g_qbuf_h)[72] != 0x40) {
    fprintf(stderr, "[nvjet_grow] failed to capture k_empty_sib QMD template (ver=%#x)\n",
            ((const uint8_t*)g_qbuf_h)[72]);
    return -5;
  }

  unsigned all_zero[4] = {0, 0, 0, 0}, all_sms[8] = {0};
  probe_mask(all_zero, all_sms);
  int valid_tpcs = 0;
  for (int b = 0; b < 128; b++) {
    g_tpc_sm0[b] = g_tpc_sm1[b] = -1;
    unsigned m[4] = {0, 0, 0, 0}, wo[8] = {0};
    m[b / 32] |= (1u << (b % 32));
    probe_mask(m, wo);
    for (int sm = 0; sm < 256; sm++) {
      bool had = (all_sms[sm / 32] >> (sm % 32)) & 1u;
      bool now = (wo[sm / 32] >> (sm % 32)) & 1u;
      if (had && !now) {
        if (g_tpc_sm0[b] < 0) g_tpc_sm0[b] = sm;
        g_tpc_sm1[b] = sm;
      }
    }
    if (g_tpc_sm0[b] >= 0) {
      valid_tpcs++;
      if (g_tpc_sm0[b] == 0 || g_tpc_sm1[b] == 0) g_sm0_tpc = b;
    }
  }
  const char* qenv = getenv("NVJET_QUIET");
  if (!(qenv && qenv[0] && qenv[0] != '0')) {
    fprintf(stderr, "[nvjet_grow] inited qbuf=%#llx empty_qmd=%#llx valid_tpcs=%d sm0_tpc=%d\n",
            (unsigned long long)g_qbuf_d, (unsigned long long)g_empty_qmd_d, valid_tpcs, g_sm0_tpc);
  }
  g_inited = true;
  return valid_tpcs;
}

__attribute__((visibility("default"))) int nvjet_grow_tpc_mask_for_sms(int sm_lo, int sm_hi, uint32_t out_mask[4]) {
  out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = ~0u;
  int cnt = 0;
  for (int b = 0; b < 128; b++) {
    if (g_tpc_sm0[b] >= sm_lo && g_tpc_sm1[b] < sm_hi) {
      out_mask[b / 32] &= ~(1u << (b % 32));
      cnt++;
    }
  }
  return cnt;
}

// Spawn Cluster siblings onto [sm_lo, sm_hi) for a specific target_qmd_va.
// Automatically looks up its exact QMD snapshot and per-kernel (counter_off, sib_off, do_grow==1).
// Usage constraints:
//   - Original launch MUST include SM 0's TPC in its active TPC mask (enforced below).
//   - Callers MUST NOT revoke SM 0 (revoke_qmd[0] must remain 0) while growing, since SM 0 is the
//     sole completion waiter for active_sib_warps.
// Returns >0 (number of TPCs requested) on launch, 0 if refused safely, <0 on arg error.
__attribute__((visibility("default"))) int nvjet_grow_spawn(
    void* side_stream_ptr, uint64_t target_qmd_va, int sm_lo, int sm_hi,
    uint64_t active_sib_warps_dp, uint32_t dbg_host[6]) {
  if (!g_inited || !target_qmd_va || !active_sib_warps_dp || g_sm0_tpc < 0) return -1;

  uint32_t m[4];
  int n_tpcs = nvjet_grow_tpc_mask_for_sms(sm_lo, sm_hi, m);
  if (n_tpcs <= 0) return -2;

  // Allocate private per-spawn slot (1024 B: +0 sib_qmd, +512 immutable host copy of snap_qmd)
  unsigned slot = __sync_fetch_and_add(&g_next_sib, 1u) % 256u;
  uint64_t slot_off    = 0x1000ULL + (uint64_t)slot * 1024ULL;
  uint32_t* priv_snap_h = (uint32_t*)((char*)g_qbuf_h + slot_off + 512ULL);
  uint64_t sib_qmd_va  = g_qbuf_d + slot_off;
  uint64_t priv_snap_va = g_qbuf_d + slot_off + 512ULL;
  uint64_t sib_cb_va   = g_cb_pool_d + (uint64_t)slot * 8192ULL;

  // Atomically validate (meta_idx, do_grow, cb0_sz, SM 0 TPC enabled, revoke_qmd[0]==0)
  // AND copy the 384 B snapshot into priv_snap_h under a single mutex lock!
  uint32_t counter_off = 0, sib_cb_off = 0;
  if (!g_copy_snap_fn(target_qmd_va, g_sm0_tpc, priv_snap_h, &counter_off, &sib_cb_off)) {
    return 0;  // safely refused (no snapshot, do_grow==0, or SM 0 disabled/revoked)
  }
  __sync_synchronize();

  uint64_t ctrl_dp = g_ctrl_dp_fn();
  if (!ctrl_dp) return -7;
  const volatile unsigned long long* started_tbl =
      (const volatile unsigned long long*)(ctrl_dp + 0x2100ULL);

  cudaStream_t side = (cudaStream_t)side_stream_ptr;
  unsigned* d_dbg = dbg_host ? (unsigned*)(g_qbuf_d + 0x400ULL) : nullptr;
  g_arm_fn(0, 0, 0, 0, 0, 0);
  k_nvjet_grow<<<1, 1, 0, side>>>((const unsigned*)priv_snap_va, (const unsigned*)g_empty_qmd_d,
                                  (unsigned long long)target_qmd_va, started_tbl,
                                  (unsigned*)sib_qmd_va, (unsigned*)sib_cb_va,
                                  make_uint4(m[0], m[1], m[2], m[3]),
                                  (unsigned)n_tpcs, counter_off, sib_cb_off,
                                  (int*)active_sib_warps_dp, d_dbg);

  g_arm_fn(0, 0, 0, 0, 1, (uint32_t)(sib_qmd_va >> 8));
  k_nop<<<1, 1, 0, side>>>(g_scratch + 200);

  if (dbg_host) {
    cudaStreamSynchronize(side);
    __sync_synchronize();
    memcpy(dbg_host, (const char*)g_qbuf_h + 0x400ULL, 24);
  }
  return n_tpcs;
}

}  // extern "C"

// Live LD_PRELOAD binary patcher for cuBLASLt sm_90 nvjet persistent GEMM kernels.
// Supports:
//   - Runtime SHRINK with per-launch QMD (c[0x0][0x38]) filtering
//   - Runtime GROW via 64-slot segregated QMD snapshot ring + PROGRAM_ADDRESS metadata binding
//   - Device-side started_qmd proof (SM 0 lane 0 stamps started_qmd[(qmd_va>>11)&0xFF])
//   - Single-EXIT stream-completion guard with MEMBAR.SC.GPU and 50 ms GPU globaltimer timeout
//
// Control page (dynamically allocated via mmap(NULL) + CU_MEMHOSTREGISTER_DEVICEMAP):
//   +0x0000: uint64_t revoke_qmd[256]     (0 = run, 1 = wildcard, >1 = revoke ONLY launch with c[0x0][0x38]==val)
//   +0x1000: uint64_t exit_ts[256]        (%globaltimer written by yielding rank-0 SM)
//   +0x2000: int32_t  active_sib_warps    (in-flight sibling warps; non-revoked orig SM 0 waits before EXIT)
//   +0x2010: uint32_t timeout_flag        (non-zero elapsed_ns if SM 0 wait hit 50 ms GPU timeout)
//   +0x2100: uint64_t started_qmd[256]    (SM 0 lane 0 writes qmd_va; cbid==2 clears on same-VA reuse)
//   +0x3000..+0xAFFF: 64 x 512 B segregated QMD snapshot rings (slots 0..31 prefill, 32..63 other)
//
// Environment variables:
//   NVJET_YIELD_DISABLE=1  Disable SASS patching completely (passthrough)
//   NVJET_GROW_DISABLE=1   Patch Shrink only (disable Grow detours)
//   NVJET_QUIET=1          Suppress informational [nvjet_yield] stderr logs (errors still logged)
//
// Build: gcc -O2 -Wall -Wextra -Werror -shared -fPIC nvjet_yield.c -o nvjet_yield.so -ldl -lpthread
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define MAP_SZ      (64u << 10)
#define SIB_MAGIC   0x51b1a0c1u
#define SNAP_SLOTS  64
#define SNAP_HALF   32
#define SNAP_BASE   0x3000ULL
#define SNAP_STRIDE 512ULL
#define MAX_KERNELS 64
#define MAX_HANDLES 256

#ifndef NVJET_TEST_CLI
static void* (*real_dlsym)(void*, const char*) = NULL;
static int g_registered = 0;
#endif
static void* g_ctrl_map = NULL;
static uint64_t g_ctrl_dp = 0;

// Per-kernel patched metadata keyed by func_name + handle + QMD PROGRAM_ADDRESS
typedef struct {
  char name[128];       // section name ".text.nvjet..."
  char func_name[128];  // symbol name "nvjet..."
  uint64_t prog_addr;   // QMD V04_00 PROGRAM_ADDRESS (bits 1216..1272), bound on first launch
  uint32_t counter_off;
  uint32_t sib_off;
  uint32_t min_cb0_sz;
  int do_grow;
} KernelMeta;

typedef struct {
  void* handle;
  int meta_idx;
} HandleMapEntry;

static pthread_mutex_t g_meta_mu = PTHREAD_MUTEX_INITIALIZER;
static KernelMeta g_kernels[MAX_KERNELS];
static int g_n_kernels = 0;
#ifndef NVJET_TEST_CLI
static HandleMapEntry g_handles[MAX_HANDLES];
static int g_n_handles = 0;
static volatile uint64_t g_handle_bloom = 0;
static int g_unmapped_cga_logged = 0;
static int g_snap_was_masked[SNAP_SLOTS];
static uint32_t g_snap_next_pref = 0;
static uint32_t g_snap_next_other = 0;
#endif
static uint32_t g_grow_refused = 0;

static inline int nvjet_is_quiet(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* e = getenv("NVJET_QUIET");
    cached = (e && e[0] && e[0] != '0') ? 1 : 0;
  }
  return cached;
}

// 64-slot segregated QMD snapshot ring keyed by qmd_va (deduped on reuse; stores exact meta_idx!)
static uint64_t g_snap_qmd_va[SNAP_SLOTS];
static uint32_t g_snap_cb0_sz[SNAP_SLOTS];
static int g_snap_meta_idx[SNAP_SLOTS];
static int g_snap_orig_mask_valid[SNAP_SLOTS];
static uint32_t g_snap_orig_mask[SNAP_SLOTS][4];

#ifndef NVJET_TEST_CLI
typedef struct { unsigned char b[16]; } CUuuid;
static const CUuuid kCbId = {{0x2c, 0x8e, 0x0a, 0xd8, 0x07, 0x10, 0xab, 0x4e,
                              0x90, 0xdd, 0x54, 0x71, 0x9f, 0xe5, 0xf7, 0x4b}};
static int g_qmd_cb_init = 0;
static __thread uint32_t t_last_pre_cb0_sz = 0;
static __thread int t_last_pre_snap_slot = -1;
static __thread int t_launching_meta_idx = -1;
#endif
static volatile uint64_t g_last_cga_qmd_va = 0;
static volatile uint64_t g_prefill_qmd_va = 0;
static volatile int g_prefill_was_masked = 0;

static __thread void* t_cap_next_qmd_dst = NULL;
static __thread int t_arm = 0;
static __thread uint32_t t_mask[4] = {0, 0, 0, 0};
static __thread int t_dep = 0;
static __thread uint32_t t_dep_ptr = 0;
static __thread int t_persist_mask_en = 0;
static __thread uint32_t t_persist_mask[4] = {0, 0, 0, 0};
static __thread int t_is_prefill_thread = 0;

#ifndef NVJET_TEST_CLI
typedef int (*fn_lld_t)(void*, const void*, void*, void**, unsigned, void*, void**, unsigned);
typedef int (*fn_mld_t)(void*, const void*);
typedef int (*fn_mldx_t)(void*, const void*, unsigned, void*, void**);
typedef int (*fn_lgk_t)(void**, void*, const char*);
typedef int (*fn_kgf_t)(void**, void*);
typedef int (*fn_mgf_t)(void**, void*, const char*);
typedef int (*fn_lk_t)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                       unsigned, void*, void**, void**);
typedef int (*fn_lkx_t)(const void*, void*, void**, void**);
typedef int (*fn_ctx_cur_t)(void**);
typedef int (*fn_gpa_t)(const char*, void**, int, uint64_t);
typedef int (*fn_gpa2_t)(const char*, void**, int, uint64_t, void*);
typedef int (*fn_reg_t)(void*, size_t, unsigned);
typedef int (*fn_gdp_t)(uint64_t*, void*, unsigned);
typedef int (*fn_get_tbl_t)(const void**, const CUuuid*);

static fn_lld_t r_lld = NULL;
static fn_mld_t r_mld = NULL;
static fn_mldx_t r_mldx = NULL;
static fn_lgk_t r_lgk = NULL;
static fn_kgf_t r_kgf = NULL;
static fn_mgf_t r_mgf = NULL;
static fn_lk_t r_lk = NULL;
static fn_lk_t r_lk_ptsz = NULL;
static fn_lkx_t r_lkx = NULL;
static fn_lkx_t r_lkx_ptsz = NULL;
static fn_gpa_t r_gpa = NULL;
static fn_gpa2_t r_gpa2 = NULL;

static inline uint64_t handle_bloom_bit(void* h) {
  uint64_t x = (uint64_t)(uintptr_t)h;
  x ^= x >> 17;
  x *= 0xbf58476d1ce4e5b9ULL;
  return 1ULL << ((x >> 58) & 63u);
}

static void register_handle_locked(void* h, int meta_idx) {
  if (!h || meta_idx < 0) return;
  g_handle_bloom |= handle_bloom_bit(h);
  for (int i = 0; i < g_n_handles; i++) {
    if (g_handles[i].handle == h) { g_handles[i].meta_idx = meta_idx; return; }
  }
  if (g_n_handles < MAX_HANDLES) {
    g_handles[g_n_handles].handle = h;
    g_handles[g_n_handles].meta_idx = meta_idx;
    g_n_handles++;
  }
}

static int lookup_handle(void* h) {
  if (!h) return -1;
  // Lock-free 64-bit bloom fast path avoids mutex acquisition on non-nvjet launches
  if ((g_handle_bloom & handle_bloom_bit(h)) == 0) return -1;
  int idx = -1;
  pthread_mutex_lock(&g_meta_mu);
  for (int i = 0; i < g_n_handles; i++) {
    if (g_handles[i].handle == h) { idx = g_handles[i].meta_idx; break; }
  }
  pthread_mutex_unlock(&g_meta_mu);
  return idx;
}
#endif

static int lookup_meta_by_func_name_locked(const char* fn) {
  if (!fn) return -1;
  for (int i = 0; i < g_n_kernels; i++) {
    if (strcmp(g_kernels[i].func_name, fn) == 0) return i;
  }
  return -1;
}

__attribute__((visibility("default"))) void* nvjet_ctrl_ptr(void) { return g_ctrl_map; }
__attribute__((visibility("default"))) void* nvjet_log_ptr(void) {
  return g_ctrl_map ? (void*)((char*)g_ctrl_map + 0x1000) : NULL;
}
__attribute__((visibility("default"))) void* nvjet_active_sib_ptr(void) {
  return g_ctrl_map ? (void*)((char*)g_ctrl_map + 0x2000) : NULL;
}
__attribute__((visibility("default"))) void* nvjet_timeout_flag_ptr(void) {
  return g_ctrl_map ? (void*)((char*)g_ctrl_map + 0x2010) : NULL;
}
__attribute__((visibility("default"))) void* nvjet_started_qmd_ptr(void) {
  return g_ctrl_map ? (void*)((char*)g_ctrl_map + 0x2100) : NULL;
}
__attribute__((visibility("default"))) uint64_t nvjet_ctrl_dp(void) { return g_ctrl_dp; }
__attribute__((visibility("default"))) uint64_t nvjet_last_qmd_va(void) { return g_last_cga_qmd_va; }
__attribute__((visibility("default"))) void nvjet_clear_last_qmd_va(void) { g_last_cga_qmd_va = 0; }
__attribute__((visibility("default"))) uint64_t nvjet_prefill_qmd_va(void) { return g_prefill_qmd_va; }
__attribute__((visibility("default"))) int nvjet_prefill_was_masked(void) { return g_prefill_was_masked; }
__attribute__((visibility("default"))) void nvjet_clear_prefill_qmd_va(void) {
  g_prefill_qmd_va = 0;
  g_prefill_was_masked = 0;
}

// Lookup exact clean pre-upload QMD snapshot device VA for a specific launch qmd_va.
__attribute__((visibility("default"))) uint64_t nvjet_snap_dp_for_qmd(uint64_t qmd_va) {
  if (!qmd_va || !g_ctrl_dp) return 0;
  uint64_t res = 0;
  pthread_mutex_lock(&g_meta_mu);
  for (int i = 0; i < SNAP_SLOTS; i++) {
    if (g_snap_qmd_va[i] == qmd_va) {
      res = g_ctrl_dp + SNAP_BASE + (uint64_t)i * SNAP_STRIDE;
      break;
    }
  }
  pthread_mutex_unlock(&g_meta_mu);
  return res;
}

// Query exact (counter_off, sib_off) for a specific launch qmd_va using its bound KernelMeta.
// Returns 1 iff qmd_va has a valid snapshot belonging to a patched nvjet kernel with do_grow == 1
// and sib_off + 16 <= cb0_sz; returns 0 (refuse grow) and increments g_grow_refused otherwise.
__attribute__((visibility("default"))) int nvjet_grow_params_for_qmd(
    uint64_t qmd_va, uint32_t* out_ctr_off, uint32_t* out_sib_off) {
  if (!qmd_va || !out_ctr_off || !out_sib_off) return 0;
  int ok = 0;
  const char* reason = "no_snap";
  pthread_mutex_lock(&g_meta_mu);
  for (int i = 0; i < SNAP_SLOTS; i++) {
    if (g_snap_qmd_va[i] == qmd_va) {
      int m = g_snap_meta_idx[i];
      uint32_t cb0_sz = g_snap_cb0_sz[i];
      if (m < 0 || m >= g_n_kernels) {
        reason = "unpatched_kernel";
      } else if (!g_kernels[m].do_grow) {
        reason = "do_grow_0";
      } else if (g_kernels[m].sib_off + 16 > cb0_sz) {
        reason = "cb0_too_small";
      } else {
        *out_ctr_off = g_kernels[m].counter_off;
        *out_sib_off = g_kernels[m].sib_off;
        ok = 1;
      }
      break;
    }
  }
  if (!ok) {
    g_grow_refused++;
    if (!nvjet_is_quiet() && g_grow_refused <= 16) {
      fprintf(stderr, "[nvjet_yield] grow refused for qmd=%#llx: %s (total_refused=%u)\n",
              (unsigned long long)qmd_va, reason, g_grow_refused);
    }
  }
  pthread_mutex_unlock(&g_meta_mu);
  return ok;
}

// Check whether the original launch for qmd_va has a given TPC bit enabled (not disabled in its
// actual uploaded TPC_DISABLE_MASK) AND revoke_qmd[0] == 0. SM 0 must be active & unrevoked to wait.
__attribute__((visibility("default"))) int nvjet_snap_allows_tpc(uint64_t qmd_va, int tpc_bit) {
  if (!qmd_va || !g_ctrl_map || tpc_bit < 0 || tpc_bit >= 128) return 0;
  // Constraint: SM 0 must not be revoked while growing (SM 0 is the sole sibling completion waiter)
  if (((const volatile uint64_t*)g_ctrl_map)[0] != 0) return 0;
  int ok = 0;
  pthread_mutex_lock(&g_meta_mu);
  for (int i = 0; i < SNAP_SLOTS; i++) {
    if (g_snap_qmd_va[i] == qmd_va) {
      int disabled = g_snap_orig_mask_valid[i]
                         ? ((g_snap_orig_mask[i][tpc_bit / 32] >> (tpc_bit % 32)) & 1)
                         : 0;
      ok = disabled ? 0 : 1;
      break;
    }
  }
  pthread_mutex_unlock(&g_meta_mu);
  return ok;
}

// Atomic single-mutex snapshot copy + full safety validation for nvjet_grow_spawn:
// Copies the 384 B clean pre-upload QMD into caller's private buffer so GPU k_nvjet_grow
// NEVER reads from the live shared snapshot ring while other threads launch kernels.
// Returns 1 on success, 0 on safe refusal (and logs/counts reason).
__attribute__((visibility("default"))) int nvjet_copy_grow_snapshot(
    uint64_t qmd_va, int sm0_tpc, uint32_t out_qmd_96[96],
    uint32_t* out_ctr_off, uint32_t* out_sib_off) {
  if (!qmd_va || !g_ctrl_map || !out_qmd_96 || !out_ctr_off || !out_sib_off) return 0;
  if (sm0_tpc < 0 || sm0_tpc >= 128) return 0;
  if (((const volatile uint64_t*)g_ctrl_map)[0] != 0) {
    pthread_mutex_lock(&g_meta_mu);
    g_grow_refused++;
    if (!nvjet_is_quiet() && g_grow_refused <= 16)
      fprintf(stderr, "[nvjet_yield] grow refused for qmd=%#llx: sm0_revoked\n", (unsigned long long)qmd_va);
    pthread_mutex_unlock(&g_meta_mu);
    return 0;
  }
  int ok = 0;
  const char* reason = "no_snap";
  pthread_mutex_lock(&g_meta_mu);
  for (int i = 0; i < SNAP_SLOTS; i++) {
    if (g_snap_qmd_va[i] == qmd_va) {
      int m = g_snap_meta_idx[i];
      uint32_t cb0_sz = g_snap_cb0_sz[i];
      int disabled = g_snap_orig_mask_valid[i]
                         ? ((g_snap_orig_mask[i][sm0_tpc / 32] >> (sm0_tpc % 32)) & 1)
                         : 0;
      if (m < 0 || m >= g_n_kernels) {
        reason = "unpatched_kernel";
      } else if (!g_kernels[m].do_grow) {
        reason = "do_grow_0";
      } else if (g_kernels[m].sib_off + 16 > cb0_sz) {
        reason = "cb0_too_small";
      } else if (disabled) {
        reason = "sm0_tpc_disabled";
      } else {
        memcpy(out_qmd_96, (const char*)g_ctrl_map + SNAP_BASE + (size_t)i * SNAP_STRIDE,
               96 * sizeof(uint32_t));
        *out_ctr_off = g_kernels[m].counter_off;
        *out_sib_off = g_kernels[m].sib_off;
        ok = 1;
      }
      break;
    }
  }
  if (!ok) {
    g_grow_refused++;
    if (!nvjet_is_quiet() && g_grow_refused <= 16) {
      fprintf(stderr, "[nvjet_yield] grow refused for qmd=%#llx: %s (total_refused=%u)\n",
              (unsigned long long)qmd_va, reason, g_grow_refused);
    }
  }
  pthread_mutex_unlock(&g_meta_mu);
  return ok;
}

__attribute__((visibility("default"))) uint32_t nvjet_grow_refused_count(void) {
  uint32_t c;
  pthread_mutex_lock(&g_meta_mu);
  c = g_grow_refused;
  pthread_mutex_unlock(&g_meta_mu);
  return c;
}

// Arm one-shot capture of the next pre-upload QMD (384 B) launched on this thread
// (used by nvjet_grow_init to snapshot an empty noop kernel QMD template).
__attribute__((visibility("default"))) void nvjet_arm_capture_next_qmd(void* host_dst_384b) {
  t_cap_next_qmd_dst = host_dst_384b;
}

// TODO(remove): legacy global convenience getters kept only for backward compatibility;
// callers should use nvjet_grow_params_for_qmd(qmd_va, ...).
__attribute__((visibility("default"))) uint32_t nvjet_counter_off(void) {
  uint32_t r = 0x840;
  pthread_mutex_lock(&g_meta_mu);
  if (g_n_kernels > 0) r = g_kernels[g_n_kernels - 1].counter_off;
  pthread_mutex_unlock(&g_meta_mu);
  return r;
}
// TODO(remove): legacy global convenience getter.
__attribute__((visibility("default"))) uint32_t nvjet_sib_cb_off(void) {
  uint32_t r = 0x8e0;
  pthread_mutex_lock(&g_meta_mu);
  if (g_n_kernels > 0) r = g_kernels[g_n_kernels - 1].sib_off;
  pthread_mutex_unlock(&g_meta_mu);
  return r;
}

#ifndef NVJET_TEST_CLI
static void set_qmd_bits(uint32_t* t, int lo, int width, uint32_t v) {
  for (int i = 0; i < width; i++) {
    int b = lo + i;
    t[b / 32] = (t[b / 32] & ~(1u << (b % 32))) | (((v >> i) & 1u) << (b % 32));
  }
}
#endif

__attribute__((visibility("default"))) void nvjet_arm_qmd_edit(
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int dep, uint32_t dep_ptr) {
  t_arm = 1;
  t_mask[0] = m0; t_mask[1] = m1; t_mask[2] = m2; t_mask[3] = m3;
  t_dep = dep;
  t_dep_ptr = dep_ptr;
}

__attribute__((visibility("default"))) void nvjet_set_thread_mask(
    int enable, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
  t_persist_mask_en = enable;
  t_persist_mask[0] = m0; t_persist_mask[1] = m1; t_persist_mask[2] = m2; t_persist_mask[3] = m3;
}

__attribute__((visibility("default"))) void nvjet_set_prefill_thread(int is_prefill) {
  t_is_prefill_thread = is_prefill;
}

#ifndef NVJET_TEST_CLI
static void qmd_cb(void* ud, int dom, int cbid, const void* p) {
  (void)ud; (void)dom;
  const uint64_t* w = (const uint64_t*)p;
  if (cbid == 1) {
    uint32_t* t = (uint32_t*)w[4];
    if (t_cap_next_qmd_dst) {
      memcpy(t_cap_next_qmd_dst, t, 96 * sizeof(uint32_t));
      t_cap_next_qmd_dst = NULL;
    }
    uint32_t cb0_sz = (t[49] >> 19) << 4;
    uint32_t gy = t[33] & 0xFFFFu;
    uint32_t cga = t[67];
    uint64_t prog_addr = ((uint64_t)(t[39] & 0x01FFFFFFu) << 32) | (uint64_t)t[38];
    t_last_pre_cb0_sz = cb0_sz;
    t_last_pre_snap_slot = -1;

    // Identify patched nvjet kernel strictly via launch-handle or bound QMD PROGRAM_ADDRESS
    // (avoids matching FA3 / other cluster kernels and eliminates cb0_sz cross-variant conflicts).
    int meta_idx = t_launching_meta_idx;
    if (((const uint8_t*)t)[72] == 0x40 && gy > 1 && cga != 0) {
      pthread_mutex_lock(&g_meta_mu);
      if (meta_idx >= 0 && meta_idx < g_n_kernels) {
        if (prog_addr != 0 && g_kernels[meta_idx].prog_addr != prog_addr) {
          g_kernels[meta_idx].prog_addr = prog_addr;
          if (!nvjet_is_quiet()) {
            fprintf(stderr, "[nvjet_yield] bound prog=%#llx -> %s (grow=%d ctr=%#x sib=%#x)\n",
                    (unsigned long long)prog_addr, g_kernels[meta_idx].func_name,
                    g_kernels[meta_idx].do_grow, g_kernels[meta_idx].counter_off,
                    g_kernels[meta_idx].sib_off);
          }
        }
      } else if (prog_addr != 0) {
        for (int k = 0; k < g_n_kernels; k++) {
          if (g_kernels[k].prog_addr == prog_addr) { meta_idx = k; break; }
        }
      }
      if (meta_idx >= 0 && g_ctrl_map) {
        // Segregate Prefill snapshots (slots 0..31) from Decode/other snapshots (slots 32..63)
        // so high-frequency Decode launches never evict an active Prefill snapshot.
        int slot = t_is_prefill_thread
                       ? (int)(g_snap_next_pref++ % SNAP_HALF)
                       : (SNAP_HALF + (int)(g_snap_next_other++ % SNAP_HALF));
        memcpy((char*)g_ctrl_map + SNAP_BASE + (size_t)slot * SNAP_STRIDE, t, 96 * sizeof(uint32_t));
        g_snap_qmd_va[slot] = 0;  // stamped on cbid == 2
        g_snap_cb0_sz[slot] = cb0_sz;
        g_snap_was_masked[slot] = t_persist_mask_en;
        g_snap_meta_idx[slot] = meta_idx;
        t_last_pre_snap_slot = slot;
        __sync_synchronize();
      } else if (meta_idx < 0 && cb0_sz >= 0x580 && g_unmapped_cga_logged < 8) {
        g_unmapped_cga_logged++;
        if (!nvjet_is_quiet()) {
          fprintf(stderr, "[nvjet_yield] ignoring unpatched CGA kernel prog=%#llx cb0_sz=%#x gy=%u\n",
                  (unsigned long long)prog_addr, cb0_sz, gy);
        }
      }
      pthread_mutex_unlock(&g_meta_mu);
    }

    if (t_arm) {
      if (((const uint8_t*)t)[72] == 0x40) {
        for (int i = 0; i < 4; i++) t[76 + i] = t_mask[i];
        set_qmd_bits(t, 31, 1, 1);  // TPC_DISABLE_MASK_VALID
        if (t_dep) {
          set_qmd_bits(t, 480, 32, t_dep_ptr);
          set_qmd_bits(t, 374, 3, 1);  // QMD_SCHEDULE
          set_qmd_bits(t, 373, 1, 1);
        }
      }
      t_arm = 0;
      t_dep = 0;
    } else if (t_persist_mask_en && ((const uint8_t*)t)[72] == 0x40) {
      for (int i = 0; i < 4; i++) t[76 + i] = t_persist_mask[i];
      set_qmd_bits(t, 31, 1, 1);  // TPC_DISABLE_MASK_VALID
    }
    if (t_last_pre_snap_slot >= 0) {
      int slot = t_last_pre_snap_slot;
      pthread_mutex_lock(&g_meta_mu);
      g_snap_orig_mask_valid[slot] = (int)((t[0] >> 31) & 1u);
      for (int i = 0; i < 4; i++) g_snap_orig_mask[slot][i] = t[76 + i];
      pthread_mutex_unlock(&g_meta_mu);
    }
  } else if (cbid == 2) {
    uint64_t qmd_va = w[5];
    if (g_ctrl_map && qmd_va) {
      volatile uint64_t* started = (volatile uint64_t*)((char*)g_ctrl_map + 0x2100);
      uint32_t sidx = (uint32_t)((qmd_va >> 11) & 0xFFu);
      if (started[sidx] == qmd_va) {
        started[sidx] = 0;
        __sync_synchronize();
      }
    }
    pthread_mutex_lock(&g_meta_mu);
    if (t_last_pre_snap_slot >= 0) {
      int slot = t_last_pre_snap_slot;
      t_last_pre_snap_slot = -1;
      // Invalidate any stale snapshot sharing this qmd_va before stamping the new slot
      for (int i = 0; i < SNAP_SLOTS; i++) {
        if (i != slot && g_snap_qmd_va[i] == qmd_va) {
          g_snap_qmd_va[i] = 0;
          g_snap_meta_idx[i] = -1;
        }
      }
      g_snap_qmd_va[slot] = qmd_va;
      int was_m = g_snap_was_masked[slot];
      pthread_mutex_unlock(&g_meta_mu);
      g_last_cga_qmd_va = qmd_va;
      if (t_is_prefill_thread) {
        g_prefill_qmd_va = qmd_va;
        g_prefill_was_masked = was_m;
      }
    } else {
      // Even a non-nvjet launch reusing this qmd_va invalidates any stale snapshot
      for (int i = 0; i < SNAP_SLOTS; i++) {
        if (g_snap_qmd_va[i] == qmd_va) {
          g_snap_qmd_va[i] = 0;
          g_snap_meta_idx[i] = -1;
        }
      }
      pthread_mutex_unlock(&g_meta_mu);
    }
  }
}

static void ensure_ctrl_map(void) {
  if (!g_ctrl_map) {
    void* p = mmap(NULL, MAP_SZ, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      perror("[nvjet_yield] mmap ctrl page");
      return;
    }
    memset(p, 0, MAP_SZ);
    g_ctrl_map = p;
  }
  if (!g_registered && g_ctrl_map) {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (h && real_dlsym) {
      fn_reg_t reg = (fn_reg_t)real_dlsym(h, "cuMemHostRegister_v2");
      fn_gdp_t gdp = (fn_gdp_t)real_dlsym(h, "cuMemHostGetDevicePointer_v2");
      if (reg && gdp) {
        // PORTABLE: mapped in every context (the patched SASS of a cubin loaded later on another device uses
        // the same address; with UVA the device pointer of mapped host memory is the same in all contexts)
        int rc = reg(g_ctrl_map, MAP_SZ, 1u /* CU_MEMHOSTREGISTER_PORTABLE */ | 2u /* CU_MEMHOSTREGISTER_DEVICEMAP */);
        uint64_t dp = 0;
        if (rc == 0 && gdp(&dp, g_ctrl_map, 0) == 0 && dp != 0) {
          g_ctrl_dp = dp;
          g_registered = 1;
          if (!nvjet_is_quiet()) {
            fprintf(stderr, "[nvjet_yield] mapped & registered ctrl VA host=%p dev=%#llx\n",
                    g_ctrl_map, (unsigned long long)dp);
          }
        } else {
          fprintf(stderr, "[nvjet_yield] register rc=%d dp=%#llx\n", rc, (unsigned long long)dp);
        }
      }
      if (!g_qmd_cb_init) {
        fn_get_tbl_t gt = (fn_get_tbl_t)real_dlsym(h, "cuGetExportTable");
        uintptr_t* tbl = NULL;
        if (gt && gt((const void**)&tbl, &kCbId) == 0 && tbl) {
          int (*sub)(uint32_t*, void (*)(void*, int, int, const void*), void*) = (void*)tbl[3];
          int (*en)(uint32_t, uint32_t, int, int) = (void*)tbl[6];
          uint32_t cid = 0;
          if (sub(&cid, qmd_cb, NULL) == 0) {
            en(1, cid, 0xb, 1);
            en(1, cid, 0xb, 2);
            g_qmd_cb_init = 1;
          }
        }
      }
    }
  }
}
#endif

static uint64_t set_ctrl(uint64_t hi, int stall, int yld, int wb, int rb, int wait) {
  uint64_t c = ((uint64_t)(stall & 0xF)) | ((uint64_t)(yld & 1) << 4) |
               ((uint64_t)(wb & 7) << 5) | ((uint64_t)(rb & 7) << 8) |
               ((uint64_t)(wait & 0x3F) << 11);
  return (hi & ((1ULL << 41) - 1)) | (c << 41);
}

static void enc_bra_w(uint64_t* lo, uint64_t* hi, int64_t pc, int64_t target, int pred, int stall, int yld, int wait) {
  int64_t off = (target - (pc + 16)) >> 2;
  uint64_t lo_byte = (uint64_t)(off & 0xFF);
  uint64_t hi_bits = (uint64_t)((off >> 8) & 0x3FFFFFFF);
  *lo = 0x947ULL | ((uint64_t)(pred & 0xF) << 12) | (lo_byte << 16) | (hi_bits << 34);
  uint64_t sign_ext = off < 0 ? 0x3FFFFULL : 0ULL;
  *hi = set_ctrl(0x3800000ULL | sign_ext, stall, yld, 7, 7, wait);
}

static void enc_bra(uint64_t* lo, uint64_t* hi, int64_t pc, int64_t target, int pred, int stall, int yld) {
  enc_bra_w(lo, hi, pc, target, pred, stall, yld, 0);
}

static void enc_imad_mov(uint64_t* lo, uint64_t* hi, int rd, uint32_t imm, int stall) {
  *lo = 0x00000000ff007424ULL | ((uint64_t)(rd & 0xFF) << 16) | ((uint64_t)imm << 32);
  *hi = set_ctrl(0x00000000078e00ffULL, stall, 1, 7, 7, 0);
}

static void enc_imad_wide(uint64_t* lo, uint64_t* hi, int rd, int ra, uint32_t scale, int rc, int stall, int wait) {
  *lo = 0x0000000000007825ULL | ((uint64_t)(rd & 0xFF) << 16) | ((uint64_t)(ra & 0xFF) << 24) |
        ((uint64_t)scale << 32);
  *hi = set_ctrl(0x00000000078e0000ULL | (uint64_t)(rc & 0xFF), stall, 0, 7, 7, wait);
}

static void enc_uldc(uint64_t* lo, uint64_t* hi, int urd, uint32_t byte_off, int pred, int stall) {
  *lo = 0x0000000000000ab9ULL | ((uint64_t)(pred & 0xF) << 12) | ((uint64_t)(urd & 0x3F) << 16) |
        ((uint64_t)(byte_off & 0xFFFF) << 38);
  *hi = set_ctrl(0x800ULL, stall, 1, 7, 7, 0);
}

static void enc_uisetp_eq_imm(uint64_t* lo, uint64_t* hi, int upd, int ura, uint32_t imm, int stall) {
  *lo = 0x000000000000788cULL | ((uint64_t)(ura & 0x3F) << 24) | ((uint64_t)imm << 32);
  *hi = set_ctrl(0x0bf02270ULL | ((uint64_t)(upd & 7) << 17), stall, 0, 7, 7, 0);
}

static void enc_uiadd3_reg(uint64_t* lo, uint64_t* hi, int urd, int ura, int urb, int pred, int stall) {
  *lo = 0x0000000000000290ULL | ((uint64_t)(pred & 0xF) << 12) | ((uint64_t)(urd & 0x3F) << 16) |
        ((uint64_t)(ura & 0x3F) << 24) | ((uint64_t)(urb & 0x3F) << 32);
  *hi = set_ctrl(0x0fffe03fULL, stall, 1, 7, 7, 0);
}

static void enc_exit(uint64_t* lo, uint64_t* hi, int pred) {
  *lo = 0x000000000000094dULL | ((uint64_t)(pred & 0xF) << 12);
  *hi = set_ctrl(0x3800000ULL, 5, 0, 7, 7, 0);
}

typedef struct {
  uint32_t p_type, p_flags;
  uint64_t p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align;
} Elf64Phdr;

typedef struct {
  uint32_t sh_name, sh_type;
  uint64_t sh_flags, sh_addr, sh_offset, sh_size;
  uint32_t sh_link, sh_info;
  uint64_t sh_addralign, sh_entsize;
} Elf64Shdr;

// Audit #7: verify that UP1 is unconditionally written by UISETP within the next 3 insns
// after site_pc (proving UP1 is dead at site_pc without needing external CFG tools).
static int check_up1_dead_after(const unsigned char* text, uint64_t t_size, int64_t site_pc) {
  for (int step = 1; step <= 3; step++) {
    uint64_t pc = (uint64_t)(site_pc + step * 16);
    if (pc + 16 > t_size) break;
    uint64_t lo = *(const uint64_t*)(text + pc);
    uint64_t hi = *(const uint64_t*)(text + pc + 8);
    uint32_t op = (uint32_t)(lo & 0xFFFULL);
    int pred = (int)((lo >> 12) & 0xFULL);
    if (pred == 1 || pred == 9) return 0;  // reads UP1 before writing it!
    if ((op == 0x28c || op == 0x88c) && pred == 7 && (((hi >> 17) & 7ULL) == 1ULL)) {
      return 1;  // unconditional UISETP writing UP1!
    }
  }
  return 0;
}

static int is_uniform_dst_op(uint32_t op) {
  uint32_t lo8 = op & 0xFFu;
  switch (lo8) {
    case 0x82: // UMOV
    case 0x87: // USEL
    case 0x88: // UFLO / UPOPC
    case 0x89: // UBREV
    case 0x8a: // ULEA / USHL
    case 0x90: // UIADD3
    case 0x91: // ULEA
    case 0x92: // ULOP3
    case 0x93: // ULEA
    case 0x95: // USHF
    case 0x96: // UPRMT
    case 0x97: // UIADD3.64
    case 0x99: // USHF
    case 0xa4: // UIMAD
    case 0xa5: // UIMAD.WIDE
    case 0xb9: // ULDC / ULDC.64
    case 0xbb: // ULDC.U8
    case 0xc3: // S2UR
    case 0xca: // R2UR
    case 0xcd: // VOTEU
      return 1;
    default:
      return 0;
  }
}

static void* patch_nvjet_buf(const void* code, uint64_t ctrl_va, size_t* out_size, int* out_meta_idx) {
  if (out_meta_idx) *out_meta_idx = -1;
  if (!code || !ctrl_va) return NULL;
  const unsigned char* b = (const unsigned char*)code;
  if (!(b[0] == 0x7f && b[1] == 'E' && b[2] == 'L' && b[3] == 'F')) return NULL;
  uint64_t phoff = *(const uint64_t*)(b + 0x20);
  uint64_t shoff = *(const uint64_t*)(b + 0x28);
  uint16_t phent = *(const uint16_t*)(b + 0x36);
  uint16_t phnum = *(const uint16_t*)(b + 0x38);
  uint16_t shent = *(const uint16_t*)(b + 0x3A);
  uint16_t shnum = *(const uint16_t*)(b + 0x3C);
  uint16_t shstr = *(const uint16_t*)(b + 0x3E);
  if (shent != sizeof(Elf64Shdr) || shnum == 0 || shstr >= shnum) return NULL;

  const Elf64Shdr* sh = (const Elf64Shdr*)(b + shoff);
  size_t total_sz = shoff + (size_t)shent * shnum;
  if (phnum > 0 && phoff + (size_t)phent * phnum > total_sz)
    total_sz = phoff + (size_t)phent * phnum;
  for (uint16_t i = 0; i < shnum; i++) {
    if (sh[i].sh_type != 8 && sh[i].sh_offset + sh[i].sh_size > total_sz)
      total_sz = sh[i].sh_offset + sh[i].sh_size;
  }

  const char* strtab = (const char*)(b + sh[shstr].sh_offset);
  int text_idx = -1, symtab_idx = -1;
  for (uint16_t i = 0; i < shnum; i++) {
    const char* nm = strtab + sh[i].sh_name;
    if (strncmp(nm, ".text.nvjet", 11) == 0) text_idx = i;
    else if (strcmp(nm, ".symtab") == 0) symtab_idx = i;
  }
  if (text_idx < 0) return NULL;

  uint64_t t_off = sh[text_idx].sh_offset;
  uint64_t t_size = sh[text_idx].sh_size;
  if (t_size < 0x100) return NULL;

  const unsigned char* text = b + t_off;
  int64_t pc_sched = -1, t0_pc[2] = {-1, -1}, bnd_pc[2] = {-1, -1}, exit_pc = -1;
  int n_sched = 0, n_t0 = 0, n_bnd = 0, n_exit_any = 0, n_exit_uncond = 0;
  int bnd_urd[2] = {0, 0};
  uint64_t orig_sched_lo = 0, orig_sched_hi = 0;
  uint64_t orig_t0_lo[2] = {0, 0}, orig_t0_hi[2] = {0, 0};
  int ur56_57_used = 0;
  uint32_t max_c0_off = 0;

  for (uint64_t pc = 0; pc < t_size; pc += 16) {
    uint64_t lo = *(const uint64_t*)(text + pc);
    uint64_t hi = *(const uint64_t*)(text + pc + 8);
    uint32_t op = (uint32_t)(lo & 0xFFFULL);

    // Count ALL EXIT instructions (predicated or unpredicated)
    if (op == 0x94d) {
      n_exit_any++;
      if (lo == 0x000000000000794dULL) {
        if (n_exit_uncond == 0) exit_pc = (int64_t)pc;
        n_exit_uncond++;
      }
    }
    // Check if UR56/UR57 (or a 64-bit pair starting at UR55) is ever written by any uniform op
    if (is_uniform_dst_op(op)) {
      int urd = (int)((lo >> 16) & 0x3F);
      if (urd >= 55 && urd <= 57) ur56_57_used = 1;
    }
    // Track max static c[0x0][off] accessed by ULDC / ULDC.U8 / LDC (bank 0 -> bits 58:54 == 0).
    // Note: indexed ULDC.U8 (e.g. c[0x0][0x240 + UR5]) only records the base offset here;
    // in all audited nvjet cubins its index stays < 0x100 (max 0x33f << sib_off).
    if ((op == 0xab9 || op == 0xabb || op == 0xb82) && (((lo >> 54) & 0x1FULL) == 0)) {
      uint32_t coff = (uint32_t)((lo >> 38) & 0xFFFFULL);
      if (coff > max_c0_off) max_c0_off = coff;
    }

    if (pc >= 16 && lo == 0x0000900005057abbULL &&
        *(const uint64_t*)(text + pc - 16) == 0x00000000000579c3ULL) {
      if (n_t0 < 2) {
        t0_pc[n_t0] = (int64_t)pc;
        orig_t0_lo[n_t0] = lo;
        orig_t0_hi[n_t0] = hi;
      }
      n_t0++;
    }
    if (pc + 16 < t_size && (lo & 0xFFFFFFFFFFC0FFFFULL) == (0x7ab9ULL | (0x210ULL << 38))) {
      int urd = (int)((lo >> 16) & 0x3F);
      uint64_t lo_n = *(const uint64_t*)(text + pc + 16);
      if (lo_n == (0x000000000500728cULL | ((uint64_t)urd << 32))) {
        if (n_bnd < 2) {
          bnd_pc[n_bnd] = (int64_t)pc;
          bnd_urd[n_bnd] = urd;
        }
        n_bnd++;
      }
    }
    if (pc + 0x70 < t_size) {
      uint64_t lo1 = *(const uint64_t*)(text + pc + 0x10);
      uint64_t lo3 = *(const uint64_t*)(text + pc + 0x30);
      uint64_t lo7 = *(const uint64_t*)(text + pc + 0x70);
      if (lo == 0x0000001f02ff7812ULL && lo1 == 0x0000000100037802ULL &&
          lo3 == 0x00000003060383a8ULL && lo7 == 0x0000000500037c02ULL) {
        pc_sched = (int64_t)pc;
        orig_sched_lo = lo;
        orig_sched_hi = hi;
        n_sched++;
      }
    }
  }
  if (n_sched != 1) return NULL;

  // Audit #7 automatic safety assertions before enabling do_grow = 1
  const char* disable_reason = NULL;
  int do_grow = 1;
  int64_t sbase_pc = pc_sched - 0x60;
  uint64_t orig_sbase_lo = 0, orig_sbase_hi = 0;
  int ur_stride = 0;
  uint32_t counter_off = 0x840;
  uint32_t sib_off = 0x8e0;

  if (getenv("NVJET_GROW_DISABLE")) { do_grow = 0; disable_reason = "env"; }
  else if (n_t0 != 2 || n_bnd != 2) { do_grow = 0; disable_reason = "site_count"; }
  else if (n_exit_any != 1 || n_exit_uncond != 1) { do_grow = 0; disable_reason = "multi_exit"; }
  else if (ur56_57_used) { do_grow = 0; disable_reason = "ur56_57_used"; }
  else if (pc_sched < 0xc0) { do_grow = 0; disable_reason = "short_sched"; }

  if (do_grow) {
    orig_sbase_lo = *(const uint64_t*)(text + sbase_pc);
    orig_sbase_hi = *(const uint64_t*)(text + sbase_pc + 8);
    int ra = (int)((orig_sbase_lo >> 24) & 0x3F);
    int rb = (int)((orig_sbase_lo >> 32) & 0x3F);
    if ((orig_sbase_lo & 0xFFFFULL) == 0x7290ULL && ra == rb) {
      ur_stride = ra;
    } else {
      do_grow = 0; disable_reason = "sbase_mismatch";
    }
    uint64_t ctr_lo = *(const uint64_t*)(text + pc_sched - 0xc0);
    if ((ctr_lo & 0xFFFFULL) == 0x7b82ULL) {
      counter_off = (uint32_t)((ctr_lo >> 38) & 0xFFFFULL);
      sib_off = counter_off + 0xa0;
    } else {
      do_grow = 0; disable_reason = "counter_off_mismatch";
    }
  }
  if (do_grow && max_c0_off >= sib_off) { do_grow = 0; disable_reason = "sib_off_overlap"; }
  if (do_grow && (!check_up1_dead_after(text, t_size, t0_pc[0]) ||
                  !check_up1_dead_after(text, t_size, t0_pc[1]) ||
                  !check_up1_dead_after(text, t_size, bnd_pc[0]) ||
                  !check_up1_dead_after(text, t_size, bnd_pc[1]) ||
                  !check_up1_dead_after(text, t_size, sbase_pc))) {
    do_grow = 0; disable_reason = "up1_not_provably_dead";
  }

  // Record per-kernel metadata keyed by func_name (exact binding to QMD PROGRAM_ADDRESS on first launch)
  const char* text_name = strtab + sh[text_idx].sh_name;
  const char* func_name = (strncmp(text_name, ".text.", 6) == 0) ? (text_name + 6) : text_name;
  pthread_mutex_lock(&g_meta_mu);
  int midx = lookup_meta_by_func_name_locked(func_name);
  if (midx < 0 && g_n_kernels < MAX_KERNELS) {
    midx = g_n_kernels++;
    memset(&g_kernels[midx], 0, sizeof(g_kernels[midx]));
    snprintf(g_kernels[midx].name, sizeof(g_kernels[midx].name), "%s", text_name);
    snprintf(g_kernels[midx].func_name, sizeof(g_kernels[midx].func_name), "%s", func_name);
  }
  if (midx >= 0) {
    g_kernels[midx].counter_off = counter_off;
    g_kernels[midx].sib_off = sib_off;
    g_kernels[midx].min_cb0_sz = sib_off + 16;
    g_kernels[midx].do_grow = do_grow;
  }
  pthread_mutex_unlock(&g_meta_mu);
  if (out_meta_idx) *out_meta_idx = midx;

  const uint64_t add = do_grow ? 0x700ULL : 0x200ULL;
  unsigned char* out = (unsigned char*)malloc(total_sz + add);
  if (!out) return NULL;
  uint64_t ins_pos = t_off + t_size;
  memcpy(out, b, ins_pos);
  memcpy(out + ins_pos + add, b + ins_pos, total_sz - ins_pos);

  const int n_insns = (int)(add / 16);
  uint64_t* d = (uint64_t*)(out + ins_pos);
  for (int i = 0; i < n_insns; i++) {
    d[2 * i] = 0x0000000000007918ULL;
    d[2 * i + 1] = set_ctrl(0, 1, 1, 7, 7, 0);
  }

  const int64_t base = (int64_t)t_size;
  const uint64_t log_va = ctrl_va + 0x1000ULL;
  const uint64_t act_va = ctrl_va + 0x2000ULL;
  const uint64_t tmo_va = ctrl_va + 0x2010ULL;
  const uint64_t started_va = ctrl_va + 0x2100ULL;

  // ---- Block 0 (+0x000..+0x200): Per-launch QMD-filtered Shrink + SM0 started_qmd proof (32 insns, SB3) ----
  {
    const int sb = 3, sb_mask = 1 << sb;
    int64_t bcast_pc = pc_sched + 0x70;
    int64_t yield_pc = base + 0xd0;
    int64_t started_pc = base + 0x140;
    d[0] = orig_sched_lo; d[1] = orig_sched_hi;
    d[2] = 0x0000000000087919ULL; d[3] = set_ctrl(0x4300ULL, 2, 1, sb, 7, 0);
    enc_imad_mov(&d[4], &d[5], 10, (uint32_t)ctrl_va, 2);
    enc_imad_mov(&d[6], &d[7], 11, (uint32_t)(ctrl_va >> 32), 5);
    enc_imad_wide(&d[8], &d[9], 10, 8, 8, 10, 6, sb_mask);
    d[10] = 0x0000003f0a0a7981ULL; d[11] = set_ctrl(0x0c1efb00ULL, 4, 1, sb, 7, 0);
    d[12] = 0x0000000000387ab9ULL | (0x38ULL << 38); d[13] = set_ctrl(0xa00ULL, 4, 1, 7, 7, 0);
    d[14] = (56ULL << 32) | (10ULL << 24) | 0x7c0cULL; d[15] = set_ctrl(0x0bf25070ULL, 4, 0, 7, 7, sb_mask);
    d[16] = (57ULL << 32) | (11ULL << 24) | 0x7c0cULL; d[17] = set_ctrl(0x0bf25310ULL, 4, 0, 7, 7, 0);
    d[18] = (1ULL << 32) | (10ULL << 24) | 0x780cULL; d[19] = set_ctrl(0x03f45070ULL, 4, 0, 7, 7, 0);
    d[20] = (0xFFULL << 32) | (11ULL << 24) | 0x720cULL; d[21] = set_ctrl(0x03f45320ULL, 14, 0, 7, 7, 0);
    enc_bra(&d[22], &d[23], base + 0xb0, yield_pc, 9, 5, 0);
    enc_bra(&d[24], &d[25], base + 0xc0, started_pc, 2, 5, 0);
    d[26] = 0x00000000000c7805ULL; d[27] = set_ctrl(0x00015200ULL, 4, 1, 7, 7, 0);
    enc_imad_mov(&d[28], &d[29], 10, (uint32_t)log_va, 2);
    enc_imad_mov(&d[30], &d[31], 11, (uint32_t)(log_va >> 32), 5);
    enc_imad_wide(&d[32], &d[33], 10, 8, 8, 10, 6, 0);
    d[34] = 0x0000000c0a008986ULL; d[35] = set_ctrl(0x0c115b3fULL, 4, 1, 7, 7, 0);
    enc_uldc(&d[36], &d[37], 5, 0x214, 7, 6);
    enc_bra(&d[38], &d[39], base + 0x130, bcast_pc, 7, 5, 0);

    // +0x140..+0x1f0 (started_pc): SM 0 lane 0 stamps started_qmd[(qmd_va >> 11) & 0xFF] = qmd_va
    // Proves on-device that this launch has started executing and CB0/TMA descriptors are committed.
    // +0x140: ISETP.NE.AND P1, PT, R8, RZ, PT (P1 = (smid != 0), stall=14)
    d[40] = 0x000000ff0800720cULL; d[41] = set_ctrl(0x03f25270ULL, 14, 0, 7, 7, 0);
    // +0x150: @P1 BRA pc_sched + 0x10 (SMs != 0 return immediately)
    enc_bra(&d[42], &d[43], base + 0x150, pc_sched + 0x10, 1, 5, 0);
    // +0x160: @P0 BRA pc_sched + 0x10 (lanes != 0 on SM 0 return immediately)
    enc_bra(&d[44], &d[45], base + 0x160, pc_sched + 0x10, 0, 5, 0);
    // +0x170: MOV R12, UR56 (qmd_va_lo)
    d[46] = (56ULL << 32) | (12ULL << 16) | 0x7c02ULL; d[47] = set_ctrl(0x08000f00ULL, 2, 1, 7, 7, 0);
    // +0x180: MOV R13, UR57 (qmd_va_hi)
    d[48] = (57ULL << 32) | (13ULL << 16) | 0x7c02ULL; d[49] = set_ctrl(0x08000f00ULL, 5, 1, 7, 7, 0);
    // +0x190: SHF.R.U32.HI R8, RZ, 0xb, R12 (R8 = qmd_va_lo >> 11)
    d[50] = 0x0000000bff087819ULL; d[51] = set_ctrl(0x0001160cULL, 5, 1, 7, 7, 0);
    // +0x1a0: LOP3.LUT R8, R8, 0xff, RZ, 0xc0, !PT (R8 = (qmd_va >> 11) & 0xFF)
    d[52] = 0x000000ff08087812ULL; d[53] = set_ctrl(0x078ec0ffULL, 5, 1, 7, 7, 0);
    // +0x1b0/+0x1c0: R10:R11 = started_va (ctrl_va + 0x2100)
    enc_imad_mov(&d[54], &d[55], 10, (uint32_t)started_va, 2);
    enc_imad_mov(&d[56], &d[57], 11, (uint32_t)(started_va >> 32), 5);
    // +0x1d0: IMAD.WIDE.U32 R10, R8, 0x8, R10
    enc_imad_wide(&d[58], &d[59], 10, 8, 8, 10, 6, 0);
    // +0x1e0: STG.E.64.STRONG.SYS desc[URZ][R10.64], R12
    d[60] = 0x0000000c0a007986ULL; d[61] = set_ctrl(0x0c115b3fULL, 4, 1, 7, 7, 0);
    // +0x1f0: BRA pc_sched + 0x10
    enc_bra(&d[62], &d[63], base + 0x1f0, pc_sched + 0x10, 7, 5, 0);

    uint64_t blo, bhi;
    enc_bra(&blo, &bhi, pc_sched, base + 0x00, 7, 5, 0);
    memcpy(out + t_off + pc_sched, &blo, 8);
    memcpy(out + t_off + pc_sched + 8, &bhi, 8);
  }

  if (do_grow) {
    // ---- Blocks 1 & 2 (+0x200, +0x260): Tile-0 detours (6 insns each) ----
    for (int k = 0; k < 2; k++) {
      int off = 0x200 + k * 0x60, idx = off / 16;
      int orig_wait = (int)((orig_t0_hi[k] >> 52) & 0x3F);
      enc_uldc(&d[2 * (idx + 0)], &d[2 * (idx + 0) + 1], 56, sib_off + 0, 7, 4);
      enc_uisetp_eq_imm(&d[2 * (idx + 1)], &d[2 * (idx + 1) + 1], 1, 56, SIB_MAGIC, 12);
      enc_uldc(&d[2 * (idx + 2)], &d[2 * (idx + 2) + 1], 57, sib_off + 4, 1, 4);
      d[2 * (idx + 3)] = (orig_t0_lo[k] & ~(0xFULL << 12)) | (9ULL << 12);
      d[2 * (idx + 3) + 1] = set_ctrl(orig_t0_hi[k], 4, 1, 7, 7, 0);
      enc_uiadd3_reg(&d[2 * (idx + 4)], &d[2 * (idx + 4) + 1], 5, 5, 57, 1, 4);
      enc_bra(&d[2 * (idx + 5)], &d[2 * (idx + 5) + 1], base + off + 0x50, t0_pc[k] + 0x10, 7, 5, 0);
      uint64_t blo, bhi;
      enc_bra_w(&blo, &bhi, t0_pc[k], base + off, 7, 5, 0, orig_wait);
      memcpy(out + t_off + t0_pc[k], &blo, 8);
      memcpy(out + t_off + t0_pc[k] + 8, &bhi, 8);
    }

    // ---- Blocks 3 & 4 (+0x2c0, +0x310): Tile-0 bounds check detours (5 insns each) ----
    for (int k = 0; k < 2; k++) {
      int off = 0x2c0 + k * 0x50, idx = off / 16;
      enc_uldc(&d[2 * (idx + 0)], &d[2 * (idx + 0) + 1], 56, sib_off + 0, 7, 4);
      enc_uisetp_eq_imm(&d[2 * (idx + 1)], &d[2 * (idx + 1) + 1], 1, 56, SIB_MAGIC, 12);
      enc_uldc(&d[2 * (idx + 2)], &d[2 * (idx + 2) + 1], bnd_urd[k], 0x210, 9, 4);
      enc_uldc(&d[2 * (idx + 3)], &d[2 * (idx + 3) + 1], bnd_urd[k], 0x214, 1, 4);
      enc_bra(&d[2 * (idx + 4)], &d[2 * (idx + 4) + 1], base + off + 0x40, bnd_pc[k] + 0x10, 7, 5, 0);
      uint64_t blo, bhi;
      enc_bra(&blo, &bhi, bnd_pc[k], base + off, 7, 5, 0);
      memcpy(out + t_off + bnd_pc[k], &blo, 8);
      memcpy(out + t_off + bnd_pc[k] + 8, &bhi, 8);
    }

    // ---- Block 5 (+0x360): Scheduler dynamic base detour (5 insns) ----
    {
      int off = 0x360, idx = off / 16;
      enc_uldc(&d[2 * (idx + 0)], &d[2 * (idx + 0) + 1], 56, sib_off + 0, 7, 4);
      enc_uisetp_eq_imm(&d[2 * (idx + 1)], &d[2 * (idx + 1) + 1], 1, 56, SIB_MAGIC, 12);
      enc_uldc(&d[2 * (idx + 2)], &d[2 * (idx + 2) + 1], ur_stride, sib_off + 8, 1, 4);
      d[2 * (idx + 3)] = orig_sbase_lo;
      d[2 * (idx + 3) + 1] = orig_sbase_hi;
      enc_bra(&d[2 * (idx + 4)], &d[2 * (idx + 4) + 1], base + off + 0x40, sbase_pc + 0x10, 7, 5, 0);
      uint64_t blo, bhi;
      enc_bra(&blo, &bhi, sbase_pc, base + off, 7, 5, 0);
      memcpy(out + t_off + sbase_pc, &blo, 8);
      memcpy(out + t_off + sbase_pc + 8, &bhi, 8);
    }

    // ---- Block 6 (+0x3c0..+0x650): Single EXIT guard with MEMBAR.SC.GPU + 50 ms GPU timeout ----
    {
      const int sb = 4, sb_mask = 1 << sb;
      int idx = 0x3c0 / 16;
      int64_t orig_exit_pc = base + 0x4a0;
      int64_t wait_loop_pc = base + 0x550;
      int64_t timeout_pc   = base + 0x5e0;

      // +0x3c0: LDC R10, c[0x0][sib_off] (wb=SB4)
      d[2 * (idx + 0)] = 0x00000000ff0a7b82ULL | ((uint64_t)sib_off << 38);
      d[2 * (idx + 0) + 1] = set_ctrl(0x800ULL, 2, 1, sb, 7, 0);
      // +0x3d0: ISETP.EQ.AND P1, PT, R10, SIB_MAGIC, PT (wait SB4, stall=14)
      d[2 * (idx + 1)] = 0x000000000a00780cULL | ((uint64_t)SIB_MAGIC << 32);
      d[2 * (idx + 1) + 1] = set_ctrl(0x03f22270ULL, 14, 0, 7, 7, sb_mask);
      // +0x3e0: @!P1 BRA orig_exit_pc
      enc_bra(&d[2 * (idx + 2)], &d[2 * (idx + 2) + 1], base + 0x3e0, orig_exit_pc, 9, 5, 0);

      // Sibling exit (+0x3f0..+0x490): DEPBAR.LE -> FENCE.VIEW.ASYNC.G -> MEMBAR.SC.GPU -> REDG -1
      // +0x3f0: DEPBAR.LE SB0, 0x0
      d[2 * (idx + 3)] = 0x000080000000791aULL; d[2 * (idx + 3) + 1] = 0x000fc80000000000ULL;
      // +0x400: FENCE.VIEW.ASYNC.G (wb=SB4)
      d[2 * (idx + 4)] = 0x00000000000073c6ULL; d[2 * (idx + 4) + 1] = set_ctrl(0x100ULL, 4, 1, sb, 7, 0);
      // +0x410: MEMBAR.SC.GPU (wait SB4 -> guarantees TMA stores visible across GPU before REDG!)
      d[2 * (idx + 5)] = 0x0000000000007992ULL; d[2 * (idx + 5) + 1] = set_ctrl(0x2000ULL, 6, 0, 7, 7, sb_mask);
      // +0x420: S2R R8, SR_LANEID (wb=SB4)
      d[2 * (idx + 6)] = 0x0000000000087919ULL; d[2 * (idx + 6) + 1] = set_ctrl(0x0ULL, 2, 1, sb, 7, 0);
      // +0x430: ISETP.NE.AND P0, PT, R8, RZ, PT (wait SB4, stall=14)
      d[2 * (idx + 7)] = 0x000000ff0800720cULL; d[2 * (idx + 7) + 1] = set_ctrl(0x03f05270ULL, 14, 0, 7, 7, sb_mask);
      // +0x440: @P0 EXIT (lanes 1..31 exit)
      enc_exit(&d[2 * (idx + 8)], &d[2 * (idx + 8) + 1], 0);
      // +0x450/+0x460: R10:R11 = act_va
      enc_imad_mov(&d[2 * (idx + 9)], &d[2 * (idx + 9) + 1], 10, (uint32_t)act_va, 2);
      enc_imad_mov(&d[2 * (idx + 10)], &d[2 * (idx + 10) + 1], 11, (uint32_t)(act_va >> 32), 5);
      // +0x470: R12 = -1
      enc_imad_mov(&d[2 * (idx + 11)], &d[2 * (idx + 11) + 1], 12, 0xFFFFFFFFu, 5);
      // +0x480: REDG.E.ADD.S32.STRONG.SYS desc[URZ][R10.64], R12
      d[2 * (idx + 12)] = 0x0000000c0a00798eULL; d[2 * (idx + 12) + 1] = set_ctrl(0x0c1143bfULL, 4, 1, 7, 7, 0);
      // +0x490: EXIT
      enc_exit(&d[2 * (idx + 13)], &d[2 * (idx + 13) + 1], 7);

      // Original exit (+0x4a0..+0x610): only SM 0 waits, with 50 ms GPU globaltimer timeout!
      // +0x4a0: S2R R8, SR_VIRTUALSMID (wb=SB4)
      d[2 * (idx + 14)] = 0x0000000000087919ULL; d[2 * (idx + 14) + 1] = set_ctrl(0x4300ULL, 2, 1, sb, 7, 0);
      // +0x4b0: ISETP.NE.AND P0, PT, R8, RZ, PT (wait SB4, stall=14)
      d[2 * (idx + 15)] = 0x000000ff0800720cULL; d[2 * (idx + 15) + 1] = set_ctrl(0x03f05270ULL, 14, 0, 7, 7, sb_mask);
      // +0x4c0: @P0 EXIT (all SMs != 0 exit immediately!)
      enc_exit(&d[2 * (idx + 16)], &d[2 * (idx + 16) + 1], 0);
      // +0x4d0/+0x4e0: R10:R11 = ctrl_va (check ctrl[0] == 0)
      enc_imad_mov(&d[2 * (idx + 17)], &d[2 * (idx + 17) + 1], 10, (uint32_t)ctrl_va, 2);
      enc_imad_mov(&d[2 * (idx + 18)], &d[2 * (idx + 18) + 1], 11, (uint32_t)(ctrl_va >> 32), 5);
      // +0x4f0: LDG.E.STRONG.GPU R9, desc[URZ][R10.64] (wb=SB4)
      d[2 * (idx + 19)] = 0x0000003f0a097981ULL; d[2 * (idx + 19) + 1] = set_ctrl(0x0c1ef900ULL, 4, 1, sb, 7, 0);
      // +0x500: ISETP.NE.AND P0, PT, R9, RZ, PT (wait SB4, stall=14)
      d[2 * (idx + 20)] = 0x000000ff0900720cULL; d[2 * (idx + 20) + 1] = set_ctrl(0x03f05270ULL, 14, 0, 7, 7, sb_mask);
      // +0x510: @P0 EXIT (if SM 0 itself revoked, exit immediately!)
      enc_exit(&d[2 * (idx + 21)], &d[2 * (idx + 21) + 1], 0);
      // +0x520: CS2R.32 R12, SR_GLOBALTIMERLO (capture t0_ns; stall=6 >= ptxas 5)
      d[2 * (idx + 22)] = 0x00000000000c7805ULL; d[2 * (idx + 22) + 1] = set_ctrl(0x00005200ULL, 6, 1, 7, 7, 0);
      // +0x530/+0x540: R10:R11 = act_va
      enc_imad_mov(&d[2 * (idx + 23)], &d[2 * (idx + 23) + 1], 10, (uint32_t)act_va, 2);
      enc_imad_mov(&d[2 * (idx + 24)], &d[2 * (idx + 24) + 1], 11, (uint32_t)(act_va >> 32), 5);

      // +0x550 (wait_loop_pc): LDG.E.STRONG.SYS R9, desc[URZ][R10.64] (wb=SB4)
      d[2 * (idx + 25)] = 0x0000003f0a097981ULL; d[2 * (idx + 25) + 1] = set_ctrl(0x0c1f5900ULL, 4, 1, sb, 7, 0);
      // +0x560: ISETP.GE.AND P0, PT, R9, 0x1, PT (wait SB4, stall=14)
      d[2 * (idx + 26)] = 0x000000010900780cULL; d[2 * (idx + 26) + 1] = set_ctrl(0x03f06270ULL, 14, 0, 7, 7, sb_mask);
      // +0x570: @!P0 EXIT (active_sib_warps <= 0 -> normal exit!)
      enc_exit(&d[2 * (idx + 27)], &d[2 * (idx + 27) + 1], 8);
      // +0x580: CS2R.32 R13, SR_GLOBALTIMERLO (pure GPR; stall=6 >= ptxas 5 so R13 is ready!)
      d[2 * (idx + 28)] = 0x00000000000d7805ULL; d[2 * (idx + 28) + 1] = set_ctrl(0x00005200ULL, 6, 0, 7, 7, 0);
      // +0x590: IADD3 R14, -R12, R13, RZ (R14 = elapsed_ns; stall=6 >= ptxas 5 before ISETP!)
      d[2 * (idx + 29)] = 0x0000000d0c0e7210ULL; d[2 * (idx + 29) + 1] = set_ctrl(0x07ffe1ffULL, 6, 0, 7, 7, 0);
      // +0x5a0: ISETP.GT.U32.AND P0, PT, R14, 0x2faf07f, PT (stall=14 -> >= 50 ms timeout!)
      d[2 * (idx + 30)] = 0x02faf07f0e00780cULL; d[2 * (idx + 30) + 1] = set_ctrl(0x03f04070ULL, 14, 0, 7, 7, 0);
      // +0x5b0: @P0 BRA timeout_pc
      enc_bra(&d[2 * (idx + 31)], &d[2 * (idx + 31) + 1], base + 0x5b0, timeout_pc, 0, 5, 0);
      // +0x5c0: NANOSLEEP 0x3e8 (1 us)
      d[2 * (idx + 32)] = 0x000003e80000795dULL; d[2 * (idx + 32) + 1] = set_ctrl(0x3800000ULL, 5, 0, 7, 7, 0);
      // +0x5d0: BRA wait_loop_pc
      enc_bra(&d[2 * (idx + 33)], &d[2 * (idx + 33) + 1], base + 0x5d0, wait_loop_pc, 7, 5, 0);

      // +0x5e0 (timeout_pc): log elapsed_ns to timeout_flag (ctrl_va + 0x2010) and EXIT!
      enc_imad_mov(&d[2 * (idx + 34)], &d[2 * (idx + 34) + 1], 10, (uint32_t)tmo_va, 2);
      enc_imad_mov(&d[2 * (idx + 35)], &d[2 * (idx + 35) + 1], 11, (uint32_t)(tmo_va >> 32), 5);
      // +0x600: STG.E.STRONG.SYS desc[URZ][R10.64], R14
      d[2 * (idx + 36)] = 0x0000000e0a007986ULL; d[2 * (idx + 36) + 1] = set_ctrl(0x0c11593fULL, 4, 1, 7, 7, 0);
      // +0x610: EXIT
      enc_exit(&d[2 * (idx + 37)], &d[2 * (idx + 37) + 1], 7);

      uint64_t blo, bhi;
      enc_bra(&blo, &bhi, exit_pc, base + 0x3c0, 7, 5, 0);
      memcpy(out + t_off + exit_pc, &blo, 8);
      memcpy(out + t_off + exit_pc + 8, &bhi, 8);
    }
  }

  // Fix ELF program headers (if present)
  if (phnum > 0 && phent == sizeof(Elf64Phdr)) {
    uint64_t new_phoff = phoff >= ins_pos ? phoff + add : phoff;
    memcpy(out + 0x20, &new_phoff, 8);
    Elf64Phdr* nph = (Elf64Phdr*)(out + new_phoff);
    for (uint16_t i = 0; i < phnum; i++) {
      if (nph[i].p_offset >= ins_pos) {
        nph[i].p_offset += add;
      } else if (nph[i].p_offset <= t_off && nph[i].p_offset + nph[i].p_filesz >= ins_pos) {
        nph[i].p_filesz += add;
        nph[i].p_memsz += add;
      }
    }
  }

  // Fix ELF section headers and e_shoff
  uint64_t new_shoff = shoff >= ins_pos ? shoff + add : shoff;
  memcpy(out + 0x28, &new_shoff, 8);
  Elf64Shdr* nsh = (Elf64Shdr*)(out + new_shoff);
  nsh[text_idx].sh_size += add;
  for (uint16_t i = 0; i < shnum; i++) {
    if ((int)i != text_idx && nsh[i].sh_offset >= ins_pos) nsh[i].sh_offset += add;
  }
  if (symtab_idx >= 0) {
    uint64_t soff = nsh[symtab_idx].sh_offset, ssz = nsh[symtab_idx].sh_size;
    for (uint64_t o = 0; o < ssz; o += 24) {
      unsigned char st_info = out[soff + o + 4];
      uint16_t st_shndx = *(uint16_t*)(out + soff + o + 6);
      if (st_shndx == (uint16_t)text_idx && (st_info & 0xF) == 2) {
        uint64_t* st_size = (uint64_t*)(out + soff + o + 16);
        *st_size += add;
      }
    }
  }
  if (out_size) *out_size = total_sz + add;
  if (!nvjet_is_quiet()) {
    fprintf(stderr, "[nvjet_yield] patched %s sched@%#llx grow=%d%s%s (ctr=%#x sib=%#x max_c0=%#x +%#llx B)\n",
            text_name, (unsigned long long)pc_sched, do_grow,
            disable_reason ? ":" : "", disable_reason ? disable_reason : "",
            counter_off, sib_off, max_c0_off, (unsigned long long)add);
  }
  return out;
}

#ifndef NVJET_TEST_CLI
static void* try_patch_nvjet(const void* code, int* out_meta_idx) {
  ensure_ctrl_map();
  if (!g_registered) return NULL;
  return patch_nvjet_buf(code, g_ctrl_dp, NULL, out_meta_idx);
}

static void bind_lib_handles(void* lib_handle, int meta_idx) {
  if (!lib_handle || meta_idx < 0 || !real_dlsym) return;
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (!h) return;
  fn_lgk_t lgk = r_lgk ? r_lgk : (fn_lgk_t)real_dlsym(h, "cuLibraryGetKernel");
  fn_kgf_t kgf = r_kgf ? r_kgf : (fn_kgf_t)real_dlsym(h, "cuKernelGetFunction");
  fn_ctx_cur_t ctx_cur = (fn_ctx_cur_t)real_dlsym(h, "cuCtxGetCurrent");
  char fn_buf[128];
  pthread_mutex_lock(&g_meta_mu);
  snprintf(fn_buf, sizeof(fn_buf), "%s", g_kernels[meta_idx].func_name);
  pthread_mutex_unlock(&g_meta_mu);
  void* kern = NULL;
  if (lgk && lgk(&kern, lib_handle, fn_buf) == 0 && kern) {
    pthread_mutex_lock(&g_meta_mu);
    register_handle_locked(kern, meta_idx);
    pthread_mutex_unlock(&g_meta_mu);
    void* cur_ctx = NULL;
    if (kgf && ctx_cur && ctx_cur(&cur_ctx) == 0 && cur_ctx) {
      void* fn = NULL;
      if (kgf(&fn, kern) == 0 && fn) {
        pthread_mutex_lock(&g_meta_mu);
        register_handle_locked(fn, meta_idx);
        pthread_mutex_unlock(&g_meta_mu);
      }
    }
  }
}

static void bind_mod_handles(void* mod_handle, int meta_idx) {
  if (!mod_handle || meta_idx < 0 || !real_dlsym) return;
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (!h) return;
  fn_mgf_t mgf = r_mgf ? r_mgf : (fn_mgf_t)real_dlsym(h, "cuModuleGetFunction");
  char fn_buf[128];
  pthread_mutex_lock(&g_meta_mu);
  snprintf(fn_buf, sizeof(fn_buf), "%s", g_kernels[meta_idx].func_name);
  pthread_mutex_unlock(&g_meta_mu);
  void* fn = NULL;
  if (mgf && mgf(&fn, mod_handle, fn_buf) == 0 && fn) {
    pthread_mutex_lock(&g_meta_mu);
    register_handle_locked(fn, meta_idx);
    pthread_mutex_unlock(&g_meta_mu);
  }
}

static int wrap_lld(void* lib, const void* code, void* jo, void** jv, unsigned nj,
                    void* lo, void** lv, unsigned nl) {
  int meta_idx = -1;
  void* patched = getenv("NVJET_YIELD_DISABLE") ? NULL : try_patch_nvjet(code, &meta_idx);
  int rc = r_lld(lib, patched ? patched : code, jo, jv, nj, lo, lv, nl);
  if (patched) free(patched);
  if (rc == 0 && meta_idx >= 0 && lib && *(void**)lib) bind_lib_handles(*(void**)lib, meta_idx);
  return rc;
}

static int wrap_mld(void* mod, const void* code) {
  int meta_idx = -1;
  void* patched = getenv("NVJET_YIELD_DISABLE") ? NULL : try_patch_nvjet(code, &meta_idx);
  int rc = r_mld(mod, patched ? patched : code);
  if (patched) free(patched);
  if (rc == 0 && meta_idx >= 0 && mod && *(void**)mod) bind_mod_handles(*(void**)mod, meta_idx);
  return rc;
}

static int wrap_mldx(void* mod, const void* code, unsigned nopt, void* opts, void** vals) {
  int meta_idx = -1;
  void* patched = getenv("NVJET_YIELD_DISABLE") ? NULL : try_patch_nvjet(code, &meta_idx);
  int rc = r_mldx(mod, patched ? patched : code, nopt, opts, vals);
  if (patched) free(patched);
  if (rc == 0 && meta_idx >= 0 && mod && *(void**)mod) bind_mod_handles(*(void**)mod, meta_idx);
  return rc;
}

static int wrap_lgk(void** pKernel, void* library, const char* name) {
  int rc = r_lgk(pKernel, library, name);
  if (rc == 0 && pKernel && *pKernel && name) {
    pthread_mutex_lock(&g_meta_mu);
    int idx = lookup_meta_by_func_name_locked(name);
    if (idx >= 0) register_handle_locked(*pKernel, idx);
    pthread_mutex_unlock(&g_meta_mu);
  }
  return rc;
}

static int wrap_kgf(void** pFunc, void* kernel) {
  int rc = r_kgf(pFunc, kernel);
  if (rc == 0 && pFunc && *pFunc && kernel) {
    int idx = lookup_handle(kernel);
    if (idx >= 0) {
      pthread_mutex_lock(&g_meta_mu);
      register_handle_locked(*pFunc, idx);
      pthread_mutex_unlock(&g_meta_mu);
    }
  }
  return rc;
}

static int wrap_mgf(void** hfunc, void* hmod, const char* name) {
  int rc = r_mgf(hfunc, hmod, name);
  if (rc == 0 && hfunc && *hfunc && name) {
    pthread_mutex_lock(&g_meta_mu);
    int idx = lookup_meta_by_func_name_locked(name);
    if (idx >= 0) register_handle_locked(*hfunc, idx);
    pthread_mutex_unlock(&g_meta_mu);
  }
  return rc;
}

static int wrap_lk(void* f, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned smem,
                   void* st, void** params, void** extra) {
  int prev = t_launching_meta_idx;
  t_launching_meta_idx = lookup_handle(f);
  int rc = r_lk(f, gx, gy, gz, bx, by, bz, smem, st, params, extra);
  t_launching_meta_idx = prev;
  return rc;
}

static int wrap_lk_ptsz(void* f, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz, unsigned smem,
                        void* st, void** params, void** extra) {
  int prev = t_launching_meta_idx;
  t_launching_meta_idx = lookup_handle(f);
  int rc = r_lk_ptsz(f, gx, gy, gz, bx, by, bz, smem, st, params, extra);
  t_launching_meta_idx = prev;
  return rc;
}

static int wrap_lkx(const void* cfg, void* f, void** params, void** extra) {
  int prev = t_launching_meta_idx;
  t_launching_meta_idx = lookup_handle(f);
  int rc = r_lkx(cfg, f, params, extra);
  t_launching_meta_idx = prev;
  return rc;
}

static int wrap_lkx_ptsz(const void* cfg, void* f, void** params, void** extra) {
  int prev = t_launching_meta_idx;
  t_launching_meta_idx = lookup_handle(f);
  int rc = r_lkx_ptsz(cfg, f, params, extra);
  t_launching_meta_idx = prev;
  return rc;
}

static void maybe_wrap(const char* sym, void** pfn, uint64_t gpa_flags) {
  if (!sym || !pfn || !*pfn) return;
  // CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM == (1ULL << 1)
  int is_ptsz = (gpa_flags & 2ULL) != 0;
  if (strcmp(sym, "cuLibraryLoadData") == 0 && *pfn != (void*)wrap_lld) {
    r_lld = (fn_lld_t)*pfn; *pfn = (void*)wrap_lld;
  } else if (strcmp(sym, "cuModuleLoadData") == 0 && *pfn != (void*)wrap_mld) {
    r_mld = (fn_mld_t)*pfn; *pfn = (void*)wrap_mld;
  } else if (strcmp(sym, "cuModuleLoadDataEx") == 0 && *pfn != (void*)wrap_mldx) {
    r_mldx = (fn_mldx_t)*pfn; *pfn = (void*)wrap_mldx;
  } else if (strcmp(sym, "cuLibraryGetKernel") == 0 && *pfn != (void*)wrap_lgk) {
    r_lgk = (fn_lgk_t)*pfn; *pfn = (void*)wrap_lgk;
  } else if (strcmp(sym, "cuKernelGetFunction") == 0 && *pfn != (void*)wrap_kgf) {
    r_kgf = (fn_kgf_t)*pfn; *pfn = (void*)wrap_kgf;
  } else if (strcmp(sym, "cuModuleGetFunction") == 0 && *pfn != (void*)wrap_mgf) {
    r_mgf = (fn_mgf_t)*pfn; *pfn = (void*)wrap_mgf;
  } else if (strcmp(sym, "cuLaunchKernel_ptsz") == 0 || (strcmp(sym, "cuLaunchKernel") == 0 && is_ptsz)) {
    if (*pfn != (void*)wrap_lk_ptsz) { r_lk_ptsz = (fn_lk_t)*pfn; *pfn = (void*)wrap_lk_ptsz; }
  } else if (strcmp(sym, "cuLaunchKernel") == 0) {
    if (*pfn != (void*)wrap_lk) { r_lk = (fn_lk_t)*pfn; *pfn = (void*)wrap_lk; }
  } else if (strcmp(sym, "cuLaunchKernelEx_ptsz") == 0 || (strcmp(sym, "cuLaunchKernelEx") == 0 && is_ptsz)) {
    if (*pfn != (void*)wrap_lkx_ptsz) { r_lkx_ptsz = (fn_lkx_t)*pfn; *pfn = (void*)wrap_lkx_ptsz; }
  } else if (strcmp(sym, "cuLaunchKernelEx") == 0) {
    if (*pfn != (void*)wrap_lkx) { r_lkx = (fn_lkx_t)*pfn; *pfn = (void*)wrap_lkx; }
  }
}

static int wrap_gpa(const char* s, void** p, int v, uint64_t f) {
  int r = r_gpa(s, p, v, f);
  if (r == 0) maybe_wrap(s, p, f);
  return r;
}

static int wrap_gpa2(const char* s, void** p, int v, uint64_t f, void* st) {
  int r = r_gpa2(s, p, v, f, st);
  if (r == 0) maybe_wrap(s, p, f);
  return r;
}

void* dlsym(void* handle, const char* sym) {
  if (!real_dlsym) real_dlsym = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
  void* res = real_dlsym(handle, sym);
  if (res) {
    if (strcmp(sym, "cuGetProcAddress") == 0 && res != (void*)wrap_gpa) { r_gpa = (fn_gpa_t)res; return (void*)wrap_gpa; }
    if (strcmp(sym, "cuGetProcAddress_v2") == 0 && res != (void*)wrap_gpa2) { r_gpa2 = (fn_gpa2_t)res; return (void*)wrap_gpa2; }
    maybe_wrap(sym, &res, 0);
  }
  return res;
}
#else
int main(int argc, char** argv) {
  if (argc < 3) return 1;
  FILE* f = fopen(argv[1], "rb");
  fseek(f, 0, SEEK_END); size_t sz = ftell(f); rewind(f);
  void* buf = malloc(sz);
  if (fread(buf, 1, sz, f) != sz) { fclose(f); return 3; }
  fclose(f);
  size_t osz = 0;
  void* out = patch_nvjet_buf(buf, 0x747ae18c2000ULL, &osz, NULL);
  if (!out) { fprintf(stderr, "patch failed\n"); return 2; }
  FILE* of = fopen(argv[2], "wb"); fwrite(out, 1, osz, of); fclose(of);
  return 0;
}
#endif

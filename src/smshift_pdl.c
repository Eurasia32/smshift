// smshift_pdl.c - Zero-source Hopper PDL QMD co-residency, anti-pileup,
// dry-run QMD resource profiler, and cuBLASLt Matmul interceptor.
//
// Features (docs/plan-pdl-ssa.md Stage 3, Stage 4, Section 9.1):
//   1. Full 32-bit latch table (w46 ARRIVE_AT_LATCH_ID -> w47 WAIT_ON_LATCH_ID),
//      mutex-protected for concurrent multi-stream & multi-thread launches.
//   2. Cluster-aware grid calculation: total_ctas = gx * gy * gz * cga_w * cga_h * cga_d
//      compared against queried GPU SM count (cuDeviceGetAttribute).
//   3. Strict SM-config vs SHARED_MEMORY_SIZE consistency: C = decode_sm_config_bytes(tgt_cfg),
//      new_smem > C/2 (1-CTA/SM guarantee) && new_smem <= C; skips & counts safely otherwise.
//   4. CUDA Graph reverse-order upload support:
//      (a) Warmup prog_addr cache: every confirmed forward w47->w46 match binds
//          consumer 57-bit PROGRAM_ADDRESS -> predecessor footprint for Graph Replay-1
//          reverse topological uploads.
//      (b) A cold graph's consumer uploaded before its producer is not patched at that
//          upload (its QMD buffer may be reused by then); the cache covers the next one.
//   5. Full 128-bit verified NOP@0x40 -> PREEXIT injection for closed-source cuBLASLt nvjet.
//   6. Dry-run QMD profiler API for Section 9.2 real hardware resource queries.
//   7. Dynamic cublasLtMatmul interposer capturing (A_ptr, B_ptr, shapes, bytes, stream).
//
// Build: gcc -O2 -Wall -Wextra -Werror -Iinclude -fPIC -shared src/smshift_pdl.c -o build/libsmshift_pdl.so -ldl -lpthread
#define _GNU_SOURCE
#include "smshift_pdl.h"

#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct { uint8_t bytes[16]; } CUuuid_t;
static const CUuuid_t kCallbackFuncsId = {{0x2c, 0x8e, 0x0a, 0xd8, 0x07, 0x10, 0xab, 0x4e,
                                           0x90, 0xdd, 0x54, 0x71, 0x9f, 0xe5, 0xf7, 0x4b}};

static void* (*real_dlsym)(void*, const char*) = NULL;
static void init_real_dlsym(void);
typedef int (*fn_lld_t)(void*, const void*, void*, void**, unsigned, void*, void**, unsigned);
typedef int (*fn_mld_t)(void*, const void*);
typedef int (*fn_mldx_t)(void*, const void*, unsigned, void*, void**);
typedef int (*fn_gpa_t)(const char*, void**, int, uint64_t);
typedef int (*fn_gpa2_t)(const char*, void**, int, uint64_t, void*);
typedef int (*fn_getexp_t)(const void**, const CUuuid_t*);
typedef int (*fn_dev_attr_t)(int*, int, int);

typedef int (*fn_lt_matmul_t)(void*, void*, const void*, const void*, void*,
                              const void*, void*, const void*, const void*, void*,
                              void*, void*, const void*, void*, size_t, void*);
typedef int (*fn_lt_layout_get_t)(void*, int, void*, size_t, size_t*);
typedef int (*fn_gemm_ex_t)(void*, int, int, int, int, int, const void*,
                            const void*, int, int, const void*, int, int,
                            const void*, void*, int, int, int, int);

static fn_lld_t r_lld = NULL;
static fn_mld_t r_mld = NULL;
static fn_mldx_t r_mldx = NULL;
static fn_gpa_t r_gpa = NULL;
static fn_gpa2_t r_gpa2 = NULL;
static fn_lt_matmul_t r_lt_matmul = NULL;
static fn_lt_layout_get_t r_lt_layout_get = NULL;
static fn_gemm_ex_t r_gemm_ex = NULL;

static inline int is_quiet(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* e = getenv("SMSHIFT_PDL_QUIET");
    cached = (e && e[0] && e[0] != '0') ? 1 : 0;
  }
  return cached;
}

// ---- Runtime state & mutex-protected tables ----
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_qmd_mode = SMSHIFT_PDL_MODE_OFF;
// Per-thread TPC partition (smshift_pdl_set_thread_tpcs): every QMD uploaded from the thread (eager
// launches and CUDA graph uploads) gets TPC_DISABLE_MASK (words 76..79) with the valid bit (word 0 bit 31).
// Grids without a valid mask are dispatched in FIFO order behind masked grids, so co-located work should
// be partitioned on every launching thread.
static __thread int t_tpc_on = 0;
static __thread uint32_t t_tpc_dis[4];
static volatile int g_qmd_dump = 0;
static volatile uint32_t g_force_cfg = 0;
static volatile int g_hook_installed = 0;
static int g_num_sms = 132;

static uint32_t g_patched_cons = 0;
static uint32_t g_graph_prog_patched = 0;
static uint32_t g_graph_rev_backpatched = 0;
static uint32_t g_skipped_inconsistent = 0;
static uint32_t g_latch_misses = 0;
static uint32_t g_stale_latch_rejected = 0;
static volatile uint32_t g_injected_nvjet = 0;
static volatile uint32_t g_mismatch_nvjet = 0;

// Full 32-bit latch table (w46 -> predecessor footprint)
#define LATCH_CAP 256
typedef struct {
  int valid;
  uint32_t latch_id;
  uint32_t smem_raw;
  uint32_t w19_carve;
  uint32_t tgt_cfg;
  uint32_t regs;
  uint32_t threads;
  uint32_t cluster_sz;
  uint64_t seq;
  int is_heavy;
  int from_graph;   // recorded from a CUDA graph upload (else an eager launch)
} LatchEntry;

static LatchEntry g_latch_tbl[LATCH_CAP];
static uint64_t g_seq = 0;

// Consumer PROGRAM_ADDRESS -> predecessor footprint cache (for CUDA Graph reverse-order upload)
#define PROG_CACHE_CAP 256
typedef struct {
  int valid;
  uint64_t cons_prog_addr;
  uint32_t pred_w19_carve;
  uint32_t pred_tgt_cfg;
  int pred_is_heavy;
  uint64_t seq;
} ProgCacheEntry;

static ProgCacheEntry g_prog_cache[PROG_CACHE_CAP];

// Pending reverse-order consumers (for diagnostic / optional cold-graph back-patch)
#define PENDING_CAP 64
typedef struct {
  int valid;
  uint32_t w47;
  uint32_t* q_ptr;
  uint64_t cons_prog_addr;
  uint32_t smem_raw;
  uint32_t regs;
  uint32_t threads;
  uint64_t total_ctas;
  int mode_at_miss;
  uint64_t seq;
  uint64_t launch_id;  // callback word 5 of the consumer (capture-time id for graph nodes)
} PendingCons;

static PendingCons g_pending[PENDING_CAP];

// Dry-run QMD profiler ring (Section 9.2)
#define PROF_CAP 1024
static volatile int g_prof_active = 0;
static smshift_pdl_qmd_info_t g_prof_buf[PROF_CAP];
static int g_prof_cnt = 0;

// Stage 4 cuBLASLt GEMM trace ring
#define GEMM_CAP 512
static pthread_mutex_t g_gemm_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_gemm_trace_active = 0;
static smshift_pdl_gemm_info_t g_gemm_buf[GEMM_CAP];
static int g_gemm_cnt = 0;

static inline uint32_t get_bits(const uint32_t* q, int hi, int lo) {
  int w = lo / 32;
  int sh = lo % 32;
  uint32_t mask = (hi - lo + 1 >= 32) ? 0xFFFFFFFFu : ((1u << (hi - lo + 1)) - 1u);
  return (q[w] >> sh) & mask;
}

static inline void set_bits(uint32_t* q, int hi, int lo, uint32_t val) {
  int w = lo / 32;
  int sh = lo % 32;
  uint32_t mask = (hi - lo + 1 >= 32) ? 0xFFFFFFFFu : ((1u << (hi - lo + 1)) - 1u);
  q[w] = (q[w] & ~(mask << sh)) | ((val & mask) << sh);
}

// Decode Hopper SM_CONFIG_SHARED_MEM_SIZE enum -> capacity C in bytes.
static uint32_t decode_sm_config_bytes(uint32_t cfg) {
  switch (cfg) {
    case 0:  return 0;
    case 3:  return 8u * 1024u;
    case 9:  return 32u * 1024u;
    case 17: return 64u * 1024u;
    case 25:
    case 26: return 100u * 1024u;
    case 34: return 132u * 1024u;
    case 42: return 164u * 1024u;
    case 50: return 196u * 1024u;
    case 58: return 228u * 1024u;
    default:
      if (cfg >= 3 && cfg <= 58) return (cfg - 1u) * 4096u;
      return 0;
  }
}

// ---- Source of a QMD callback: eager launch vs CUDA graph upload ----
// A latch ID (ARRIVE/WAIT_ON_LATCH) is a reusable slot. During a graph upload, QMDs arrive mostly in
// reverse topological order (the consumer before its producer), so a consumer's latch lookup can hit a
// stale record left by an earlier graph (e.g. a freed exec whose slot was reused) or by an eager launch.
// Rules (each errs towards not patching, never towards patching with a wrong predecessor):
//   - an eager consumer only accepts a record made by an eager launch;
//   - a graph consumer never uses the latch table: it uses the prog_addr cache (taught by exact eager
//     matches, e.g. the warm-up before capture) or waits as a pending consumer for its producer;
//   - a pending consumer is resolved only by a graph producer captured before it (smaller launch id,
//     callback word 5) and recorded within PENDING_WINDOW records, so a later graph reusing the latch
//     slot cannot resolve (or back-patch) a stale pending entry.
// Source test: word 7 of the callback input points to the launch parameters, which live on the calling
// thread's stack for eager launches and in graph node memory (heap) for graph uploads (verified on
// driver 590.48.01: eager launches from several streams and threads, graph launches from two threads,
// cudaGraphUpload; probe/pdl_ssa/diag_qmd_cbsrc.cu).
#define PENDING_WINDOW 64

static int on_this_thread_stack(uint64_t p) {
  static __thread uintptr_t lo = 0, hi = 0;
  if (!hi) {
    pthread_attr_t a;
    void* addr = NULL;
    size_t sz = 0;
    if (pthread_getattr_np(pthread_self(), &a) != 0) return -1;
    pthread_attr_getstack(&a, &addr, &sz);
    pthread_attr_destroy(&a);
    lo = (uintptr_t)addr;
    hi = lo + sz;
  }
  return p >= lo && p < hi;
}

static void record_latch_locked(uint32_t w46, uint32_t smem_raw, uint32_t w19, uint32_t tgt_cfg,
                                uint32_t regs, uint32_t threads, uint32_t cluster_sz, int is_heavy,
                                int from_graph) {
  if (w46 == 0) return;
  int slot = -1;
  uint64_t oldest_seq = ~0ULL;
  int oldest_slot = 0;
  for (int i = 0; i < LATCH_CAP; i++) {
    if (g_latch_tbl[i].valid && g_latch_tbl[i].latch_id == w46) { slot = i; break; }
    if (!g_latch_tbl[i].valid && slot < 0) slot = i;
    if (g_latch_tbl[i].valid && g_latch_tbl[i].seq < oldest_seq) {
      oldest_seq = g_latch_tbl[i].seq;
      oldest_slot = i;
    }
  }
  if (slot < 0) slot = oldest_slot;
  LatchEntry* e = &g_latch_tbl[slot];
  e->valid = 1;
  e->latch_id = w46;
  e->smem_raw = smem_raw;
  e->w19_carve = w19;
  e->tgt_cfg = tgt_cfg;
  e->regs = regs;
  e->threads = threads;
  e->cluster_sz = cluster_sz;
  e->seq = ++g_seq;
  e->is_heavy = is_heavy;
  e->from_graph = from_graph;
}

static const LatchEntry* lookup_latch_locked(uint32_t w47) {
  if (w47 == 0) return NULL;
  for (int i = 0; i < LATCH_CAP; i++) {
    if (g_latch_tbl[i].valid && g_latch_tbl[i].latch_id == w47) return &g_latch_tbl[i];
  }
  return NULL;
}

static void record_prog_cache_locked(uint64_t cons_prog_addr, int pred_is_heavy,
                                     uint32_t pred_w19_carve, uint32_t pred_tgt_cfg) {
  if (cons_prog_addr == 0) return;
  int slot = -1;
  uint64_t oldest_seq = ~0ULL;
  int oldest_slot = 0;
  for (int i = 0; i < PROG_CACHE_CAP; i++) {
    if (g_prog_cache[i].valid && g_prog_cache[i].cons_prog_addr == cons_prog_addr) {
      slot = i;
      break;
    }
    if (!g_prog_cache[i].valid && slot < 0) slot = i;
    if (g_prog_cache[i].valid && g_prog_cache[i].seq < oldest_seq) {
      oldest_seq = g_prog_cache[i].seq;
      oldest_slot = i;
    }
  }
  if (slot < 0) slot = oldest_slot;
  g_prog_cache[slot].valid = 1;
  g_prog_cache[slot].cons_prog_addr = cons_prog_addr;
  g_prog_cache[slot].pred_is_heavy = pred_is_heavy;
  g_prog_cache[slot].pred_w19_carve = pred_w19_carve;
  g_prog_cache[slot].pred_tgt_cfg = pred_tgt_cfg;
  g_prog_cache[slot].seq = ++g_seq;
}

static const ProgCacheEntry* lookup_prog_cache_locked(uint64_t cons_prog_addr) {
  if (cons_prog_addr == 0) return NULL;
  for (int i = 0; i < PROG_CACHE_CAP; i++) {
    if (g_prog_cache[i].valid && g_prog_cache[i].cons_prog_addr == cons_prog_addr) {
      return &g_prog_cache[i];
    }
  }
  return NULL;
}

static void record_pending_locked(uint32_t w47, uint32_t* q_ptr, uint64_t cons_prog_addr,
                                  uint32_t smem_raw, uint32_t regs, uint32_t threads,
                                  uint64_t total_ctas, int mode, uint64_t launch_id) {
  if (w47 == 0) return;
  int slot = -1;
  uint64_t oldest_seq = ~0ULL;
  int oldest_slot = 0;
  for (int i = 0; i < PENDING_CAP; i++) {
    if (g_pending[i].valid && g_pending[i].w47 == w47) { slot = i; break; }
    if (!g_pending[i].valid && slot < 0) slot = i;
    if (g_pending[i].valid && g_pending[i].seq < oldest_seq) {
      oldest_seq = g_pending[i].seq;
      oldest_slot = i;
    }
  }
  if (slot < 0) slot = oldest_slot;
  PendingCons* p = &g_pending[slot];
  p->valid = 1;
  p->w47 = w47;
  p->q_ptr = q_ptr;
  p->cons_prog_addr = cons_prog_addr;
  p->smem_raw = smem_raw;
  p->regs = regs;
  p->threads = threads;
  p->total_ctas = total_ctas;
  p->mode_at_miss = mode;
  p->seq = ++g_seq;
  p->launch_id = launch_id;
}

// Apply co-residency + anti-pileup QMD patch to target QMD `q`.
// Returns: 1 = patched, 0 = not eligible, -1 = skipped (inconsistent config).
static int apply_qmd_patch(uint32_t* q, int mode, uint32_t smem_raw, uint32_t regs,
                           uint32_t threads, uint32_t pred_w19_carve, uint32_t pred_tgt_cfg) {
  if (pred_w19_carve == 0) return 0;
  uint32_t C = decode_sm_config_bytes(pred_tgt_cfg);
  uint32_t half_plus = ((C / 2u) + 4096u) & ~1023u;
  int cons_multi_cta = (smem_raw <= C / 2u) &&
                       ((uint64_t)regs * (uint64_t)threads <= 32768ULL) &&
                       (threads <= 1024u);
  if (C < 32u * 1024u || half_plus > C) return -1;
  if (!cons_multi_cta) return 0;

  q[19] = (q[19] & ~0x7FFFFu) | (pred_w19_carve & 0x7FFFFu);
  if (mode == SMSHIFT_PDL_MODE_ANTI_PILEUP) {
    uint32_t new_smem = (smem_raw > half_plus) ? smem_raw : half_plus;
    if (new_smem <= C) {
      set_bits(q, 601, 584, new_smem);
      return 1;
    }
    return -1;
  } else if (mode == SMSHIFT_PDL_MODE_CARVE_ONLY) {
    return 1;
  } else if (mode == SMSHIFT_PDL_MODE_WARP_CLAMP) {
    uint32_t warps = (threads + 31u) / 32u;
    set_bits(q, 1287, 1280, warps);
    set_bits(q, 1295, 1288, warps);
    return 1;
  }
  return 0;
}

static void qmd_callback(void* ud, int domain, int cbid, const void* in) {
  (void)ud;
  (void)domain;
  if (cbid != 1 || !in) return;
  const uint64_t* w = (const uint64_t*)in;
  uint32_t* q = (uint32_t*)(uintptr_t)w[4];
  if (!q) return;
  // Source of this QMD (see on_this_thread_stack). If the input is shorter than expected or the stack
  // bounds are unavailable, treat it as a graph upload: no latch match is accepted (safe direction).
  int from_graph = 1;
  if ((w[0] & 0xFFFFu) >= 0x40u && on_this_thread_stack(w[7]) == 1) from_graph = 0;
  uint64_t launch_id = w[5];

  // Verify QMD V04_00 (major=4, minor=0 at bits 583:576)
  if (get_bits(q, 583, 576) != 0x40) return;
  if (t_tpc_on && q[32] != 0) {
    for (int i = 0; i < 4; ++i) q[76 + i] = t_tpc_dis[i];
    q[0] |= 1u << 31;
  }

  uint32_t wait_latch = get_bits(q, 29, 29);
  uint32_t req_pcas = get_bits(q, 30, 30);
  uint32_t smem_raw = get_bits(q, 601, 584);
  uint32_t min_cfg = get_bits(q, 613, 608);
  uint32_t max_cfg = get_bits(q, 619, 614);
  uint32_t tgt_cfg = get_bits(q, 625, 620);
  uint32_t sh_alloc = get_bits(q, 626, 626);
  uint32_t regs = get_bits(q, 1208, 1200);
  uint64_t prog_addr = ((uint64_t)(q[39] & 0x01FFFFFFu) << 32) | (uint64_t)q[38];

  uint32_t gx = q[32];
  uint32_t gy = q[33] & 0xFFFFu;
  uint32_t gz = (q[33] >> 16) & 0xFFFFu;
  uint32_t cga_w = get_bits(q, 2149, 2144);
  uint32_t cga_h = get_bits(q, 2157, 2152);
  uint32_t cga_d = get_bits(q, 2165, 2160);
  uint32_t cluster_sz = (cga_w ? cga_w : 1u) * (cga_h ? cga_h : 1u) * (cga_d ? cga_d : 1u);
  uint64_t total_ctas = (uint64_t)(gx ? gx : 1u) * (uint64_t)(gy ? gy : 1u) *
                        (uint64_t)(gz ? gz : 1u) * (uint64_t)cluster_sz;

  uint32_t cta_x = get_bits(q, 1167, 1152);
  uint32_t cta_y = get_bits(q, 1183, 1168);
  uint32_t cta_z = get_bits(q, 1199, 1184);
  uint32_t threads = (cta_x ? cta_x : 1u) * (cta_y ? cta_y : 1u) * (cta_z ? cta_z : 1u);
  uint32_t w46 = q[46];
  uint32_t w47 = q[47];
  uint32_t w19_carve = q[19] & 0x7FFFFu;
  int is_heavy = (smem_raw >= 96u * 1024u) || ((uint64_t)regs * (uint64_t)threads > 32768ULL);

  if (g_qmd_dump > 0) {
    g_qmd_dump--;
    fprintf(stderr,
            "[smshift_pdl] q=%p prog=%#llx grid=%ux%ux%u*cga%u(=%llu) cta=%u "
            "wait=%u pcas=%u w46=%#x w47=%#x smem=%u cfg(%u,%u,%u,en=%u) regs=%u\n",
            (void*)q, (unsigned long long)prog_addr, gx, gy, gz, cluster_sz,
            (unsigned long long)total_ctas, threads, wait_latch, req_pcas, w46, w47,
            smem_raw, min_cfg, max_cfg, tgt_cfg, sh_alloc, regs);
  }

  int mode = g_qmd_mode;
  uint32_t force_cfg = g_force_cfg;
  if (force_cfg != 0) {
    uint32_t fc_bytes = decode_sm_config_bytes(force_cfg);
    if (fc_bytes > 0 && smem_raw <= fc_bytes) {
      set_bits(q, 613, 608, force_cfg);
      set_bits(q, 619, 614, force_cfg);
      set_bits(q, 625, 620, force_cfg);
      tgt_cfg = force_cfg;
      min_cfg = force_cfg;
      max_cfg = force_cfg;
      w19_carve = q[19] & 0x7FFFFu;
    }
  }

  pthread_mutex_lock(&g_mu);

  // Dry-run profiler capture (Section 9.2)
  if (g_prof_active && g_prof_cnt < PROF_CAP) {
    smshift_pdl_qmd_info_t* p = &g_prof_buf[g_prof_cnt++];
    p->prog_addr = prog_addr;
    p->total_ctas = total_ctas;
    p->smem_raw = smem_raw;
    p->tgt_cfg = tgt_cfg;
    p->sm_cfg_bytes = decode_sm_config_bytes(tgt_cfg);
    p->regs = regs;
    p->threads = threads;
    p->cluster_sz = cluster_sz;
    p->wait_latch = wait_latch;
    p->w46 = w46;
    p->w47 = w47;
    p->is_heavy = is_heavy;
    p->min_cfg = min_cfg;
    p->max_cfg = max_cfg;
  }

  // Consumer matching & QMD patching
  if (wait_latch == 1 && total_ctas > 1ULL && total_ctas <= (uint64_t)g_num_sms) {
    const LatchEntry* pred = lookup_latch_locked(w47);
    // See "Source of a QMD callback": only an eager consumer may use a latch record, and only an
    // eager one. Anything else may be a stale slot from an earlier graph or launch.
    if (pred && (from_graph || pred->from_graph)) {
      g_stale_latch_rejected++;
      pred = NULL;
    }
    if (pred) {
      // Exact forward w47 -> w46 match: ALWAYS teach prog_addr cache (even if mode==0 during warmup!)
      record_prog_cache_locked(prog_addr, pred->is_heavy, pred->w19_carve, pred->tgt_cfg);
      if (mode > 0 && pred->is_heavy) {
        int rc = apply_qmd_patch(q, mode, smem_raw, regs, threads, pred->w19_carve, pred->tgt_cfg);
        if (rc > 0) g_patched_cons++;
        else if (rc < 0) g_skipped_inconsistent++;
      }
    } else if (mode > 0) {
      // Missed forward latch (e.g. CUDA Graph Replay-1 uploads consumer BEFORE producer).
      // Path 1: Warmed prog_addr cache lookup (100% memory-safe, zero post-cbid mutation).
      const ProgCacheEntry* pc = lookup_prog_cache_locked(prog_addr);
      if (pc) {
        if (pc->pred_is_heavy) {
          int rc = apply_qmd_patch(q, mode, smem_raw, regs, threads,
                                   pc->pred_w19_carve, pc->pred_tgt_cfg);
          if (rc > 0) {
            g_patched_cons++;
            g_graph_prog_patched++;
          } else if (rc < 0) {
            g_skipped_inconsistent++;
          }
        }
      } else {
        // Cold graph miss: record pending reverse consumer; resolved when producer w46 arrives.
        g_latch_misses++;
        if (from_graph)
          record_pending_locked(w47, q, prog_addr, smem_raw, regs, threads, total_ctas, mode, launch_id);
      }
    }
  }

  // Check if this producer resolves a pending reverse-order consumer (cold CUDA Graph)
  if (w46 != 0 && from_graph) {
    for (int i = 0; i < PENDING_CAP; i++) {
      if (g_pending[i].valid && g_pending[i].w47 == w46 && g_seq - g_pending[i].seq > PENDING_WINDOW) {
        g_pending[i].valid = 0;  // too old: its own producer has long passed; drop instead of matching
        continue;
      }
      if (g_pending[i].valid && g_pending[i].w47 == w46 && launch_id < g_pending[i].launch_id) {
        PendingCons pc = g_pending[i];
        g_pending[i].valid = 0;
        // Bind prog_addr cache so subsequent graph instantiations succeed on Path 1
        record_prog_cache_locked(pc.cons_prog_addr, is_heavy, w19_carve, tgt_cfg);
        // The consumer's QMD was uploaded before this producer: patching it now would write a host buffer the
        // driver may already reuse for another QMD. The prog_addr cache above patches it on the next upload.
      }
    }
  }

  record_latch_locked(w46, smem_raw, w19_carve, tgt_cfg, regs, threads, cluster_sz, is_heavy, from_graph);
  pthread_mutex_unlock(&g_mu);
}

// ---- Public API ----
__attribute__((visibility("default"))) int smshift_pdl_init(void) {
  if (g_hook_installed) return 0;
  void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!libcuda) libcuda = dlopen("libcuda.so.1", RTLD_NOW);
  if (!libcuda) return -1;
  init_real_dlsym();  // set only by the dlsym interposer otherwise (a C caller may not have used dlsym yet)
  if (!real_dlsym) return -1;
  fn_dev_attr_t dev_attr = (fn_dev_attr_t)real_dlsym(libcuda, "cuDeviceGetAttribute");
  if (dev_attr) {
    int nsm = 0;
    if (dev_attr(&nsm, 16, 0) == 0 && nsm > 0) g_num_sms = nsm;
  }
  fn_getexp_t getexp = (fn_getexp_t)real_dlsym(libcuda, "cuGetExportTable");
  if (!getexp) return -2;
  uintptr_t* tbl = NULL;
  if (getexp((const void**)&tbl, &kCallbackFuncsId) != 0 || !tbl) return -3;
  int (*subscribe)(uint32_t*, void (*)(void*, int, int, const void*), void*) =
      (int (*)(uint32_t*, void (*)(void*, int, int, const void*), void*))tbl[3];
  int (*enable)(uint32_t, uint32_t, int, int) = (int (*)(uint32_t, uint32_t, int, int))tbl[6];
  uint32_t h = 0;
  if (subscribe(&h, qmd_callback, NULL) != 0) return -4;
  if (enable(1, h, 0xb, 1) != 0) return -5;
  const char* dump_env = getenv("SMSHIFT_PDL_DUMP");
  if (dump_env && dump_env[0]) g_qmd_dump = atoi(dump_env);
  g_hook_installed = 1;
  if (!is_quiet()) {
    fprintf(stderr, "[smshift_pdl] Installed QMD V04_00 hook (SMs=%d, 32-bit latch + Graph prog cache)\n",
            g_num_sms);
  }
  return 0;
}

__attribute__((visibility("default"))) void smshift_pdl_set_mode(int mode) { g_qmd_mode = mode; }
// bits: TPC_DISABLE_MASK bit indices (0..127) the calling thread's launches may use; n = 0 clears.
__attribute__((visibility("default"))) int smshift_pdl_set_thread_tpcs(const int* bits, int n) {
  if (n <= 0 || !bits) {
    t_tpc_on = 0;
    return 0;
  }
  uint32_t m[4] = {~0u, ~0u, ~0u, ~0u};
  for (int i = 0; i < n; ++i) {
    if (bits[i] < 0 || bits[i] >= 128) return -1;
    m[bits[i] / 32] &= ~(1u << (bits[i] % 32));
  }
  memcpy(t_tpc_dis, m, sizeof(m));
  t_tpc_on = 1;
  return 0;
}
__attribute__((visibility("default"))) void smshift_pdl_set_dump(int n) { g_qmd_dump = n; }
__attribute__((visibility("default"))) void smshift_pdl_set_rev_backpatch(int enable) {
  // TODO(rm) no-op since v0.2.0: the live reverse back-patch wrote QMD buffers after their upload (unsafe)
  (void)enable;
}
__attribute__((visibility("default"))) void smshift_pdl_set_force_cfg(uint32_t tgt_cfg_enum) {
  g_force_cfg = tgt_cfg_enum;
}

__attribute__((visibility("default"))) void smshift_pdl_get_stats(smshift_pdl_stats_t* out) {
  if (!out) return;
  pthread_mutex_lock(&g_mu);
  out->patched_cons = g_patched_cons;
  out->graph_prog_patched = g_graph_prog_patched;
  out->graph_rev_backpatched = g_graph_rev_backpatched;
  out->skipped_inconsistent = g_skipped_inconsistent;
  out->latch_misses = g_latch_misses;
  out->injected_nvjet = g_injected_nvjet;
  out->mismatch_nvjet = g_mismatch_nvjet;
  out->num_sms = g_num_sms;
  out->stale_latch_rejected = g_stale_latch_rejected;
  pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void smshift_pdl_reset_stats(void) {
  pthread_mutex_lock(&g_mu);
  g_patched_cons = 0;
  g_graph_prog_patched = 0;
  g_graph_rev_backpatched = 0;
  g_skipped_inconsistent = 0;
  g_latch_misses = 0;
  g_stale_latch_rejected = 0;
  memset(g_pending, 0, sizeof(g_pending));
  pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void smshift_pdl_clear_prog_cache(void) {
  pthread_mutex_lock(&g_mu);
  memset(g_prog_cache, 0, sizeof(g_prog_cache));
  memset(g_latch_tbl, 0, sizeof(g_latch_tbl));
  memset(g_pending, 0, sizeof(g_pending));
  pthread_mutex_unlock(&g_mu);
}

// ---- Dry-run QMD profiler API ----
__attribute__((visibility("default"))) void smshift_pdl_prof_start(void) {
  pthread_mutex_lock(&g_mu);
  g_prof_cnt = 0;
  g_prof_active = 1;
  pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void smshift_pdl_prof_stop(void) {
  pthread_mutex_lock(&g_mu);
  g_prof_active = 0;
  pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) int smshift_pdl_prof_count(void) {
  pthread_mutex_lock(&g_mu);
  int c = g_prof_cnt;
  pthread_mutex_unlock(&g_mu);
  return c;
}

__attribute__((visibility("default"))) int smshift_pdl_prof_get(int idx, smshift_pdl_qmd_info_t* out) {
  if (!out || idx < 0) return -1;
  pthread_mutex_lock(&g_mu);
  if (idx >= g_prof_cnt) {
    pthread_mutex_unlock(&g_mu);
    return -1;
  }
  *out = g_prof_buf[idx];
  pthread_mutex_unlock(&g_mu);
  return 0;
}

// ---- Stage 4 cuBLASLt Matmul Interception ----
static uint64_t cuda_dtype_size(uint32_t dt) {
  switch (dt) {
    case 2:  return 2; // CUDA_R_16F
    case 14: return 2; // CUDA_R_16BF
    case 0:  return 4; // CUDA_R_32F
    case 1:  return 8; // CUDA_R_64F
    case 3:  return 1; // CUDA_R_8I
    case 8:  return 1; // CUDA_R_8U
    case 28: return 1; // CUDA_R_8F_E4M3
    case 29: return 1; // CUDA_R_8F_E5M2
    default: return 2;
  }
}

static void init_real_dlsym(void) {
  if (!real_dlsym) real_dlsym = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
  if (!real_dlsym) real_dlsym = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
}

typedef struct {
  const char* needle;
  const char* found_path;
} DlFindCtx;

static int dl_find_cb(struct dl_phdr_info* info, size_t size, void* data) {
  (void)size;
  DlFindCtx* ctx = (DlFindCtx*)data;
  if (info->dlpi_name && strstr(info->dlpi_name, ctx->needle)) {
    ctx->found_path = info->dlpi_name;
    return 1;
  }
  return 0;
}

static void* find_sym_in_loaded_so(const char* so_needle, const char* sym) {
  DlFindCtx ctx = {so_needle, NULL};
  dl_iterate_phdr(dl_find_cb, &ctx);
  if (!ctx.found_path) return NULL;
  void* h = dlopen(ctx.found_path, RTLD_NOLOAD | RTLD_LAZY);
  if (!h) return NULL;
  return real_dlsym(h, sym);
}

static void resolve_lt_syms(void) {
  init_real_dlsym();
  if (!r_lt_matmul) {
    r_lt_matmul = (fn_lt_matmul_t)dlvsym(RTLD_NEXT, "cublasLtMatmul", "libcublasLt.so.13");
    if (!r_lt_matmul) r_lt_matmul = (fn_lt_matmul_t)dlvsym(RTLD_NEXT, "cublasLtMatmul", "libcublasLt.so.12");
    if (!r_lt_matmul) r_lt_matmul = (fn_lt_matmul_t)real_dlsym(RTLD_NEXT, "cublasLtMatmul");
    if (!r_lt_matmul) r_lt_matmul = (fn_lt_matmul_t)find_sym_in_loaded_so("libcublasLt.so", "cublasLtMatmul");
  }
  if (!r_lt_layout_get) {
    r_lt_layout_get = (fn_lt_layout_get_t)dlvsym(RTLD_NEXT, "cublasLtMatrixLayoutGetAttribute", "libcublasLt.so.13");
    if (!r_lt_layout_get) r_lt_layout_get = (fn_lt_layout_get_t)dlvsym(RTLD_NEXT, "cublasLtMatrixLayoutGetAttribute", "libcublasLt.so.12");
    if (!r_lt_layout_get) r_lt_layout_get = (fn_lt_layout_get_t)real_dlsym(RTLD_NEXT, "cublasLtMatrixLayoutGetAttribute");
    if (!r_lt_layout_get) r_lt_layout_get = (fn_lt_layout_get_t)find_sym_in_loaded_so("libcublasLt.so", "cublasLtMatrixLayoutGetAttribute");
  }
  if (!r_gemm_ex) {
    r_gemm_ex = (fn_gemm_ex_t)dlvsym(RTLD_NEXT, "cublasGemmEx", "libcublas.so.13");
    if (!r_gemm_ex) r_gemm_ex = (fn_gemm_ex_t)dlvsym(RTLD_NEXT, "cublasGemmEx", "libcublas.so.12");
    if (!r_gemm_ex) r_gemm_ex = (fn_gemm_ex_t)real_dlsym(RTLD_NEXT, "cublasGemmEx");
    if (!r_gemm_ex) r_gemm_ex = (fn_gemm_ex_t)find_sym_in_loaded_so("libcublas.so", "cublasGemmEx");
  }
}

static int cublasLtMatmul_impl(void* lightHandle, void* computeDesc, const void* alpha,
                               const void* A, void* Adesc, const void* B, void* Bdesc,
                               const void* beta, const void* C, void* Cdesc,
                               void* D, void* Ddesc, const void* algo,
                               void* workspace, size_t workspaceSizeInBytes, void* stream) {
  resolve_lt_syms();
  if (!r_lt_matmul) return 1; // CUBLAS_STATUS_NOT_INITIALIZED

  if (__builtin_expect(g_gemm_trace_active != 0, 0)) {
    uint64_t ar = 0, ac = 0, br = 0, bc = 0;
    uint32_t at = 14, bt = 14;
    size_t szw = 0;
    if (r_lt_layout_get) {
      // CUBLASLT_MATRIX_LAYOUT_TYPE=0, ROWS=2, COLS=3
      r_lt_layout_get(Adesc, 0, &at, sizeof(at), &szw);
      r_lt_layout_get(Adesc, 2, &ar, sizeof(ar), &szw);
      r_lt_layout_get(Adesc, 3, &ac, sizeof(ac), &szw);
      r_lt_layout_get(Bdesc, 0, &bt, sizeof(bt), &szw);
      r_lt_layout_get(Bdesc, 2, &br, sizeof(br), &szw);
      r_lt_layout_get(Bdesc, 3, &bc, sizeof(bc), &szw);
    }
    pthread_mutex_lock(&g_gemm_mu);
    if (g_gemm_cnt < GEMM_CAP) {
      smshift_pdl_gemm_info_t* g = &g_gemm_buf[g_gemm_cnt++];
      g->a_ptr = (uint64_t)(uintptr_t)A;
      g->b_ptr = (uint64_t)(uintptr_t)B;
      g->c_ptr = (uint64_t)(uintptr_t)C;
      g->d_ptr = (uint64_t)(uintptr_t)D;
      g->a_rows = ar;
      g->a_cols = ac;
      g->b_rows = br;
      g->b_cols = bc;
      g->a_type = at;
      g->b_type = bt;
      g->a_bytes = ar * ac * cuda_dtype_size(at);
      g->b_bytes = br * bc * cuda_dtype_size(bt);
      g->stream = (uint64_t)(uintptr_t)stream;
    }
    pthread_mutex_unlock(&g_gemm_mu);
  }

  return r_lt_matmul(lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc,
                     beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream);
}

static int cublasGemmEx_impl(void* handle, int transa, int transb, int m, int n, int k,
                             const void* alpha, const void* A, int Atype, int lda,
                             const void* B, int Btype, int ldb, const void* beta,
                             void* C, int Ctype, int ldc, int computeType, int algo) {
  resolve_lt_syms();
  if (!r_gemm_ex) return 1;

  if (__builtin_expect(g_gemm_trace_active != 0, 0)) {
    uint64_t ar = (transa == 0) ? (uint64_t)m : (uint64_t)k;
    uint64_t ac = (transa == 0) ? (uint64_t)k : (uint64_t)m;
    uint64_t br = (transb == 0) ? (uint64_t)k : (uint64_t)n;
    uint64_t bc = (transb == 0) ? (uint64_t)n : (uint64_t)k;
    pthread_mutex_lock(&g_gemm_mu);
    if (g_gemm_cnt < GEMM_CAP) {
      smshift_pdl_gemm_info_t* g = &g_gemm_buf[g_gemm_cnt++];
      g->a_ptr = (uint64_t)(uintptr_t)A;
      g->b_ptr = (uint64_t)(uintptr_t)B;
      g->c_ptr = (uint64_t)(uintptr_t)C;
      g->d_ptr = (uint64_t)(uintptr_t)C;
      g->a_rows = ar;
      g->a_cols = ac;
      g->b_rows = br;
      g->b_cols = bc;
      g->a_type = (uint32_t)Atype;
      g->b_type = (uint32_t)Btype;
      g->a_bytes = ar * ac * cuda_dtype_size((uint32_t)Atype);
      g->b_bytes = br * bc * cuda_dtype_size((uint32_t)Btype);
      g->stream = 0;
    }
    pthread_mutex_unlock(&g_gemm_mu);
  }

  return r_gemm_ex(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                   B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

#define DEFINE_LT_WRAP(fn_name)                                                              \
  __attribute__((visibility("default")))                                                     \
  int fn_name(void* h, void* cd, const void* al, const void* A, void* Ad, const void* B,     \
              void* Bd, const void* be, const void* C, void* Cd, void* D, void* Dd,          \
              const void* ag, void* ws, size_t wsz, void* st) {                              \
    return cublasLtMatmul_impl(h, cd, al, A, Ad, B, Bd, be, C, Cd, D, Dd, ag, ws, wsz, st);  \
  }

#define DEFINE_GEMM_WRAP(fn_name)                                                            \
  __attribute__((visibility("default")))                                                     \
  int fn_name(void* h, int ta, int tb, int m, int n, int k, const void* al,                  \
              const void* A, int At, int lda, const void* B, int Bt, int ldb,                \
              const void* be, void* C, int Ct, int ldc, int ct, int ag) {                    \
    return cublasGemmEx_impl(h, ta, tb, m, n, k, al, A, At, lda, B, Bt, ldb, be, C, Ct, ldc, ct, ag); \
  }

DEFINE_LT_WRAP(cublasLtMatmul)
DEFINE_LT_WRAP(smshift_lt_v13)
DEFINE_LT_WRAP(smshift_lt_v12)
__asm__(".symver smshift_lt_v13,cublasLtMatmul@libcublasLt.so.13");
__asm__(".symver smshift_lt_v12,cublasLtMatmul@libcublasLt.so.12");

DEFINE_GEMM_WRAP(cublasGemmEx)
DEFINE_GEMM_WRAP(smshift_gemm_v13)
DEFINE_GEMM_WRAP(smshift_gemm_v12)
__asm__(".symver smshift_gemm_v13,cublasGemmEx@libcublas.so.13");
__asm__(".symver smshift_gemm_v12,cublasGemmEx@libcublas.so.12");

__attribute__((visibility("default"))) void smshift_pdl_gemm_trace_start(void) {
  pthread_mutex_lock(&g_gemm_mu);
  g_gemm_cnt = 0;
  g_gemm_trace_active = 1;
  pthread_mutex_unlock(&g_gemm_mu);
}

__attribute__((visibility("default"))) void smshift_pdl_gemm_trace_stop(void) {
  pthread_mutex_lock(&g_gemm_mu);
  g_gemm_trace_active = 0;
  pthread_mutex_unlock(&g_gemm_mu);
}

__attribute__((visibility("default"))) int smshift_pdl_gemm_count(void) {
  pthread_mutex_lock(&g_gemm_mu);
  int c = g_gemm_cnt;
  pthread_mutex_unlock(&g_gemm_mu);
  return c;
}

__attribute__((visibility("default"))) int smshift_pdl_gemm_get(int idx, smshift_pdl_gemm_info_t* out) {
  if (!out || idx < 0) return -1;
  pthread_mutex_lock(&g_gemm_mu);
  if (idx >= g_gemm_cnt) {
    pthread_mutex_unlock(&g_gemm_mu);
    return -1;
  }
  *out = g_gemm_buf[idx];
  pthread_mutex_unlock(&g_gemm_mu);
  return 0;
}

// ---- Load-time full 128-bit verified PREEXIT@0x40 injection for closed-source nvjet ----
static void* patch_nvjet_preexit(const void* code) {
  // TODO(rm) NVJET_PDL_DISABLE: legacy alias of SMSHIFT_PDL_NVJET_DISABLE
  if (!code || getenv("SMSHIFT_PDL_NVJET_DISABLE") || getenv("NVJET_PDL_DISABLE")) return NULL;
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
  int text_idx = -1;
  for (uint16_t i = 0; i < shnum; i++) {
    const char* nm = strtab + sh[i].sh_name;
    if (strncmp(nm, ".text.nvjet", 11) == 0) { text_idx = i; break; }
  }
  if (text_idx < 0 || sh[text_idx].sh_size < 0x100) return NULL;

  uint64_t t_off = sh[text_idx].sh_offset;
  const char* text_name = strtab + sh[text_idx].sh_name;
  uint64_t insn40_lo = *(const uint64_t*)(b + t_off + 0x40);
  uint64_t insn40_hi = *(const uint64_t*)(b + t_off + 0x48);
  uint64_t ctrl = (insn40_hi >> 41) & 0x1FFFFULL;
  uint64_t wb = (ctrl >> 5) & 7ULL;
  uint64_t rb = (ctrl >> 8) & 7ULL;
  uint64_t wt = (ctrl >> 11) & 0x3FULL;
  int hi_ok = ((insn40_hi & ((1ULL << 41) - 1ULL)) == 0ULL) &&
              ((insn40_hi >> 58) == 0ULL) && (wb == 7ULL) && (rb == 7ULL) && (wt == 0ULL);
  if (insn40_lo != 0x0000000000007918ULL || !hi_ok) {
    __sync_fetch_and_add(&g_mismatch_nvjet, 1u);
    fprintf(stderr, "[smshift_pdl] WARNING: 128-bit NOP mismatch at 0x40 in %s (lo=%#018llx hi=%#018llx)\n",
            text_name, (unsigned long long)insn40_lo, (unsigned long long)insn40_hi);
    return NULL;
  }

  unsigned char* out = (unsigned char*)malloc(total_sz);
  if (!out) return NULL;
  memcpy(out, b, total_sz);
  uint64_t preexit_lo = 0x000000000000782dULL;
  memcpy(out + t_off + 0x40, &preexit_lo, 8);
  __sync_fetch_and_add(&g_injected_nvjet, 1u);
  if (!is_quiet()) {
    fprintf(stderr, "[smshift_pdl] PREEXIT@0x40 injected in %s (orig_hi=%#018llx)\n",
            text_name, (unsigned long long)insn40_hi);
  }
  return out;
}

static int h_lld(void* lib, const void* code, void* jo, void** jv, unsigned nj, void* lo,
                 void** lv, unsigned nl) {
  void* p = patch_nvjet_preexit(code);
  int rc = r_lld(lib, p ? p : code, jo, jv, nj, lo, lv, nl);
  free(p);
  return rc;
}
static int h_mld(void* m, const void* img) {
  void* p = patch_nvjet_preexit(img);
  int rc = r_mld(m, p ? p : img);
  free(p);
  return rc;
}
static int h_mldx(void* m, const void* img, unsigned n, void* o, void** v) {
  void* p = patch_nvjet_preexit(img);
  int rc = r_mldx(m, p ? p : img, n, o, v);
  free(p);
  return rc;
}

static int h_gpa(const char* sym, void** pfn, int cv, uint64_t fl) {
  int rc = r_gpa(sym, pfn, cv, fl);
  if (rc == 0 && sym && pfn && *pfn) {
    if (!strcmp(sym, "cuLibraryLoadData")) { r_lld = (fn_lld_t)*pfn; *pfn = (void*)h_lld; }
    else if (!strcmp(sym, "cuModuleLoadData")) { r_mld = (fn_mld_t)*pfn; *pfn = (void*)h_mld; }
    else if (!strcmp(sym, "cuModuleLoadDataEx")) { r_mldx = (fn_mldx_t)*pfn; *pfn = (void*)h_mldx; }
  }
  return rc;
}
static int h_gpa2(const char* sym, void** pfn, int cv, uint64_t fl, void* st) {
  int rc = r_gpa2(sym, pfn, cv, fl, st);
  if (rc == 0 && sym && pfn && *pfn) {
    if (!strcmp(sym, "cuLibraryLoadData")) { r_lld = (fn_lld_t)*pfn; *pfn = (void*)h_lld; }
    else if (!strcmp(sym, "cuModuleLoadData")) { r_mld = (fn_mld_t)*pfn; *pfn = (void*)h_mld; }
    else if (!strcmp(sym, "cuModuleLoadDataEx")) { r_mldx = (fn_mldx_t)*pfn; *pfn = (void*)h_mldx; }
  }
  return rc;
}

static void* dlsym_impl(void* h, const char* sym) {
  init_real_dlsym();
  void* fn = real_dlsym(h, sym);
  if (!fn) return fn;
  if (!strcmp(sym, "cuGetProcAddress")) { r_gpa = (fn_gpa_t)fn; return (void*)h_gpa; }
  if (!strcmp(sym, "cuGetProcAddress_v2")) { r_gpa2 = (fn_gpa2_t)fn; return (void*)h_gpa2; }
  if (!strcmp(sym, "cuLibraryLoadData")) { r_lld = (fn_lld_t)fn; return (void*)h_lld; }
  if (!strcmp(sym, "cuModuleLoadData")) { r_mld = (fn_mld_t)fn; return (void*)h_mld; }
  if (!strcmp(sym, "cuModuleLoadDataEx")) { r_mldx = (fn_mldx_t)fn; return (void*)h_mldx; }
  if (!strcmp(sym, "cublasLtMatmul") && fn != (void*)cublasLtMatmul) {
    r_lt_matmul = (fn_lt_matmul_t)fn;
    return (void*)cublasLtMatmul;
  }
  return fn;
}

__attribute__((visibility("default"))) void* smshift_dlsym_225(void* h, const char* sym) {
  return dlsym_impl(h, sym);
}
__attribute__((visibility("default"))) void* smshift_dlsym_234(void* h, const char* sym) {
  return dlsym_impl(h, sym);
}
__asm__(".symver smshift_dlsym_225,dlsym@GLIBC_2.2.5");
__asm__(".symver smshift_dlsym_234,dlsym@@GLIBC_2.34");

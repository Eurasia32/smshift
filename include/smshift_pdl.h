// smshift_pdl.h - Zero-source Hopper PDL QMD co-residency, anti-pileup,
// dry-run QMD resource profiler, and cuBLASLt Matmul interceptor.
//
// Usage:
//   LD_PRELOAD=/path/to/build/libsmshift_pdl.so python your_script.py
//
// Environment variables:
//   SMSHIFT_PDL_NVJET_DISABLE=1  Disable load-time PREEXIT@0x40 injection into nvjet cubins
//   SMSHIFT_PDL_QUIET=1          Suppress informational [smshift_pdl] stderr logs
//   SMSHIFT_PDL_DUMP=N           Dump first N QMD V04_00 launches to stderr
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// QMD patching modes for smshift_pdl_set_mode():
//   0 = off (observe only)
//   1 = carveout alignment + 1-CTA/SM anti-pileup (recommended default)
//   2 = carveout alignment only (diagnostic)
//   3 = carveout alignment + QMD max-warp clamp (diagnostic)
#define SMSHIFT_PDL_MODE_OFF           0
#define SMSHIFT_PDL_MODE_ANTI_PILEUP   1
#define SMSHIFT_PDL_MODE_CARVE_ONLY    2
#define SMSHIFT_PDL_MODE_WARP_CLAMP    3

typedef struct {
  uint32_t patched_cons;          // Total consumers patched (forward + graph)
  uint32_t graph_prog_patched;    // Consumers patched via prog_addr cache (CUDA Graph reverse upload)
  uint32_t graph_rev_backpatched; // Consumers patched via live reverse back-patch (cold graph)
  uint32_t skipped_inconsistent;  // Consumers skipped because C/smem invariant failed
  uint32_t latch_misses;          // Consumer wait_latch==1 with no w46 hit and no prog_addr hit
  uint32_t injected_nvjet;        // Closed-source nvjet cubins patched with PREEXIT@0x40
  uint32_t mismatch_nvjet;        // nvjet cubins failing 128-bit NOP@0x40 check
  int32_t  num_sms;               // Queried GPU SM count (cuDeviceGetAttribute)
  uint32_t stale_latch_rejected;  // Latch hits rejected as stale (other source, or another graph upload)
} smshift_pdl_stats_t;

// Real QMD V04_00 hardware footprint recorded by dry-run profiler (Section 9.2).
typedef struct {
  uint64_t prog_addr;       // 57-bit QMD PROGRAM_ADDRESS
  uint64_t total_ctas;      // gx * gy * gz * cluster_sz
  uint32_t smem_raw;        // SHARED_MEMORY_SIZE (bytes)
  uint32_t tgt_cfg;         // TARGET_SM_CONFIG_SHARED_MEM_SIZE enum
  uint32_t sm_cfg_bytes;    // Decoded SM shared-mem carveout capacity C (bytes)
  uint32_t regs;            // REGISTER_COUNT_V (per thread)
  uint32_t threads;         // CTA threads (cta_x * cta_y * cta_z)
  uint32_t cluster_sz;      // Cluster CTA count (cga_w * cga_h * cga_d)
  uint32_t wait_latch;      // WAIT_ON_LATCH_VALID (0 or 1)
  uint32_t w46;             // ARRIVE_AT_LATCH_ID
  uint32_t w47;             // WAIT_ON_LATCH_ID
  int32_t  is_heavy;        // 1 if smem >= 96KB or regs*threads > 32768
  uint32_t min_cfg;         // MIN_SM_CONFIG_SHARED_MEM_SIZE enum (after any forced cfg)
  uint32_t max_cfg;         // MAX_SM_CONFIG_SHARED_MEM_SIZE enum (after any forced cfg)
} smshift_pdl_qmd_info_t;

// Captured cuBLASLt Matmul metadata (Stage 4 weight prefetch discovery).
typedef struct {
  uint64_t a_ptr;           // Device pointer A
  uint64_t b_ptr;           // Device pointer B
  uint64_t c_ptr;           // Device pointer C
  uint64_t d_ptr;           // Device pointer D
  uint64_t a_rows;          // Adesc ROWS
  uint64_t a_cols;          // Adesc COLS
  uint64_t b_rows;          // Bdesc ROWS
  uint64_t b_cols;          // Bdesc COLS
  uint32_t a_type;          // cudaDataType_t of A (14 = BF16, 2 = FP16, 0 = FP32)
  uint32_t b_type;          // cudaDataType_t of B
  uint64_t a_bytes;         // a_rows * a_cols * elem_size(a_type)
  uint64_t b_bytes;         // b_rows * b_cols * elem_size(b_type)
  uint64_t stream;          // cudaStream_t
} smshift_pdl_gemm_info_t;

// ---- Core QMD Co-Residency API ----
int  smshift_pdl_init(void);
void smshift_pdl_set_mode(int mode);
// Restrict every launch / graph upload of the calling thread to these TPC_DISABLE_MASK bit indices
// (0..127); n = 0 clears. Returns 0, or -1 for an index out of range.
int smshift_pdl_set_thread_tpcs(const int* bits, int n);
void smshift_pdl_set_dump(int n);
void smshift_pdl_set_rev_backpatch(int enable);  // TODO(rm) no-op since v0.2.0 (graph_rev_backpatched stays 0)
void smshift_pdl_set_force_cfg(uint32_t tgt_cfg_enum);
void smshift_pdl_get_stats(smshift_pdl_stats_t* out);
void smshift_pdl_reset_stats(void);
void smshift_pdl_clear_prog_cache(void);

// ---- Dry-Run QMD Profiler API (Section 9.2 Compiler Pass) ----
void smshift_pdl_prof_start(void);
void smshift_pdl_prof_stop(void);
int  smshift_pdl_prof_count(void);
int  smshift_pdl_prof_get(int idx, smshift_pdl_qmd_info_t* out);

// ---- Stage 4 cuBLASLt Matmul Interception API ----
void smshift_pdl_gemm_trace_start(void);
void smshift_pdl_gemm_trace_stop(void);
int  smshift_pdl_gemm_count(void);
int  smshift_pdl_gemm_get(int idx, smshift_pdl_gemm_info_t* out);

#ifdef __cplusplus
}
#endif

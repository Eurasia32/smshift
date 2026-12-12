// smshift_nvjet.h - Public C ABI for closed-source cuBLASLt sm_90 nvjet elastic SM shrink/grow.
//
// Usage:
//   1. Preload build/libsmshift_nvjet_preload.so via LD_PRELOAD
//   2. Load build/libsmshift_nvjet.so (dlopen or link) and call nvjet_grow_init() once after CUDA init.
//
// Environment variables:
//   NVJET_YIELD_DISABLE=1  Disable live SASS patching (passthrough)
//   NVJET_GROW_DISABLE=1   Patch Shrink only (disable Grow detours)
//   NVJET_QUIET=1          Suppress informational stderr logs (errors still printed)
//
// Safety constraints:
//   - Original launch MUST keep SM 0's TPC enabled whenever live Grow may be called on it.
//   - Do NOT revoke SM 0 (revoke_qmd[0] must remain 0) while live Grow siblings are in flight.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Control page pointers exported by nvjet_yield.so (valid after first nvjet cubin load) ----
void*    nvjet_ctrl_ptr(void);          // +0x0000: uint64_t revoke_qmd[256] (0=run, 1=wildcard, >1=qmd_va)
void*    nvjet_log_ptr(void);           // +0x1000: uint64_t exit_ts[256]
void*    nvjet_active_sib_ptr(void);    // +0x2000: int32_t  active_sib_warps
void*    nvjet_timeout_flag_ptr(void);  // +0x2010: uint32_t timeout_flag (non-zero if 50 ms GPU timeout hit)
void*    nvjet_started_qmd_ptr(void);   // +0x2100: uint64_t started_qmd[256]
uint64_t nvjet_ctrl_dp(void);           // Device VA of control page (+0x2000 = active_sib_warps_dp)

// ---- Per-thread launch control & QMD tracking (nvjet_yield.so) ----
void     nvjet_set_thread_mask(int enable, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3);
void     nvjet_set_prefill_thread(int is_prefill);  // 1 -> slots 0..31, 0 -> slots 32..63
uint64_t nvjet_last_qmd_va(void);
void     nvjet_clear_last_qmd_va(void);
uint64_t nvjet_prefill_qmd_va(void);
int      nvjet_prefill_was_masked(void);
void     nvjet_clear_prefill_qmd_va(void);
uint32_t nvjet_grow_refused_count(void);

// ---- Low-level QMD edit / snapshot inspection (used internally by libnvjet_grow.so) ----
void     nvjet_arm_qmd_edit(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int dep, uint32_t dep_ptr);
void     nvjet_arm_capture_next_qmd(void* host_dst_384b);
int      nvjet_copy_grow_snapshot(uint64_t qmd_va, int sm0_tpc, uint32_t out_qmd_96[96],
                                  uint32_t* out_ctr_off, uint32_t* out_sib_off);
int      nvjet_snap_allows_tpc(uint64_t qmd_va, int tpc_bit);
uint64_t nvjet_snap_dp_for_qmd(uint64_t qmd_va);
int      nvjet_grow_params_for_qmd(uint64_t qmd_va, uint32_t* out_ctr_off, uint32_t* out_sib_off);

// ---- Live Grow API (libnvjet_grow.so) ----
// Probes valid Hopper TPC -> (sm0, sm1) map and captures k_empty_sib noop template.
// Returns number of valid TPCs (e.g., 66 on H100) or <0 on error.
int nvjet_grow_init(void);

// Computes 128-bit TPC_DISABLE_MASK enabling ONLY TPCs whose both SMs fall in [sm_lo, sm_hi).
// Returns number of enabled TPCs.
int nvjet_grow_tpc_mask_for_sms(int sm_lo, int sm_hi, uint32_t out_mask[4]);

// Spawns Cluster siblings onto [sm_lo, sm_hi) for a running patched nvjet launch target_qmd_va.
// side_stream_ptr: cudaStream_t (cast to void*).
// active_sib_warps_dp: nvjet_ctrl_dp() + 0x2000.
// dbg_host: optional 6-uint32 output buffer (syncs side_stream if non-NULL):
//   dbg[0]: sib_base (or total_tiles if done, or 0xBAD1..0xBAD9 guard code)
//   dbg[1]: total_tiles (or guard detail)
//   dbg[2]: orig_stride (or guard detail)
//   dbg[3]: add_warps (0 on noop/refusal)
//   dbg[4]: actual_clusters (0 on noop/refusal)
//   dbg[5]: warps_per_cta
// Returns >0 (requested TPC count) if launched, 0 if safely refused on host, <0 on arg error.
int nvjet_grow_spawn(void* side_stream_ptr, uint64_t target_qmd_va, int sm_lo, int sm_hi,
                     uint64_t active_sib_warps_dp, uint32_t dbg_host[6]);

#ifdef __cplusplus
}
#endif

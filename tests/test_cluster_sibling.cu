// Step 3 probe: verify that smshift-style sibling QMD dispatch works on Hopper
// 1x2 Cluster (CGA) kernels with grid=(2, 66, 1) (matching cuBLASLt nvjet),
// without Xid 13 SKEDCHECK errors.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

extern "C" CUresult cuGetExportTable(const void** table, const CUuuid* id);

static const CUuuid kCbId = {{0x2c, (char)0x8e, 0x0a, (char)0xd8, 0x07, 0x10, (char)0xab, 0x4e,
                              (char)0x90, (char)0xdd, 0x54, 0x71, (char)0x9f, (char)0xe5, (char)0xf7, 0x4b}};

static thread_local bool t_arm = false;
static thread_local unsigned t_mask[4] = {0, 0, 0, 0};
static thread_local bool t_dep = false;
static thread_local uint32_t t_dep_ptr = 0;
static thread_local uint64_t t_last_va = 0;
static uint32_t g_saved_qmd[96];

static void set_bits(uint32_t* t, int lo, int width, uint32_t v) {
  for (int i = 0; i < width; i++) {
    int b = lo + i;
    t[b / 32] = (t[b / 32] & ~(1u << (b % 32))) | (((v >> i) & 1u) << (b % 32));
  }
}

static void qmd_cb(void*, int, int cbid, const void* p) {
  const uint64_t* w = (const uint64_t*)p;
  if (cbid == 2) { t_last_va = w[5]; return; }
  if (cbid != 1 || !t_arm) return;
  uint32_t* t = (uint32_t*)w[4];
  memcpy(g_saved_qmd, t, sizeof(g_saved_qmd));
  for (int i = 0; i < 4; i++) t[76 + i] = t_mask[i];
  set_bits(t, 31, 1, 1);  // TPC_DISABLE_MASK_VALID
  if (t_dep) {
    set_bits(t, 480, 32, t_dep_ptr);
    set_bits(t, 374, 3, 1);  // QMD_SCHEDULE
    set_bits(t, 373, 1, 1);
  }
  t_arm = false;
  t_dep = false;
}

__device__ static unsigned dev_smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ static unsigned dev_cga_rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }

// Minimal 1x2 cluster kernel matching nvjet's grid=(2, 66, 1) and cluster=(2, 1, 1)
__global__ void __cluster_dims__(2, 1, 1) k_cluster(volatile unsigned* stop, unsigned* sm_counts, unsigned* log_out, unsigned* sib_flag_in_cb) {
  // Use a cluster barrier to prove genuine CGA cluster formation!
  asm volatile("barrier.cluster.arrive;");
  asm volatile("barrier.cluster.wait;");
  if (threadIdx.x == 0) {
    unsigned sm = dev_smid();
    unsigned rank = dev_cga_rank();
    unsigned idx = atomicAdd(&sm_counts[255], 1);
    atomicAdd(&sm_counts[sm], 1);
    if (idx < 256) {
      log_out[idx * 4 + 0] = sm;
      log_out[idx * 4 + 1] = rank;
      log_out[idx * 4 + 2] = blockIdx.x;
      log_out[idx * 4 + 3] = blockIdx.y;
    }
    // Original CTAs wait briefly while sibling launches concurrently on upper TPCs
    if (!sib_flag_in_cb) {
      while (!*stop) __nanosleep(1000);
    }
  }
  asm volatile("barrier.cluster.arrive;");
  asm volatile("barrier.cluster.wait;");
}

__device__ static unsigned long long cb_addr(const unsigned* q, int i) {
  return ((unsigned long long)(q[48 + 2 * i + 1] & 0x7FFFFu) << 38) | ((unsigned long long)q[48 + 2 * i] << 6);
}
__device__ static unsigned cb_size(const unsigned* q, int i) { return (q[48 + 2 * i + 1] >> 19) << 4; }
__device__ static void set_cb_addr(unsigned* q, int i, unsigned long long a) {
  q[48 + 2 * i] = (unsigned)(a >> 6);
  q[48 + 2 * i + 1] = (q[48 + 2 * i + 1] & ~0x7FFFFu) | (unsigned)((a >> 38) & 0x7FFFFu);
}

__global__ void k_make_cluster_sib(unsigned* src, unsigned* sib, unsigned* sib_cb,
                                   uint4 mask, unsigned new_grid_y, unsigned param_offset_sibflag) {
  for (int i = 0; i < 96; i++) sib[i] = src[i];
  // Copy CB0 and redirect matching constant banks
  unsigned long long a0 = cb_addr(sib, 0);
  unsigned sz = cb_size(sib, 0);
  const unsigned* from = (const unsigned*)a0;
  for (unsigned i = 0; i < sz / 4; i++) sib_cb[i] = from[i];
  // Set sib_flag_in_cb (4th arg) to non-zero in sibling's private CB0!
  sib_cb[param_offset_sibflag / 4] = 1;
  for (int b = 0; b < 8; b++) {
    if (((sib[13] >> (4 * b)) & 1u) && cb_addr(sib, b) == a0)
      set_cb_addr(sib, b, (unsigned long long)sib_cb);
  }
  // Clear HW_ONLY_* and set self ptr
  sib[5] = sib[6] = sib[7] = sib[9] = 0;
  sib[8] = (unsigned)((unsigned long long)sib >> 8);
  // Set GRID_HEIGHT (word 33 bits 15:0) = new_grid_y, keep GRID_WIDTH (word 32) = 2!
  sib[33] = (sib[33] & 0xFFFF0000u) | (new_grid_y & 0xFFFFu);
  // Clear resume
  sib[44] = 0;
  sib[45] = 0;
  // Set TPC_DISABLE_MASK & VALID bit
  sib[0] |= (1u << 31);
  sib[76] = mask.x; sib[77] = mask.y; sib[78] = mask.z; sib[79] = mask.w;
  // Silent sibling
  sib[10] &= ~((1u << 0) | (1u << 16));
  sib[11] &= ~((1u << 0) | (1u << 16));
  __threadfence_system();
}

__global__ void k_nop(unsigned* p) { p[0] += 1; }

__global__ void k_mark_sms(unsigned* bits, unsigned long iters, unsigned* sink) {
  if (threadIdx.x == 0) atomicOr(&bits[dev_smid() / 32], 1u << (dev_smid() % 32));
  unsigned acc = threadIdx.x;
  for (unsigned long i = 0; i < iters; i++) acc = acc * 1664525u + 1013904223u;
  if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

static void probe_tpc_mask(cudaStream_t st, unsigned* d_bits, unsigned* d_sink,
                           const unsigned m[4], unsigned out[8]) {
  cudaMemsetAsync(d_bits, 0, 32, st);
  t_arm = true;
  for (int i = 0; i < 4; i++) t_mask[i] = m[i];
  k_mark_sms<<<2048, 128, 0, st>>>(d_bits, 2000, d_sink);
  cudaMemcpyAsync(out, d_bits, 32, cudaMemcpyDeviceToHost, st);
  cudaStreamSynchronize(st);
}

int main() {
  cudaFree(0);
  uintptr_t* tbl = nullptr;
  cuGetExportTable((const void**)&tbl, &kCbId);
  auto subscribe = (int (*)(uint32_t*, void (*)(void*, int, int, const void*), void*))tbl[3];
  auto enable = (int (*)(uint32_t, uint32_t, int, int))tbl[6];
  uint32_t h = 0;
  subscribe(&h, qmd_cb, nullptr);
  enable(1, h, 0xb, 1);
  enable(1, h, 0xb, 2);

  // Allocate low-VA buffer (< 1 TB) for sibling QMD + CB0
  void* qbuf_h = MAP_FAILED;
  const uint64_t hints[] = {0x400000000ULL, 0x500000000ULL, 0x3000000000ULL, 0x4000000000ULL};
  for (uint64_t hint : hints) {
    void* p = mmap((void*)hint, 1u << 20, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != MAP_FAILED) { qbuf_h = p; break; }
  }
  if (qbuf_h == MAP_FAILED) { perror("mmap"); return 1; }
  memset(qbuf_h, 0, 1u << 20);
  CUdeviceptr qbuf_d = 0;
  cuMemHostRegister(qbuf_h, 1u << 20, CU_MEMHOSTREGISTER_DEVICEMAP);
  cuMemHostGetDevicePointer(&qbuf_d, qbuf_h, 0);
  printf("qbuf_d = %#llx\n", (unsigned long long)qbuf_d);

  unsigned *d_stop, *d_counts, *d_log, *d_scr, *d_sink;
  cudaHostAlloc(&d_stop, 64, cudaHostAllocMapped);
  *d_stop = 0;
  cudaMalloc(&d_counts, 256 * 4); cudaMemset(d_counts, 0, 256 * 4);
  cudaMalloc(&d_log, 256 * 16);   cudaMemset(d_log, 0, 256 * 16);
  cudaMalloc(&d_scr, 4096);
  cudaMalloc(&d_sink, 16384 * 4);

  cudaStream_t s_main, s_side;
  cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking);
  cudaStreamCreateWithFlags(&s_side, cudaStreamNonBlocking);

  // Dynamically probe valid TPC bits -> SM pairs (H100 has 66 valid TPCs across bits 0..83 with holes!)
  unsigned zero_m[4] = {0, 0, 0, 0}, all_sms[8] = {0};
  probe_tpc_mask(s_side, d_scr, d_sink, zero_m, all_sms);
  unsigned lower_m[4] = {~0u, ~0u, ~0u, ~0u};
  unsigned upper_m[4] = {~0u, ~0u, ~0u, ~0u};
  int n_lo_tpcs = 0, n_hi_tpcs = 0;
  for (int b = 0; b < 128; b++) {
    unsigned m[4] = {0, 0, 0, 0}, wo[8] = {0};
    m[b / 32] |= (1u << (b % 32));
    probe_tpc_mask(s_side, d_scr, d_sink, m, wo);
    int sm0 = -1, sm1 = -1;
    for (int sm = 0; sm < 256; sm++) {
      bool had = (all_sms[sm / 32] >> (sm % 32)) & 1u;
      bool now = (wo[sm / 32] >> (sm % 32)) & 1u;
      if (had && !now) {
        if (sm0 < 0) sm0 = sm;
        sm1 = sm;
      }
    }
    if (sm0 >= 0) {
      if (sm1 < 66) { lower_m[b / 32] &= ~(1u << (b % 32)); n_lo_tpcs++; }
      else if (sm0 >= 66 && sm1 < 132) { upper_m[b / 32] &= ~(1u << (b % 32)); n_hi_tpcs++; }
    }
  }
  printf("probed valid TPCs: lower(SM 0..65)=%d, upper(SM 66..131)=%d\n", n_lo_tpcs, n_hi_tpcs);

  // Launch original 1x2 cluster kernel restricted to probed lower 33 TPCs (SMs 0..65)
  t_arm = true;
  for (int i = 0; i < 4; i++) t_mask[i] = lower_m[i];
  t_last_va = 0;
  k_cluster<<<dim3(2, n_lo_tpcs, 1), 32, 0, s_main>>>(d_stop, d_counts, d_log, nullptr);
  uint64_t orig_qmd = t_last_va;
  printf("orig 1x2 cluster QMD = %#llx, word32(GX)=%u, word33(GY/GZ)=%#x, word0=%#x, cb0_sz=%u\n",
         (unsigned long long)orig_qmd, g_saved_qmd[32], g_saved_qmd[33], g_saved_qmd[0],
         (g_saved_qmd[49] >> 19) << 4);

  // Copy clean pre-upload QMD snapshot into low-VA qbuf_h + 0x2000 for safe sibling construction
  memcpy((char*)qbuf_h + 0x2000, g_saved_qmd, sizeof(g_saved_qmd));
  __sync_synchronize();
  unsigned* snap_qmd = (unsigned*)(qbuf_d + 0x2000);

  // Spawn a 1x2 cluster sibling on probed upper 33 TPCs (SMs 66..131) WHILE original is still alive!
  uint4 upper_mask = make_uint4(upper_m[0], upper_m[1], upper_m[2], upper_m[3]);
  unsigned* sib_qmd = (unsigned*)qbuf_d;
  unsigned* sib_cb  = (unsigned*)(qbuf_d + 4096);
  // 4th kernel arg offset in CB0: 0x210 + 3*8 = 0x228
  t_arm = true; t_mask[0] = t_mask[1] = t_mask[2] = t_mask[3] = 0;
  k_make_cluster_sib<<<1, 1, 0, s_side>>>(snap_qmd, sib_qmd, sib_cb, upper_mask, n_hi_tpcs, 0x228);

  t_arm = true; t_mask[0] = t_mask[1] = t_mask[2] = t_mask[3] = 0;
  t_dep = true; t_dep_ptr = (uint32_t)(qbuf_d >> 8);
  k_nop<<<1, 1, 0, s_side>>>(d_scr);

  // Wait for side stream + short delay for sibling CTAs to finish (sib_flag=1 so they exit immediately)
  cudaStreamSynchronize(s_side);
  // Poll until >= 132 CTAs recorded (66 orig + 66 sibling!)
  unsigned h_counts[256] = {0};
  for (int iter = 0; iter < 500; iter++) {
    cudaMemcpyAsync(&h_counts[255], &d_counts[255], 4, cudaMemcpyDeviceToHost, s_side);
    cudaStreamSynchronize(s_side);
    if (h_counts[255] >= 132) break;
  }
  printf("total CTAs entered while orig still spinning: %u (expected 132 = 66 orig + 66 sibling)\n", h_counts[255]);
  *d_stop = 1;
  cudaDeviceSynchronize();

  cudaMemcpy(h_counts, d_counts, 256 * 4, cudaMemcpyDeviceToHost);
  int active_sms = 0, lo_sms = 0, hi_sms = 0, max_per_sm = 0;
  for (int i = 0; i < 132; i++) {
    if (h_counts[i] > 0) {
      active_sms++;
      if (i < 66) lo_sms++; else hi_sms++;
      if ((int)h_counts[i] > max_per_sm) max_per_sm = (int)h_counts[i];
    }
  }
  printf("FINAL: total CTAs=%u, unique SMs hit=%d (lo=%d hi=%d max_per_sm=%d, expected 132/66/66/1!)\n",
         h_counts[255], active_sms, lo_sms, hi_sms, max_per_sm);
  if (h_counts[255] != 132 || active_sms != 132 || lo_sms != 66 || hi_sms != 66 || max_per_sm != 1) {
    fprintf(stderr, "FAIL: cluster sibling did not land cleanly on disjoint 66+66 SMs!\n");
    return 1;
  }
  return 0;
}

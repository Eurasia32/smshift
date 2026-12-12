# smshift

Re-allocate the SMs of a **running** CUDA kernel on NVIDIA Hopper, without relaunching it.

[libsmctrl](#credits) restricts a kernel to a set of TPCs when it is launched. smshift goes further: after launch, it can move a kernel onto more, fewer, or different TPCs while the kernel keeps running. It edits the kernel's QMD (the hardware launch descriptor) and asks the hardware scheduler to dispatch the remaining work again.

> **Status: research prototype.** smshift relies on undocumented driver and hardware behaviour, observed on one machine. A wrong QMD can raise a GPU exception (Xid 13). So far such an exception has only ended the offending process's context. Do not run smshift next to work you cannot afford to lose.

## What it does

- **Launch on a TPC set**: `smshift_launch` / `smshift_arm` sets `TPC_DISABLE_MASK` in the launch's QMD. `smshift_arm_sticky` / `smshift_disarm` apply the mask to every QMD uploaded from the thread in between, e.g. all kernel nodes of a CUDA graph during `cudaGraphUpload`. A grid without a valid mask is dispatched in FIFO order behind masked grids, so work that shares the GPU with a masked grid should get a disjoint mask of its own.
- **Grow / move at runtime**: `smshift_spawn` makes the hardware dispatch another instance of the same launch, on another TPC set. The new instance starts at a chosen `blockIdx` (`GRID_WIDTH_RESUME`) or with its own grid width. It runs from a private copy of the QMD and of the kernel parameters (CB0), so it stays valid after the original instance completes.
- **Shrink at runtime**: the kernel checks an allowed-SM bitmap in device memory, so `smshift_set_allowed` alone makes CTAs on revoked SMs exit.
- **Correct completion**: `smshift_fence` keeps the stream from completing before the work of all instances is done.
- **Topology**: `smshift_valid_tpcs` / `tools/tpcmap` find which mask bits have SMs. The layout has gaps: on H100 SXM, 66 TPCs sit in bits 0..83.

Measured on H100 (details in [docs/design.md](docs/design.md)):
- Growing a running grid from 8 to 32 SMs takes 10-25 µs until the first CTA starts on a new SM.
- In every test, each block did its work exactly once, through repeated grow / shrink / move steps.
- This holds for a Triton persistent GEMM with TMA descriptors (TMA + wgmma) as well as for plain CUDA kernels.

## Requirements

- Compute capability 9.x (Hopper). Only QMD version V04_00 is supported; launches with another QMD layout are left untouched, and calls return `SMSHIFT_ERR_QMD_VERSION`.
- Tested with: H100 80GB HBM3 (SXM module), driver 590.48.01, CUDA 12.6, Linux x86_64. Other drivers may change the internal interfaces used here.
- No root access, no kernel module.
- Python binding (optional): any Python 3 with `ctypes`. The examples need torch and triton (tested with torch 2.9.1 and triton 3.5.1).

## Build and check

```sh
make                 # build/libsmshift.{so,a}, tests, tools, examples
make check           # needs an idle GPU: TPC map + migration tests
```

`CUDA=/path/to/cuda` and `ARCH=sm_90` can be overridden.

Run every program with `CUDA_MODULE_LOADING=EAGER`. With lazy loading, the first launch of a kernel waits for running kernels to finish, which breaks concurrent partitions. The tests and examples set this themselves.

## Using it

### Kernel side

The hardware does not stop an old instance, so the kernel itself has to cooperate:

1. A CTA on an SM outside the allowed bitmap exits without doing work: `if (!smshift_allowed(allowed)) return;`.
2. Work is claimed, so two instances never do the same work. Use either a per-`blockIdx` claim flag, or a persistent loop that pulls work items from a global counter (the tile-scheduler structure of persistent GEMM kernels).
3. Finished work is counted, and the launch is followed by `smshift_fence(stream, d_done, total)`.

With a spawned `grid_width`, `blockIdx.x` can exceed the original grid while `gridDim.x` still reports the original value. Kernels that pull work from a counter do not depend on either.

### Host side (C)

```c
smshift_init(/*sibling=*/true);
int bits[128];
int n = smshift_valid_tpcs(bits, 128);           // usable TPC mask bits

smshift_kernel k;
smshift_launch(stream, (const void*)my_kernel, grid, block, 0, args, bits, 4, &k);  // first 4 TPCs

// later, while it runs: grow onto TPCs 4..19
unsigned sms[8]; smshift_probe_sms(bits, 20, sms);
smshift_spawn_args a = {0};
a.tpcs = bits + 4; a.n = 16;
a.d_maxb = d_maxb; a.margin = 256;              // resume after the highest claimed block
a.allowed_bits = sms; a.d_allowed = d_allowed;  // allow all 20 TPCs
a.silent = true;
smshift_spawn(side_stream, &k, &a);

smshift_fence(stream, d_done, total_blocks);
```

See `tests/test_smshift.cu` for a blockIdx-claim kernel and `examples/pd_demo.cu` for a persistent kernel.

### Python

`python/smshift.py` binds the same API with `ctypes`. It looks for the library in `$SMSHIFT_LIB`, then in `../build/`, then on the system library path. `python/examples/test_triton_gemm.py` runs a persistent Triton GEMM and migrates it while it runs; `triton_kernels.py` shows the kernel-side protocol in Triton.

Interception state is thread-local: `arm()` and the launch it applies to must run on the same thread.

## Examples

- `examples/pd_demo.cu` co-locates a persistent "prefill" kernel and periodic "decode" kernels on one GPU. It compares static partitions with runtime re-allocation (synthetic spin kernels).
- `python/examples/test_triton_gemm.py` migrates a persistent Triton GEMM. Its `migrate` mode with `SMSHIFT_TEST_NO_CB_COPY=1` is the control showing why kernel parameters are copied.
- `python/examples/test_llama8b_pd.py` runs an end-to-end 32-layer Llama-3-8B Prefill+Decode co-location benchmark on closed-source PyTorch cuBLASLt (`nvjet`) GEMMs.

## Closed-source cuBLASLt (`nvjet`) GEMMs

For closed-source Hopper cuBLASLt persistent Cluster GEMMs (`nvjet`, where kernel source cannot be edited), `smshift` provides an `LD_PRELOAD` SASS patcher (`src/nvjet_yield.c` -> `build/libsmshift_nvjet_preload.so`) paired with a Cluster sibling grower (`src/nvjet_grow.cu` -> `build/libsmshift_nvjet.so`), C header (`include/smshift_nvjet.h`), and Python controller (`python/smshift_nvjet.py`).

```sh
make nvjet                                       # build nvjet preload + grow libraries & cluster test
make check-nvjet PYTHON=/path/to/python          # cluster test + Python self-test + 6 reject tests + masked grow
```

```python
from smshift_nvjet import NvjetElastic           # run with LD_PRELOAD=build/libsmshift_nvjet_preload.so

elastic = NvjetElastic(auto_warmup_nvjet=True)
with elastic.thread_mask(0, 66), torch.cuda.stream(s_bg):
    out = F.linear(x, w)
qmd = elastic.last_qmd_va()
res = elastic.grow(s_side, qmd, 66, 132)         # live-grow onto SMs [66, 132)
elastic.shrink(66, 132, qmd_va=qmd)              # live-shrink SMs [66, 132) for this launch
elastic.unshrink(66, 132)
elastic.wait_siblings()
elastic.assert_healthy()
```

Notes for `nvjet` mode:
- Set `NVJET_QUIET=1` to suppress informational `[nvjet_yield]` / `[nvjet_grow]` stderr logs (`NVJET_GROW_DISABLE=1` patches shrink only; `NVJET_YIELD_DISABLE=1` disables patching).
- Launches that may be live-grown must keep SM 0's TPC enabled and must not revoke SM 0 while siblings are in flight (SM 0 is the sole completion waiter; `nvjet_grow_spawn` enforces this and refuses safely with `rc=0`).
- Safety guards include per-kernel `PROGRAM_ADDRESS` binding, 64-slot segregated QMD snapshots, device-side `started_qmd` proof (`0xBAD9`), HBM3 `sib_cb` with `CB0[0xc0]` TMA descriptor relocation, 50 ms GPU wait timeout, and clean `k_empty_sib` noop fallback.

## Hopper PDL QMD Co-Residency & Anti-Pileup (`pdl`)

For Hopper Programmatic Dependent Launch (PDL) chains (including closed-source `cuBLASLt nvjet` producers followed by lightweight consumers such as FlashInfer `silu_and_mul`), `smshift` provides `build/libsmshift_pdl.so` (`include/smshift_pdl.h`, `src/smshift_pdl.{c,map}`, `python/smshift_pdl.py`, `tests/test_pdl_coexist.py`):

- **Latch-exact QMD co-residency & anti-pileup**: matches predecessors via full 32-bit `ARRIVE_AT_LATCH_ID` (`w46`) -> `WAIT_ON_LATCH_ID` (`w47`) under a mutex, computes cluster-aware grid size (`gx * gy * gz * cga_w * cga_h * cga_d`) against queried GPU SM count, aligns consumer SM config (`w19`), and sets consumer shared memory `> C/2` (`<= C`) to prevent Hopper GigaThread CTA pile-up.
- **CUDA Graph reverse-order upload support**: binds consumer 57-bit `PROGRAM_ADDRESS` to its predecessor footprint during forward warmup so Replay-1 reverse topological QMD uploads are patched cleanly with zero misses.
- **Closed-source `nvjet` `PREEXIT@0x40` injection**: verifies the full 128-bit `NOP` instruction (opcode + control bits) before patching and tracks injected/mismatch counts.
- **Stale latch records are rejected**: a latch slot reused after its graph was freed (or by another source) is not matched to the old producer; rejections are counted in `stale_latch_rejected`.
- **Per-thread TPC partition**: `smshift_pdl_set_thread_tpcs(bits, n)` sets `TPC_DISABLE_MASK` on every launch and graph upload of the calling thread (`n = 0` clears), e.g. to give a decode thread and a background thread of one process disjoint TPCs. Both sides should be masked: an unmasked grid is dispatched in FIFO order behind masked ones.
- **Dry-run QMD profiler & versioned cuBLAS/cuBLASLt tracer**: exposes `profile_qmds()` (real QMD V04_00 `tgt_cfg`, `sm_cfg_bytes`, regs, threads, cluster size) and `trace_gemms()` (intercepts versioned `cublasGemmEx` / `cublasLtMatmul` across CUDA 12/13).

```sh
make pdl                                         # build build/libsmshift_pdl.so
make check-pdl PYTHON=/path/to/python            # multi-stream, CUDA Graph, QMD prof & cuBLAS trace tests
```

## Limitations

- Shrinking takes effect at the kernel's next check, e.g. after the current work item.
- The hardware does not isolate partitions completely. Co-located compute-bound kernels on disjoint SMs still share L2, HBM bandwidth and the power budget.
- Ring buffers in the library are reused: 2048 sibling QMDs and 64 parameter templates. A launch that lives through more spawns than that is not supported.
- Only one GPU (device 0 context) has been tested. The `nvjet` control page is registered as portable host memory, so the patched SASS is valid in every context, but multi-GPU use has not been run.
- `nvjet` grow: the original launch's SM 0 waits for in-flight siblings for at most 50 ms (GPU globaltimer), then exits so the stream cannot hang. If that happens the stream may complete before a sibling has written its tiles; `timeout_flag` records it and `NvjetElastic.wait_siblings()` raises. The sibling QMD / CB0 ring has 256 slots without in-use tracking: at most 256 spawns may be in flight.
- The `LD_PRELOAD` libraries interpose `dlsym` to see `cuGetProcAddress` lookups. A `dlsym(RTLD_NEXT, ...)` from another preloaded library resolves relative to smshift's library, so combining them with libraries that rely on `RTLD_NEXT` lookups through `dlsym` is not supported.

## How it works

See [docs/design.md](docs/design.md): the QMD fields used, the launch callbacks, sibling QMDs and parameter templates, and the hardware checks that fail when something is wrong.

## Credits

- The launch interception uses the libcuda debug-callback entry point that **libsmctrl** (Joshua Bakita, UNC) found and documented: J. Bakita and J. H. Anderson, "Hardware Compute Partitioning on NVIDIA GPUs", RTAS 2023. smshift does not contain libsmctrl code.
- QMD field positions come from NVIDIA's [open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) (`classes/compute/clcbc0qmd.h`).

## License

MIT, see [LICENSE](LICENSE).

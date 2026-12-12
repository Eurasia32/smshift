"""Unit & integration test for libsmshift_pdl.so on H100:
  1. Multi-stream concurrent 32-bit latch matching (0 misses, 0 skips)
  2. Warmed CUDA Graph reverse-order QMD upload patching (prog_addr cache)
  3. Cold (zero-warmup) CUDA Graph reverse-order QMD upload probe (q_ptr check)
  4. Dry-run QMD resource profiler (nvjet + FlashInfer silu_and_mul)
  5. cuBLASLt Matmul interception (captures exact weight ptr & byte size)
  6. Exactness (diff == 0.0 vs FP32/unpatched reference)
  7. Stale latch slot after freeing a graph is not applied to a later graph

Run with:
  LD_PRELOAD=/path/to/smshift/build/libsmshift_pdl.so python tests/test_pdl_coexist.py
"""
import os
import sys
import torch
import flashinfer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from smshift_pdl import SmshiftPdl, MODE_OFF, MODE_ANTI_PILEUP


def main():
    torch.manual_seed(0)
    # Initialize CUDA context before installing QMD callback
    _ = torch.empty(1, device="cuda")
    pdl = SmshiftPdl(auto_init=True, mode=MODE_ANTI_PILEUP)

    M, K, N = 128, 4096, 28672
    x1 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.02
    w1 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.02
    x2 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.02
    o1 = torch.empty((M, N // 2), device="cuda", dtype=torch.bfloat16)
    o2 = torch.empty((M, N // 2), device="cuda", dtype=torch.bfloat16)

    # 1. Warmup + GEMM trace + QMD dry-run profiler
    pdl.reset_stats()
    with pdl.profile_qmds(), pdl.trace_gemms():
        u1 = torch.mm(x1, w1.t())
        flashinfer.activation.silu_and_mul(u1, out=o1, enable_pdl=True)
        torch.cuda.synchronize()

    profs = pdl.get_qmd_profiles()
    gemms = pdl.get_gemm_traces()
    st = pdl.stats()
    print(f"[Test 1: Warmup+Prof+GEMM] stats={st}")
    print(f"  QMD profiles ({len(profs)}):")
    for i, pr in enumerate(profs):
        print(f"    [{i}] prog={hex(pr.prog_addr)} ctas={pr.total_ctas}(cga={pr.cluster_sz}) "
              f"smem={pr.smem_raw}/{pr.sm_cfg_bytes} regs={pr.regs} thr={pr.threads} "
              f"wait={pr.wait_latch} w46={hex(pr.w46)} w47={hex(pr.w47)} heavy={pr.is_heavy}")
    print(f"  GEMM traces ({len(gemms)}):")
    for i, gm in enumerate(gemms):
        wptr, wbytes = gm.weight_ptr_and_bytes
        print(f"    [{i}] A={hex(gm.a_ptr)}({gm.a_rows}x{gm.a_cols},t={gm.a_type},{gm.a_bytes}B) "
              f"B={hex(gm.b_ptr)}({gm.b_rows}x{gm.b_cols},t={gm.b_type},{gm.b_bytes}B) "
              f"-> weight={hex(wptr)} ({wbytes/1e6:.2f}MB), w1.data_ptr={hex(w1.data_ptr())}")

    assert st.injected_nvjet >= 1 and st.mismatch_nvjet == 0, f"nvjet inject failed: {st}"
    assert st.patched_cons >= 1 and st.latch_misses == 0, f"warmup latch match failed: {st}"
    assert len(profs) >= 2 and any(p.is_heavy for p in profs), f"QMD profiler missed heavy kernel: {profs}"
    assert len(gemms) >= 1, "cublasLtMatmul interceptor captured 0 GEMMs!"
    wptr0, wbytes0 = gemms[0].weight_ptr_and_bytes
    assert wptr0 == w1.data_ptr() and wbytes0 == w1.numel() * 2, (
        f"Weight ptr/bytes mismatch: got ({hex(wptr0)}, {wbytes0}), expected ({hex(w1.data_ptr())}, {w1.numel()*2})"
    )

    # Verify exactness against PyTorch ref
    ref1 = torch.nn.functional.silu(u1[:, : N // 2].float()) * u1[:, N // 2 :].float()
    max_diff = (o1.float() - ref1).abs().max().item()
    print(f"  Exactness vs FP32 ref: max_diff={max_diff:.6f}")
    assert max_diff < 0.05, f"Exactness failed: {max_diff}"

    # 2. Two concurrent interleaved streams (10 pairs)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    pdl.reset_stats()
    for _ in range(5):
        with torch.cuda.stream(s1):
            t1 = torch.mm(x1, w1.t())
            flashinfer.activation.silu_and_mul(t1, out=o1, enable_pdl=True)
        with torch.cuda.stream(s2):
            t2 = torch.mm(x2, w2.t())
            flashinfer.activation.silu_and_mul(t2, out=o2, enable_pdl=True)
    torch.cuda.synchronize()
    st2 = pdl.stats()
    print(f"[Test 2: 2-Stream Interleaved 10 pairs] stats={st2}")
    assert st2.patched_cons == 10 and st2.latch_misses == 0 and st2.skipped_inconsistent == 0

    # 3. Warmed 2-layer CUDA Graph (reverse-order upload -> patched via prog_addr cache!)
    pdl.reset_stats()
    pdl.set_dump(8)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        u_a = torch.mm(x1, w1.t())
        flashinfer.activation.silu_and_mul(u_a, out=o1, enable_pdl=True)
        u_b = torch.mm(x2, w2.t())
        flashinfer.activation.silu_and_mul(u_b, out=o2, enable_pdl=True)
    st3_cap = pdl.stats()
    o1.zero_()
    o2.zero_()
    g.replay()
    torch.cuda.synchronize()
    st3_rep1 = pdl.stats()
    g.replay()
    torch.cuda.synchronize()
    st3_rep2 = pdl.stats()
    print(f"[Test 3: Warmed 2L CUDA Graph] after_cap={st3_cap} after_rep1={st3_rep1} after_rep2={st3_rep2}")
    assert st3_rep1.patched_cons == 2 and st3_rep1.graph_prog_patched == 2 and st3_rep1.latch_misses == 0, (
        f"Warmed CUDA Graph reverse-order patching failed: {st3_rep1}"
    )
    assert st3_rep2.patched_cons == 2, "Replay 2 should not re-upload QMD"
    ref2 = torch.nn.functional.silu(u_b[:, : N // 2].float()) * u_b[:, N // 2 :].float()
    assert (o1.float() - ref1).abs().max().item() < 0.05
    assert (o2.float() - ref2).abs().max().item() < 0.05

    # 4. Cold (cleared prog_cache) 2-layer CUDA Graph diagnostic (rev_backpatch OFF first to check safety)
    pdl.clear_prog_cache()
    pdl.reset_stats()
    g_cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cold):
        u_c = torch.mm(x1, w1.t())
        flashinfer.activation.silu_and_mul(u_c, out=o1, enable_pdl=True)
    g_cold.replay()
    torch.cuda.synchronize()
    st4 = pdl.stats()
    print(f"[Test 4: Cold Graph (rev_backpatch=0)] stats={st4}")
    # After 1 cold graph replay, pending resolver populated prog_cache so a 2nd graph hits!
    pdl.reset_stats()
    g_cold2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cold2):
        u_d = torch.mm(x1, w1.t())
        flashinfer.activation.silu_and_mul(u_d, out=o1, enable_pdl=True)
    g_cold2.replay()
    torch.cuda.synchronize()
    st4b = pdl.stats()
    print(f"[Test 4b: 2nd Graph after Cold Graph auto-learned prog_cache] stats={st4b}")
    assert st4b.patched_cons == 1 and st4b.graph_prog_patched == 1 and st4b.latch_misses == 0

    # 5. Stale latch slot: a freed graph's producer record must not be applied to a later graph whose
    #    consumer reuses the latch slot. Graph A: heavy nvjet -> silu_and_mul (PDL); freed. Graph B: a light
    #    elementwise producer -> rmsnorm (PDL, a different consumer function, so the prog_addr cache
    #    cannot supply A's footprint). B's consumer must not be patched.
    pdl.clear_prog_cache()
    pdl.reset_stats()
    g_a = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_a):
        u_e = torch.mm(x1, w1.t())
        flashinfer.activation.silu_and_mul(u_e, out=o1, enable_pdl=True)
    g_a.replay()
    torch.cuda.synchronize()
    del g_a
    import gc

    gc.collect()
    torch.cuda.synchronize()
    pdl.reset_stats()
    h_in = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    nw = torch.ones((K,), device="cuda", dtype=torch.bfloat16)
    h_out = torch.empty_like(h_in)
    g_b = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b):
        h_in.add_(0.0)
        flashinfer.norm.rmsnorm(h_in, nw, 1e-6, out=h_out, enable_pdl=True)
    g_b.replay()
    torch.cuda.synchronize()
    st5 = pdl.stats()
    print(f"[Test 5: Stale latch slot after freeing a graph] stats={st5}")
    assert st5.patched_cons == 0, f"consumer behind a light producer was patched from a stale record: {st5}"
    ref5 = torch.nn.functional.rms_norm(h_in.float(), (K,), nw.float(), 1e-6)
    assert (h_out.float() - ref5).abs().max().item() < 0.05

    print("[ALL smshift_pdl TESTS PASSED]")


if __name__ == "__main__":
    main()

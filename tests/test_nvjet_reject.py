"""Negative-path verification for all smshift_nvjet safety guards (Cases A, B1, B2, B3, C, D).

Usage:
    LD_PRELOAD=build/libsmshift_nvjet_preload.so python tests/test_nvjet_reject.py
"""
import os
import sys
import threading
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from smshift_nvjet import NvjetElastic

x = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
w = torch.randn(28672, 4096, device="cuda", dtype=torch.bfloat16)
ref = F.linear(x, w)
torch.cuda.synchronize()

elastic = NvjetElastic()
s_bg = torch.cuda.Stream()
s_side = torch.cuda.Stream()
out = torch.empty((8192, 28672), device="cuda", dtype=torch.bfloat16)

# Case A: Grow AFTER original GEMM already finished -> cur_tile >= total_tiles noop
elastic.clear_last_qmd_va()
with torch.cuda.stream(s_bg):
    torch.matmul(x, w.T, out=out)
orig_qmd = elastic.last_qmd_va()
s_bg.synchronize()
res_a = elastic.grow(s_side, orig_qmd, 66, 132)
print(f"[Case A: post-completion grow] {res_a}")
assert res_a.rc > 0 and not res_a.worked and res_a.add_warps == 0
elastic.assert_healthy()

# Case B1: Same-stream QMD VA wrap-around (64 launches on s_bg) -> host cbid==2 invalidation
v = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
ref_before = elastic.grow_refused_count
with torch.cuda.stream(s_bg):
    for _ in range(64):
        v.add_(1)
s_bg.synchronize()
res_b1 = elastic.grow(s_side, orig_qmd, 66, 132)
ref_after = elastic.grow_refused_count
print(f"[Case B1: same-stream QMD reuse (host)] rc={res_b1.rc}, refused={ref_before}->{ref_after}")
assert res_b1.host_refused and ref_after > ref_before
elastic.assert_healthy()

# Case B2: Deferred GPU-side QMD reuse by non-nvjet -> 0xBAD9 (started_qmd cleared)
elastic.clear_last_qmd_va()
with torch.cuda.stream(s_bg):
    torch.matmul(x, w.T, out=out)
orig_qmd2 = elastic.last_qmd_va()
s_bg.synchronize()
with torch.cuda.stream(s_side):
    torch.cuda._sleep(120_000_000)
box_b2 = [None]
th = threading.Thread(target=lambda: box_b2.__setitem__(0, elastic.grow(s_side, orig_qmd2, 66, 132)))
th.start()
time.sleep(0.005)
with torch.cuda.stream(s_bg):
    for _ in range(64):
        v.add_(1)
s_bg.synchronize()
th.join()
res_b2 = box_b2[0]
print(f"[Case B2: GPU-side QMD reuse (non-nvjet)] {res_b2}")
assert res_b2.rc > 0 and not res_b2.worked and res_b2.race_noop
elastic.assert_healthy()

# Case B3: Deferred GPU-side QMD reuse by alt nvjet variant -> 0xBAD7 (prog_addr / expected_gy)
x_alt = torch.randn(4096, 14336, device="cuda", dtype=torch.bfloat16)
w_alt = torch.randn(4096, 14336, device="cuda", dtype=torch.bfloat16)
out_alt = torch.empty((4096, 4096), device="cuda", dtype=torch.bfloat16)
_ = torch.matmul(x_alt, w_alt.T, out=out_alt)
torch.cuda.synchronize()
elastic.clear_last_qmd_va()
with torch.cuda.stream(s_bg):
    torch.matmul(x, w.T, out=out)
orig_qmd3 = elastic.last_qmd_va()
s_bg.synchronize()
with torch.cuda.stream(s_side):
    torch.cuda._sleep(120_000_000)
box_b3 = [None]
th3 = threading.Thread(target=lambda: box_b3.__setitem__(0, elastic.grow(s_side, orig_qmd3, 66, 132)))
th3.start()
time.sleep(0.005)
reused = False
with torch.cuda.stream(s_bg):
    for _ in range(64):
        elastic.clear_last_qmd_va()
        torch.matmul(x_alt, w_alt.T, out=out_alt)
        if elastic.last_qmd_va() == orig_qmd3:
            reused = True
            break
s_bg.synchronize()
th3.join()
res_b3 = box_b3[0]
print(f"[Case B3: GPU-side QMD reuse (alt nvjet)] reused={reused}, {res_b3}")
assert reused and res_b3.rc > 0 and not res_b3.worked and res_b3.race_noop
elastic.assert_healthy()

# Case C: SM 0 TPC disabled -> host refuses (rc=0)
elastic.clear_last_qmd_va()
with elastic.thread_mask(66, 132), torch.cuda.stream(s_bg):
    torch.matmul(x, w.T, out=out)
hi_qmd = elastic.last_qmd_va()
res_c = elastic.grow(s_side, hi_qmd, 0, 66)
s_bg.synchronize()
print(f"[Case C: SM 0 TPC disabled] rc={res_c.rc}, exact={torch.equal(out, ref)}")
assert res_c.host_refused and torch.equal(out, ref)
elastic.assert_healthy()

# Case D: Unstarted target GEMM queued behind sleep -> GPU 0xBAD9 (started_qmd proof)
with torch.cuda.stream(s_bg):
    torch.cuda._sleep(80_000_000)
    elastic.clear_last_qmd_va()
    torch.matmul(x, w.T, out=out)
queued_qmd = elastic.last_qmd_va()
res_d = elastic.grow(s_side, queued_qmd, 66, 132)
s_bg.synchronize()
print(f"[Case D: unstarted GEMM (started_qmd)] {res_d}, exact={torch.equal(out, ref)}")
assert res_d.rc > 0 and res_d.not_started and not res_d.worked and torch.equal(out, ref)
elastic.assert_healthy()

print("ALL 6 NEGATIVE REJECTION TESTS (A, B1, B2, B3, C, D) PASSED!")

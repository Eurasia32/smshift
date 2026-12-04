"""10-round interleaved masked 2-wave nvjet live-grow benchmark & exactness test.

Usage:
    LD_PRELOAD=build/libsmshift_nvjet_preload.so python tests/test_nvjet_masked_grow.py
"""
import os
import statistics
import sys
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
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

for _ in range(2):
    with torch.cuda.stream(s_bg):
        torch.matmul(x, w.T, out=out)
s_bg.synchronize()

t_full, t_mask, t_grow = [], [], []
for rep in range(10):
    elastic.assert_healthy()

    with torch.cuda.stream(s_bg):
        e0.record(s_bg); torch.matmul(x, w.T, out=out); e1.record(s_bg)
    s_bg.synchronize()
    assert torch.equal(out, ref)
    ms_full = e0.elapsed_time(e1)
    t_full.append(ms_full)

    with elastic.thread_mask(0, 66), torch.cuda.stream(s_bg):
        e0.record(s_bg); torch.matmul(x, w.T, out=out); e1.record(s_bg)
    s_bg.synchronize()
    assert torch.equal(out, ref)
    ms_mask = e0.elapsed_time(e1)
    t_mask.append(ms_mask)

    out.zero_()
    elastic.clear_last_qmd_va()
    torch.cuda.synchronize()
    with elastic.thread_mask(0, 66), torch.cuda.stream(s_bg):
        e0.record(s_bg); torch.matmul(x, w.T, out=out); e1.record(s_bg)
    qmd = elastic.last_qmd_va()
    time.sleep(0.0005)
    res = elastic.grow(s_side, qmd, 66, 132)
    s_bg.synchronize()
    elastic.wait_siblings()
    elastic.assert_healthy()
    exact = bool(torch.equal(out, ref))
    ms_grow = e0.elapsed_time(e1)
    t_grow.append(ms_grow)
    print(f"  rep {rep}: full132={ms_full:.3f} ms | mask66={ms_mask:.3f} ms | grow={ms_grow:.3f} ms, "
          f"exact={exact}, clusters={res.actual_clusters}, sib_base={res.code_str}/{res.detail1}")
    assert res.worked and exact and not res.hard_bad

mf, sf = statistics.mean(t_full), statistics.stdev(t_full)
mm, sm = statistics.mean(t_mask), statistics.stdev(t_mask)
mg, sg = statistics.mean(t_grow), statistics.stdev(t_grow)
print(f"SUMMARY (10 interleaved reps, valid_tpcs={elastic.valid_tpcs}): "
      f"full132={mf:.3f}±{sf:.3f} ms | mask66={mm:.3f}±{sm:.3f} ms | "
      f"grow={mg:.3f}±{sg:.3f} ms (vs mask66: {(mg/mm - 1)*100:+.1f}%, vs full132: {(mg/mf - 1)*100:+.1f}%)")

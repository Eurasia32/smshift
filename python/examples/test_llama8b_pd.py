"""End-to-end H100 Llama-3-8B (32-layer, bf16, real distinct layer weights + SDPA)
Prefill + Decode co-location verification and interleaved benchmark using smshift_nvjet.

Usage (from smshift/ root):
  1. Generate unpatched reference outputs (NO LD_PRELOAD):
       python python/examples/test_llama8b_pd.py --gen-ref
  2. Run deterministic MATH-SDPA bit-exactness verification (Prefill AND Decode exact=True):
       LD_PRELOAD=build/libsmshift_nvjet_preload.so python python/examples/test_llama8b_pd.py --verify-math
  3. Run interleaved multi-round benchmark (30 Prefills & >=200 Decode steps per mode):
       LD_PRELOAD=build/libsmshift_nvjet_preload.so python python/examples/test_llama8b_pd.py --bench-interleaved
"""
import math
import os
import sys
import threading
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smshift_nvjet import NvjetElastic

LAYERS = 32
HIDDEN = 4096
INTER = 14336
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
PREFILL_SEQ = 8192
DECODE_B = 16
DECODE_CTX = 4096

REF_PREF = "/tmp/ref_llama8b_pref.pt"
REF_DEC_WORKER = "/tmp/ref_llama8b_dec_worker.pt"
REF_PREF_MATH = "/tmp/ref_llama8b_pref_math.pt"
REF_DEC_MATH = "/tmp/ref_llama8b_dec_math.pt"

USE_MATH_SDPA = ("--verify-math" in sys.argv)


def set_global_sdpa_math(enable_math_only):
    if enable_math_only:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    else:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)


if USE_MATH_SDPA:
    set_global_sdpa_math(True)


def rms_norm(x, w, eps=1e-5):
    v = x.float().pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(v + eps).to(x.dtype)) * w


class LlamaLayer:
    def __init__(self, gen):
        def W(out_f, in_f):
            return (torch.randn((out_f, in_f), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02)
        self.ln1 = torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16)
        self.ln2 = torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16)
        self.wqkv = W(HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM, HIDDEN)
        self.wo = W(HIDDEN, HIDDEN)
        self.wgu = W(2 * INTER, HIDDEN)
        self.wd = W(HIDDEN, INTER)

    def forward_prefill(self, x, lin_fn=None):
        lin = lin_fn if lin_fn is not None else F.linear
        h = rms_norm(x, self.ln1)
        qkv = lin(h, self.wqkv)
        q, k, v = qkv.split([HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM], dim=-1)
        S = x.shape[0]
        q = q.view(1, S, HEADS, HEAD_DIM).transpose(1, 2)
        k = k.view(1, S, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = v.view(1, S, KV_HEADS, HEAD_DIM).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        attn = attn.transpose(1, 2).contiguous().view(S, HIDDEN)
        x = x + lin(attn, self.wo)
        h2 = rms_norm(x, self.ln2)
        gu = lin(h2, self.wgu)
        g, u = gu.chunk(2, dim=-1)
        return x + lin(F.silu(g) * u, self.wd)

    def forward_decode(self, x, k_cache, v_cache):
        h = rms_norm(x, self.ln1)
        qkv = F.linear(h, self.wqkv)
        q, _, _ = qkv.split([HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM], dim=-1)
        B = x.shape[0]
        q = q.view(B, 1, HEADS, HEAD_DIM).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k_cache, v_cache, is_causal=False, enable_gqa=True)
        attn = attn.transpose(1, 2).contiguous().view(B, HIDDEN)
        x = x + F.linear(attn, self.wo)
        h2 = rms_norm(x, self.ln2)
        gu = F.linear(h2, self.wgu)
        g, u = gu.chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, self.wd)


gen = torch.Generator(device="cuda").manual_seed(0)
layers = [LlamaLayer(gen) for _ in range(LAYERS)]
x_pref_in = torch.randn((PREFILL_SEQ, HIDDEN), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
x_dec_in = torch.randn((DECODE_B, HIDDEN), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
kv_k = [torch.randn((DECODE_B, KV_HEADS, DECODE_CTX, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(LAYERS)]
kv_v = [torch.randn((DECODE_B, KV_HEADS, DECODE_CTX, HEAD_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(LAYERS)]


def run_prefill_pass(lin_fn=None):
    x = x_pref_in
    for lyr in layers:
        x = lyr.forward_prefill(x, lin_fn=lin_fn)
    return x


def run_decode_pass():
    x = x_dec_in
    for i, lyr in enumerate(layers):
        x = lyr.forward_decode(x, kv_k[i], kv_v[i])
    return x


def run_in_worker_stream(fn, priority=0):
    box = {}
    s = torch.cuda.Stream(priority=priority)
    def _w():
        with torch.no_grad():
            with torch.cuda.stream(s):
                _ = fn()
            s.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(s):
                out = fn()
            s.synchronize()
            box["ms"] = (time.perf_counter() - t0) * 1e3
            box["out"] = out.cpu()
    th = threading.Thread(target=_w)
    th.start(); th.join()
    return box["out"], box["ms"]


if "--gen-ref" in sys.argv:
    with torch.no_grad():
        set_global_sdpa_math(False)
        rp, tp = run_in_worker_stream(run_prefill_pass, priority=0)
        rd, td = run_in_worker_stream(run_decode_pass, priority=-1)
        rd2, _ = run_in_worker_stream(run_decode_pass, priority=-1)
        set_global_sdpa_math(True)
        rp_m, tp_m = run_in_worker_stream(run_prefill_pass, priority=0)
        rd_m, td_m = run_in_worker_stream(run_decode_pass, priority=-1)
        torch.save(rp, REF_PREF)
        torch.save(rd, REF_DEC_WORKER)
        torch.save(rp_m, REF_PREF_MATH)
        torch.save(rd_m, REF_DEC_MATH)
        diff_w = float((rd.float() - rd2.float()).abs().max().item())
        print(f"UNPATCHED SOLO (worker-stream): Prefill={tp:.2f} ms, Decode={td:.2f} ms "
              f"(repeat max_diff={diff_w:.4e}) | MATH-SDPA: Prefill={tp_m:.2f} ms, Decode={td_m:.2f} ms",
              flush=True)
    raise SystemExit(0)

# Warmup all Prefill and Decode nvjet cubins before binding controller
with torch.no_grad():
    _ = run_prefill_pass()
    _ = run_decode_pass()
torch.cuda.synchronize()

elastic = NvjetElastic()
ref_pref = torch.load(REF_PREF_MATH if USE_MATH_SDPA else REF_PREF).cuda()
ref_dec = torch.load(REF_DEC_MATH if USE_MATH_SDPA else REF_DEC_WORKER).cuda()

s_pref = torch.cuda.Stream(priority=0)
s_dec = torch.cuda.Stream(priority=-1)
s_side = torch.cuda.Stream(priority=-1)

elastic.reset_ctrl()
op_cpu, solo_pref_ms = run_in_worker_stream(run_prefill_pass, priority=0)
od_cpu, solo_dec_ms = run_in_worker_stream(run_decode_pass, priority=-1)
op, od = op_cpu.cuda(), od_cpu.cuda()
solo_pref_exact = bool(torch.equal(op, ref_pref))
solo_dec_exact = bool(torch.equal(od, ref_dec))
solo_dec_diff = float((od.float() - ref_dec.float()).abs().max().item())
print(f"Patched SOLO ({'MATH-SDPA' if USE_MATH_SDPA else 'default-SDPA'}, valid_tpcs={elastic.valid_tpcs}): "
      f"Prefill={solo_pref_ms:.2f} ms (exact={solo_pref_exact}), "
      f"Decode={solo_dec_ms:.2f} ms (exact={solo_dec_exact}, max_diff={solo_dec_diff:.4e})", flush=True)
solo_dec_ok = solo_dec_exact if USE_MATH_SDPA else (solo_dec_diff <= 2.0)
if not solo_pref_exact or not solo_dec_ok:
    sys.exit(1)
elastic.assert_healthy()


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = min(len(sorted_vals) - 1, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1)
    return sorted_vals[max(0, k)]


def run_pd_round(mode, dec_sms=66, decode_period_ms=60.0, n_prefills=2):
    sm_lo = 132 - dec_sms
    elastic.reset_ctrl()
    elastic.clear_prefill_qmd_va()
    torch.cuda.synchronize()

    state = {
        "decode_active": False, "stop": False,
        "pref_times": [], "dec_times": [],
        "pref_exact": True, "dec_exact": True, "dec_maxdiff": 0.0,
        "grows": 0, "grow_work": 0, "grow_not_started": 0, "grow_race_noop": 0,
        "grow_hard_bad": 0, "shrinks": 0,
        "active_nvjet_qmd": 0, "active_can_grow": False, "timeout_err": False,
    }
    refused_before = elastic.grow_refused_count
    gemm_lock = threading.Lock()
    warmup_lock = threading.Lock()
    start_barrier = threading.Barrier(2)

    def prefill_worker():
        elastic.set_prefill_thread(True)
        if mode == "static_split":
            elastic.set_thread_mask(0, sm_lo)
        else:
            elastic.clear_thread_mask()

        with warmup_lock:
            with torch.no_grad(), torch.cuda.stream(s_pref):
                _ = run_prefill_pass()
            s_pref.synchronize()

        def paced_linear(inp, weight):
            flops = int(inp.shape[0]) * int(weight.shape[0]) * int(weight.shape[1])
            is_long_gemm = flops >= (PREFILL_SEQ * HIDDEN * INTER)
            with gemm_lock:
                if mode in ("elastic_shrink", "elastic_shrink_grow"):
                    if state["decode_active"]:
                        elastic.set_thread_mask(0, sm_lo)
                    else:
                        elastic.clear_thread_mask()
                elastic.clear_prefill_qmd_va()
                out = F.linear(inp, weight)
                pqmd = elastic.prefill_qmd_va()
                state["active_nvjet_qmd"] = pqmd
                state["active_can_grow"] = bool(pqmd and is_long_gemm)
            s_pref.synchronize()
            with gemm_lock:
                state["active_nvjet_qmd"] = 0
                state["active_can_grow"] = False
                try:
                    elastic.wait_siblings(timeout_s=1.0)
                except Exception:
                    state["timeout_err"] = True
                    state["stop"] = True
                    raise
            return out

        lin_fn = paced_linear if mode in ("elastic_shrink", "elastic_shrink_grow") else None
        start_barrier.wait()
        with torch.no_grad():
            for _ in range(n_prefills):
                if state["stop"]:
                    break
                t0 = time.perf_counter()
                with torch.cuda.stream(s_pref):
                    out_p = run_prefill_pass(lin_fn=lin_fn)
                s_pref.synchronize()
                state["pref_times"].append((time.perf_counter() - t0) * 1e3)
                state["pref_exact"] = state["pref_exact"] and bool(torch.equal(out_p, ref_pref))
        state["stop"] = True
        elastic.clear_thread_mask()
        elastic.set_prefill_thread(False)

    def decode_worker():
        elastic.set_prefill_thread(False)
        if mode in ("static_split", "elastic_shrink", "elastic_shrink_grow"):
            elastic.set_thread_mask(sm_lo, 132)
        else:
            elastic.clear_thread_mask()

        with warmup_lock:
            with torch.no_grad(), torch.cuda.stream(s_dec):
                _ = run_decode_pass()
            s_dec.synchronize()

        start_barrier.wait()
        time.sleep(0.020)
        with torch.no_grad():
            while not state["stop"]:
                t_step_start = time.perf_counter()
                with gemm_lock:
                    state["decode_active"] = True
                    if mode in ("elastic_shrink", "elastic_shrink_grow"):
                        pqmd = state["active_nvjet_qmd"]
                        if pqmd and not s_pref.query():
                            elastic.shrink(sm_lo, 132, qmd_va=pqmd)
                            state["shrinks"] += 1

                with torch.cuda.stream(s_dec):
                    out_d = run_decode_pass()
                s_dec.synchronize()
                state["dec_times"].append((time.perf_counter() - t_step_start) * 1e3)
                eq_d = bool(torch.equal(out_d, ref_dec))
                state["dec_exact"] = state["dec_exact"] and eq_d
                if not eq_d:
                    dd = float((out_d.float() - ref_dec.float()).abs().max().item())
                    state["dec_maxdiff"] = max(state["dec_maxdiff"], dd)

                with gemm_lock:
                    state["decode_active"] = False
                    if mode in ("elastic_shrink", "elastic_shrink_grow"):
                        elastic.unshrink(sm_lo, 132)
                        if mode == "elastic_shrink_grow" and state["active_can_grow"] and not s_pref.query():
                            res = elastic.grow(s_side, state["active_nvjet_qmd"], sm_lo, 132)
                            if res.rc > 0:
                                state["grows"] += 1
                                if res.hard_bad:
                                    state["grow_hard_bad"] += 1
                                    state["stop"] = True
                                elif res.not_started:
                                    state["grow_not_started"] += 1
                                elif res.race_noop:
                                    state["grow_race_noop"] += 1
                                elif res.worked:
                                    state["grow_work"] += 1

                rem = (decode_period_ms / 1e3) - (time.perf_counter() - t_step_start)
                if rem > 0 and not state["stop"]:
                    time.sleep(rem)
        elastic.clear_thread_mask()

    t1 = threading.Thread(target=prefill_worker)
    t2 = threading.Thread(target=decode_worker)
    t1.start(); t2.start()
    t1.join(); t2.join()
    torch.cuda.synchronize()

    state["refused"] = elastic.grow_refused_count - refused_before
    dec_ok = state["dec_exact"] if USE_MATH_SDPA else (state["dec_maxdiff"] <= 2.0)
    if (elastic.timeout_flag != 0 or elastic.active_sib != 0 or
            not state["pref_exact"] or not dec_ok or
            state["timeout_err"] or state["grow_hard_bad"] > 0):
        print(f"FAIL [{mode} decSM={dec_sms}]: P_exact={state['pref_exact']} D_exact={state['dec_exact']} "
              f"D_diff={state['dec_maxdiff']:.4e} act={elastic.active_sib} tmo={elastic.timeout_flag}",
              file=sys.stderr)
        sys.exit(1)
    return state


def print_summary(label, st):
    pt = st["pref_times"]
    p_mean = sum(pt) / len(pt)
    p_std = math.sqrt(sum((x - p_mean) ** 2 for x in pt) / max(1, len(pt) - 1)) if len(pt) > 1 else 0.0
    ds = sorted(st["dec_times"])
    print(f"  [{label:28s}] Prefill={p_mean:6.1f}±{p_std:4.1f} ms ({p_mean/solo_pref_ms:.2f}x, nP={len(pt):2d}) | "
          f"Decode p50={percentile(ds,50):5.2f} p95={percentile(ds,95):5.2f} p99={percentile(ds,99):5.2f} "
          f"max={ds[-1]:5.2f} ms (nD={len(ds):3d}) | "
          f"shr={st['shrinks']:3d} grw={st['grows']:3d}(work={st['grow_work']:3d},bad9={st['grow_not_started']:2d},"
          f"race={st['grow_race_noop']:2d},ref={st['refused']:2d}) | "
          f"P_exact={st['pref_exact']} D_exact={st['dec_exact']} D_diff={st['dec_maxdiff']:.2e} "
          f"act={elastic.active_sib} tmo={elastic.timeout_flag}", flush=True)


def merge_stats(acc, st):
    acc["pref_times"].extend(st["pref_times"])
    acc["dec_times"].extend(st["dec_times"])
    acc["pref_exact"] = acc["pref_exact"] and st["pref_exact"]
    acc["dec_exact"] = acc["dec_exact"] and st["dec_exact"]
    acc["dec_maxdiff"] = max(acc["dec_maxdiff"], st["dec_maxdiff"])
    for k in ("shrinks", "grows", "grow_work", "grow_not_started", "grow_race_noop", "grow_hard_bad", "refused"):
        acc[k] += st[k]


configs = [
    ("no_preempt", 66), ("static_split", 66), ("elastic_shrink", 66), ("elastic_shrink_grow", 66),
    ("static_split", 32), ("elastic_shrink", 32), ("elastic_shrink_grow", 32),
]

if "--verify-math" in sys.argv:
    print("\n=== Deterministic MATH-SDPA Exactness Verification ===", flush=True)
    for mode, dsms in configs:
        print_summary(f"{mode} decSM={dsms}", run_pd_round(mode, dec_sms=dsms, decode_period_ms=180.0, n_prefills=1))
    print("ALL 7 MODES BIT-EXACT ON BOTH PREFILL AND DECODE!", flush=True)
    raise SystemExit(0)

if "--bench-interleaved" in sys.argv:
    rounds, pref_per_round = 6, 5
    agg = {c: {"pref_times": [], "dec_times": [], "pref_exact": True, "dec_exact": True, "dec_maxdiff": 0.0,
               "shrinks": 0, "grows": 0, "grow_work": 0, "grow_not_started": 0, "grow_race_noop": 0,
               "grow_hard_bad": 0, "refused": 0} for c in configs}
    for r in range(rounds):
        order = configs[r % len(configs):] + configs[:r % len(configs)]
        print(f"--- Round {r+1}/{rounds} ---", flush=True)
        for cfg in order:
            st = run_pd_round(cfg[0], dec_sms=cfg[1], decode_period_ms=60.0, n_prefills=pref_per_round)
            merge_stats(agg[cfg], st)
            print_summary(f"R{r+1} {cfg[0]} d={cfg[1]}", st)
    print("\n=== AGGREGATED RESULTS ===", flush=True)
    for cfg in configs:
        print_summary(f"{cfg[0]} decSM={cfg[1]}", agg[cfg])
    raise SystemExit(0)

print("\n=== Quick Llama-3-8B PD Sanity Run (2 prefills/mode, period=60ms) ===", flush=True)
for mode, dsms in configs:
    print_summary(f"{mode} decSM={dsms}", run_pd_round(mode, dec_sms=dsms, decode_period_ms=60.0, n_prefills=2))

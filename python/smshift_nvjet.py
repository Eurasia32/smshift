"""ctypes binding for closed-source cuBLASLt sm_90 nvjet elastic SM shrink/grow
(see include/smshift_nvjet.h).

Requires the process to be launched with:
    LD_PRELOAD=/path/to/build/libsmshift_nvjet_preload.so python your_script.py

The grow helper library is looked up in:
    1. $SMSHIFT_NVJET_LIB
    2. ../build/libsmshift_nvjet.so relative to this file
    3. libsmshift_nvjet.so / libnvjet_grow.so on the system library path

Quickstart:
    from smshift_nvjet import NvjetElastic

    elastic = NvjetElastic(auto_warmup_nvjet=True)
    with elastic.thread_mask(0, 66):
        out = F.linear(x, w)
    qmd = elastic.last_qmd_va()
    res = elastic.grow(side_stream, qmd, 66, 132)
    elastic.shrink(66, 132, qmd_va=qmd)
    elastic.unshrink(66, 132)
    elastic.wait_siblings()
    elastic.assert_healthy()
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
from dataclasses import dataclass
import os
import time
from typing import Dict, Optional, Tuple


@dataclass
class GrowResult:
    rc: int
    code0: int
    detail1: int
    detail2: int
    add_warps: int
    actual_clusters: int
    warps_per_cta: int

    @property
    def host_refused(self) -> bool:
        return self.rc == 0

    @property
    def worked(self) -> bool:
        return self.rc > 0 and self.actual_clusters > 0

    @property
    def not_started(self) -> bool:
        return self.code0 == 0xBAD9

    @property
    def race_noop(self) -> bool:
        return self.code0 in (0xBAD2, 0xBAD3, 0xBAD5, 0xBAD6, 0xBAD7, 0xBAD8, 0xBAD9)

    @property
    def hard_bad(self) -> bool:
        return self.code0 in (0xBAD1, 0xBAD4)

    @property
    def code_str(self) -> str:
        return hex(self.code0) if 0xBAD0 <= self.code0 <= 0xBADF else str(self.code0)


def _find_grow_lib(explicit_path: Optional[str] = None) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        explicit_path,
        os.environ.get("SMSHIFT_NVJET_LIB"),
        os.path.join(here, "..", "build", "libsmshift_nvjet.so"),
        os.path.join(here, "libnvjet_grow.so"),
        ctypes.util.find_library("smshift_nvjet"),
    ]
    for c in candidates:
        if c and (os.path.exists(c) or not os.path.dirname(c)):
            return c
    raise OSError(
        "libsmshift_nvjet.so not found; build it with `make nvjet` or set SMSHIFT_NVJET_LIB"
    )


class NvjetElastic:
    """High-level controller for libsmshift_nvjet_preload.so + libsmshift_nvjet.so."""

    def __init__(self, grow_lib_path: Optional[str] = None, auto_warmup_nvjet: bool = False):
        self._ylib = ctypes.CDLL(None)
        try:
            self._ylib.nvjet_ctrl_ptr.restype = ctypes.c_void_p
        except AttributeError as exc:
            raise RuntimeError(
                "libsmshift_nvjet_preload.so symbols not found in process. "
                "Launch with LD_PRELOAD=/path/to/build/libsmshift_nvjet_preload.so"
            ) from exc

        self._ylib.nvjet_log_ptr.restype = ctypes.c_void_p
        self._ylib.nvjet_active_sib_ptr.restype = ctypes.c_void_p
        self._ylib.nvjet_timeout_flag_ptr.restype = ctypes.c_void_p
        self._ylib.nvjet_started_qmd_ptr.restype = ctypes.c_void_p
        self._ylib.nvjet_ctrl_dp.restype = ctypes.c_uint64
        self._ylib.nvjet_last_qmd_va.restype = ctypes.c_uint64
        self._ylib.nvjet_prefill_qmd_va.restype = ctypes.c_uint64
        self._ylib.nvjet_prefill_was_masked.restype = ctypes.c_int
        self._ylib.nvjet_grow_refused_count.restype = ctypes.c_uint32
        self._ylib.nvjet_set_thread_mask.argtypes = [
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
        ]
        self._ylib.nvjet_set_prefill_thread.argtypes = [ctypes.c_int]

        self._glib = ctypes.CDLL(_find_grow_lib(grow_lib_path))
        self._glib.nvjet_grow_init.restype = ctypes.c_int
        self._glib.nvjet_grow_tpc_mask_for_sms.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)
        ]
        self._glib.nvjet_grow_tpc_mask_for_sms.restype = ctypes.c_int
        self._glib.nvjet_grow_spawn.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)
        ]
        self._glib.nvjet_grow_spawn.restype = ctypes.c_int

        if auto_warmup_nvjet:
            import torch
            a = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
            _ = torch.matmul(a, a.T)
            torch.cuda.synchronize()

        self.valid_tpcs: int = int(self._glib.nvjet_grow_init())
        if self.valid_tpcs <= 0:
            raise RuntimeError(f"nvjet_grow_init() failed (rc={self.valid_tpcs})")

        self._mask_cache: Dict[Tuple[int, int], Tuple[int, Tuple[int, int, int, int]]] = {}
        self._ctrl = None
        self._log = None
        self._active_sib = None
        self._timeout_flag = None
        self._started_qmd = None
        self._act_dp: int = 0
        self._try_bind_ctrl()

    def _try_bind_ctrl(self) -> bool:
        if self._ctrl is not None:
            return True
        ptr = self._ylib.nvjet_ctrl_ptr()
        dp = int(self._ylib.nvjet_ctrl_dp())
        if not ptr or not dp:
            return False
        self._ctrl = (ctypes.c_uint64 * 256).from_address(ptr)
        self._log = (ctypes.c_uint64 * 256).from_address(self._ylib.nvjet_log_ptr())
        self._active_sib = ctypes.c_int32.from_address(self._ylib.nvjet_active_sib_ptr())
        self._timeout_flag = ctypes.c_uint32.from_address(self._ylib.nvjet_timeout_flag_ptr())
        self._started_qmd = (ctypes.c_uint64 * 256).from_address(self._ylib.nvjet_started_qmd_ptr())
        self._act_dp = dp + 0x2000
        return True

    def _require_ctrl(self) -> None:
        if not self._try_bind_ctrl():
            raise RuntimeError(
                "Control page not mapped yet: run at least one cuBLASLt GEMM "
                "(or pass auto_warmup_nvjet=True) first."
            )

    @property
    def active_sib(self) -> int:
        return int(self._active_sib.value) if self._try_bind_ctrl() else 0

    @property
    def timeout_flag(self) -> int:
        return int(self._timeout_flag.value) if self._try_bind_ctrl() else 0

    @property
    def grow_refused_count(self) -> int:
        return int(self._ylib.nvjet_grow_refused_count())

    def assert_healthy(self) -> None:
        if self._try_bind_ctrl():
            if self._active_sib.value != 0 or self._timeout_flag.value != 0:
                raise RuntimeError(
                    f"Unhealthy nvjet state: active_sib={self._active_sib.value}, "
                    f"timeout_flag={self._timeout_flag.value}"
                )

    def reset_ctrl(self) -> None:
        self._require_ctrl()
        self.assert_healthy()
        for i in range(256):
            self._ctrl[i] = 0
            self._log[i] = 0

    def tpc_mask(self, sm_lo: int, sm_hi: int) -> Tuple[int, Tuple[int, int, int, int]]:
        key = (int(sm_lo), int(sm_hi))
        res = self._mask_cache.get(key)
        if res is None:
            m = (ctypes.c_uint32 * 4)()
            n = int(self._glib.nvjet_grow_tpc_mask_for_sms(sm_lo, sm_hi, m))
            res = (n, (int(m[0]), int(m[1]), int(m[2]), int(m[3])))
            self._mask_cache[key] = res
        return res

    def set_thread_mask(self, sm_lo: int, sm_hi: int) -> int:
        n, m = self.tpc_mask(sm_lo, sm_hi)
        self._ylib.nvjet_set_thread_mask(1, m[0], m[1], m[2], m[3])
        return n

    def clear_thread_mask(self) -> None:
        self._ylib.nvjet_set_thread_mask(0, 0, 0, 0, 0)

    @contextlib.contextmanager
    def thread_mask(self, sm_lo: int, sm_hi: int):
        n = self.set_thread_mask(sm_lo, sm_hi)
        try:
            yield n
        finally:
            self.clear_thread_mask()

    def set_prefill_thread(self, enabled: bool) -> None:
        self._ylib.nvjet_set_prefill_thread(1 if enabled else 0)

    def last_qmd_va(self) -> int:
        return int(self._ylib.nvjet_last_qmd_va())

    def clear_last_qmd_va(self) -> None:
        self._ylib.nvjet_clear_last_qmd_va()

    def prefill_qmd_va(self) -> int:
        return int(self._ylib.nvjet_prefill_qmd_va())

    def prefill_was_masked(self) -> bool:
        return bool(self._ylib.nvjet_prefill_was_masked())

    def clear_prefill_qmd_va(self) -> None:
        self._ylib.nvjet_clear_prefill_qmd_va()

    def shrink(self, sm_lo: int, sm_hi: int, qmd_va: int = 1) -> None:
        """Revoke SMs in [sm_lo, sm_hi) for a specific launch qmd_va (or wildcard 1)."""
        self._require_ctrl()
        val = int(qmd_va)
        for sm in range(sm_lo, sm_hi):
            self._ctrl[sm] = val

    def unshrink(self, sm_lo: int, sm_hi: int) -> None:
        self._require_ctrl()
        for sm in range(sm_lo, sm_hi):
            self._ctrl[sm] = 0

    def grow(self, side_stream, qmd_va: int, sm_lo: int, sm_hi: int, sync_dbg: bool = True) -> GrowResult:
        """Spawn Cluster siblings onto [sm_lo, sm_hi) for running launch qmd_va."""
        self._require_ctrl()
        stream_ptr = side_stream.cuda_stream if hasattr(side_stream, "cuda_stream") else int(side_stream)
        dbg = (ctypes.c_uint32 * 6)() if sync_dbg else None
        rc = int(self._glib.nvjet_grow_spawn(
            ctypes.c_void_p(stream_ptr), int(qmd_va), int(sm_lo), int(sm_hi), self._act_dp, dbg
        ))
        if dbg is not None:
            return GrowResult(
                rc=rc, code0=int(dbg[0]), detail1=int(dbg[1]), detail2=int(dbg[2]),
                add_warps=int(dbg[3]), actual_clusters=int(dbg[4]), warps_per_cta=int(dbg[5]),
            )
        return GrowResult(rc=rc, code0=0, detail1=0, detail2=0, add_warps=0, actual_clusters=0, warps_per_cta=0)

    def wait_siblings(self, timeout_s: float = 1.0) -> None:
        if not self._try_bind_ctrl():
            return
        t0 = time.perf_counter()
        while self._active_sib.value > 0:
            if (time.perf_counter() - t0) > timeout_s:
                raise TimeoutError(
                    f"active_sib wait timeout ({timeout_s}s): active_sib={self._active_sib.value}, "
                    f"timeout_flag={self._timeout_flag.value}"
                )
            time.sleep(0.0001)
        if self._timeout_flag.value != 0:
            raise RuntimeError(f"GPU sibling wait hit 50 ms timeout (timeout_flag={self._timeout_flag.value})")


if __name__ == "__main__":
    import torch
    import torch.nn.functional as F

    x = torch.randn((8192, 4096), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((28672, 4096), device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x, w)
    torch.cuda.synchronize()

    elastic = NvjetElastic()
    elastic.reset_ctrl()
    s_bg = torch.cuda.Stream()
    s_side = torch.cuda.Stream()
    out = torch.empty((8192, 28672), device="cuda", dtype=torch.bfloat16)

    elastic.clear_last_qmd_va()
    with elastic.thread_mask(0, 66), torch.cuda.stream(s_bg):
        torch.matmul(x, w.T, out=out)
    qmd = elastic.last_qmd_va()
    time.sleep(0.0005)
    res = elastic.grow(s_side, qmd, 66, 132)
    s_bg.synchronize()
    elastic.wait_siblings()
    elastic.assert_healthy()
    assert res.worked and torch.equal(out, ref), f"Grow self-test failed: {res}"

    out.zero_()
    elastic.clear_last_qmd_va()
    with torch.cuda.stream(s_bg):
        torch.matmul(x, w.T, out=out)
    qmd2 = elastic.last_qmd_va()
    time.sleep(0.0005)
    elastic.shrink(66, 132, qmd_va=qmd2)
    s_bg.synchronize()
    elastic.unshrink(66, 132)
    elastic.assert_healthy()
    assert torch.equal(out, ref), "Shrink self-test failed!"

    print(f"[smshift_nvjet self-test] OK (valid_tpcs={elastic.valid_tpcs}, grow={res}, "
          f"act={elastic.active_sib}, tmo={elastic.timeout_flag})")

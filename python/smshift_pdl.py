"""ctypes binding for libsmshift_pdl.so (Hopper PDL QMD co-residency,
anti-pileup, dry-run QMD profiler, and cuBLASLt Matmul interceptor).

Launch process with:
    LD_PRELOAD=/path/to/smshift/build/libsmshift_pdl.so python your_script.py
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
from typing import List


MODE_OFF = 0
MODE_ANTI_PILEUP = 1
MODE_CARVE_ONLY = 2
MODE_WARP_CLAMP = 3


class _StatsStruct(ctypes.Structure):
    _fields_ = [
        ("patched_cons", ctypes.c_uint32),
        ("graph_prog_patched", ctypes.c_uint32),
        ("graph_rev_backpatched", ctypes.c_uint32),
        ("skipped_inconsistent", ctypes.c_uint32),
        ("latch_misses", ctypes.c_uint32),
        ("injected_nvjet", ctypes.c_uint32),
        ("mismatch_nvjet", ctypes.c_uint32),
        ("num_sms", ctypes.c_int32),
        ("stale_latch_rejected", ctypes.c_uint32),
    ]


class _QmdInfoStruct(ctypes.Structure):
    _fields_ = [
        ("prog_addr", ctypes.c_uint64),
        ("total_ctas", ctypes.c_uint64),
        ("smem_raw", ctypes.c_uint32),
        ("tgt_cfg", ctypes.c_uint32),
        ("sm_cfg_bytes", ctypes.c_uint32),
        ("regs", ctypes.c_uint32),
        ("threads", ctypes.c_uint32),
        ("cluster_sz", ctypes.c_uint32),
        ("wait_latch", ctypes.c_uint32),
        ("w46", ctypes.c_uint32),
        ("w47", ctypes.c_uint32),
        ("is_heavy", ctypes.c_int32),
        ("min_cfg", ctypes.c_uint32),
        ("max_cfg", ctypes.c_uint32),
    ]


class _GemmInfoStruct(ctypes.Structure):
    _fields_ = [
        ("a_ptr", ctypes.c_uint64),
        ("b_ptr", ctypes.c_uint64),
        ("c_ptr", ctypes.c_uint64),
        ("d_ptr", ctypes.c_uint64),
        ("a_rows", ctypes.c_uint64),
        ("a_cols", ctypes.c_uint64),
        ("b_rows", ctypes.c_uint64),
        ("b_cols", ctypes.c_uint64),
        ("a_type", ctypes.c_uint32),
        ("b_type", ctypes.c_uint32),
        ("a_bytes", ctypes.c_uint64),
        ("b_bytes", ctypes.c_uint64),
        ("stream", ctypes.c_uint64),
    ]


@dataclass
class PdlStats:
    patched_cons: int
    graph_prog_patched: int
    graph_rev_backpatched: int
    skipped_inconsistent: int
    latch_misses: int
    injected_nvjet: int
    mismatch_nvjet: int
    num_sms: int
    stale_latch_rejected: int


@dataclass
class QmdProfile:
    prog_addr: int
    total_ctas: int
    smem_raw: int
    tgt_cfg: int
    sm_cfg_bytes: int
    regs: int
    threads: int
    cluster_sz: int
    wait_latch: int
    w46: int
    w47: int
    is_heavy: bool
    min_cfg: int = 0
    max_cfg: int = 0


@dataclass
class GemmTrace:
    a_ptr: int
    b_ptr: int
    c_ptr: int
    d_ptr: int
    a_rows: int
    a_cols: int
    b_rows: int
    b_cols: int
    a_type: int
    b_type: int
    a_bytes: int
    b_bytes: int
    stream: int

    @property
    def weight_ptr_and_bytes(self):
        # Larger operand matrix is the weight matrix in low-M inference (M << K, N)
        return (self.a_ptr, self.a_bytes) if self.a_bytes >= self.b_bytes else (self.b_ptr, self.b_bytes)


class SmshiftPdl:
    """Controller for preloaded libsmshift_pdl.so."""

    def __init__(self, auto_init: bool = True, mode: int = MODE_ANTI_PILEUP):
        self._lib = ctypes.CDLL(None)
        try:
            self._lib.smshift_pdl_init.restype = ctypes.c_int
        except AttributeError as exc:
            raise RuntimeError(
                "libsmshift_pdl.so symbols not found. "
                "Launch with LD_PRELOAD=/path/to/smshift/build/libsmshift_pdl.so"
            ) from exc

        self._lib.smshift_pdl_set_mode.argtypes = [ctypes.c_int]
        self._lib.smshift_pdl_set_dump.argtypes = [ctypes.c_int]
        self._lib.smshift_pdl_set_rev_backpatch.argtypes = [ctypes.c_int]
        self._lib.smshift_pdl_set_force_cfg.argtypes = [ctypes.c_uint32]
        self._lib.smshift_pdl_get_stats.argtypes = [ctypes.POINTER(_StatsStruct)]
        self._lib.smshift_pdl_prof_count.restype = ctypes.c_int
        self._lib.smshift_pdl_prof_get.argtypes = [ctypes.c_int, ctypes.POINTER(_QmdInfoStruct)]
        self._lib.smshift_pdl_prof_get.restype = ctypes.c_int
        self._lib.smshift_pdl_gemm_count.restype = ctypes.c_int
        self._lib.smshift_pdl_gemm_get.argtypes = [ctypes.c_int, ctypes.POINTER(_GemmInfoStruct)]
        self._lib.smshift_pdl_gemm_get.restype = ctypes.c_int

        if auto_init:
            rc = int(self._lib.smshift_pdl_init())
            if rc != 0:
                raise RuntimeError(f"smshift_pdl_init() failed (rc={rc})")
        self.set_mode(mode)

    def set_mode(self, mode: int) -> None:
        self._lib.smshift_pdl_set_mode(int(mode))

    def set_dump(self, n: int) -> None:
        self._lib.smshift_pdl_set_dump(int(n))

    def set_rev_backpatch(self, enable: bool) -> None:
        self._lib.smshift_pdl_set_rev_backpatch(1 if enable else 0)

    def set_force_cfg(self, tgt_cfg_enum: int) -> None:
        """Force uniform QMD MIN/MAX/TARGET_SM_CONFIG enum (0=disable, 34=132KB, 58=228KB)."""
        self._lib.smshift_pdl_set_force_cfg(int(tgt_cfg_enum))

    def stats(self) -> PdlStats:
        s = _StatsStruct()
        self._lib.smshift_pdl_get_stats(ctypes.byref(s))
        return PdlStats(
            patched_cons=int(s.patched_cons),
            graph_prog_patched=int(s.graph_prog_patched),
            graph_rev_backpatched=int(s.graph_rev_backpatched),
            skipped_inconsistent=int(s.skipped_inconsistent),
            latch_misses=int(s.latch_misses),
            injected_nvjet=int(s.injected_nvjet),
            mismatch_nvjet=int(s.mismatch_nvjet),
            num_sms=int(s.num_sms),
            stale_latch_rejected=int(s.stale_latch_rejected),
        )

    def reset_stats(self) -> None:
        self._lib.smshift_pdl_reset_stats()

    def clear_prog_cache(self) -> None:
        self._lib.smshift_pdl_clear_prog_cache()

    @contextlib.contextmanager
    def profile_qmds(self):
        self._lib.smshift_pdl_prof_start()
        try:
            yield
        finally:
            self._lib.smshift_pdl_prof_stop()

    def get_qmd_profiles(self) -> List[QmdProfile]:
        n = int(self._lib.smshift_pdl_prof_count())
        out: List[QmdProfile] = []
        info = _QmdInfoStruct()
        for i in range(n):
            if self._lib.smshift_pdl_prof_get(i, ctypes.byref(info)) == 0:
                out.append(QmdProfile(
                    prog_addr=int(info.prog_addr),
                    total_ctas=int(info.total_ctas),
                    smem_raw=int(info.smem_raw),
                    tgt_cfg=int(info.tgt_cfg),
                    sm_cfg_bytes=int(info.sm_cfg_bytes),
                    regs=int(info.regs),
                    threads=int(info.threads),
                    cluster_sz=int(info.cluster_sz),
                    wait_latch=int(info.wait_latch),
                    w46=int(info.w46),
                    w47=int(info.w47),
                    is_heavy=bool(info.is_heavy),
                    min_cfg=int(info.min_cfg),
                    max_cfg=int(info.max_cfg),
                ))
        return out

    @contextlib.contextmanager
    def trace_gemms(self):
        self._lib.smshift_pdl_gemm_trace_start()
        try:
            yield
        finally:
            self._lib.smshift_pdl_gemm_trace_stop()

    def get_gemm_traces(self) -> List[GemmTrace]:
        n = int(self._lib.smshift_pdl_gemm_count())
        out: List[GemmTrace] = []
        info = _GemmInfoStruct()
        for i in range(n):
            if self._lib.smshift_pdl_gemm_get(i, ctypes.byref(info)) == 0:
                out.append(GemmTrace(
                    a_ptr=int(info.a_ptr),
                    b_ptr=int(info.b_ptr),
                    c_ptr=int(info.c_ptr),
                    d_ptr=int(info.d_ptr),
                    a_rows=int(info.a_rows),
                    a_cols=int(info.a_cols),
                    b_rows=int(info.b_rows),
                    b_cols=int(info.b_cols),
                    a_type=int(info.a_type),
                    b_type=int(info.b_type),
                    a_bytes=int(info.a_bytes),
                    b_bytes=int(info.b_bytes),
                    stream=int(info.stream),
                ))
        return out

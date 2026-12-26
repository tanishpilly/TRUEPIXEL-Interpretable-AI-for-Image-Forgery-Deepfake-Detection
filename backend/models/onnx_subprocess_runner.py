"""
TRUEPIXEL Local-Only Prototype — Isolated Subprocess ONNX Runtime Inference Runner.

Runs an offline INT8/FP32 ONNX model (e.g., NYUAD-ComNets generator attribution
or dima806 video frame classification) inside a SHORT-LIVED subprocess with:
  - ZERO PyTorch imports in the worker process
  - Single-threaded ORT CPUExecutionProvider
  - `enable_cpu_mem_arena = False` and `enable_mem_pattern = False`
  - Hard wall-clock timeout (`subprocess.run(..., timeout=...)`)
  - Optional POSIX virtual-memory guard (`resource.RLIMIT_AS`) on Linux containers
  - Guaranteed 100% OS memory reclamation when the worker exits
  - Live child-process peak RSS reporting (for combined parent+child cgroup checks!)

Not wired into production routes yet — local prototype & benchmark only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Self-contained worker script executed in a clean Python process (NO PyTorch!)
_WORKER_CODE = r'''
import json, os, sys, time
from pathlib import Path

max_mem_mb = int(sys.argv[1])
if max_mem_mb > 0 and sys.platform != "win32":
    try:
        import resource
        lim = max_mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass

import numpy as np
import onnxruntime as ort

def get_rss_mb():
    p = Path("/proc/self/status")
    if p.exists():
        cur, peak = None, None
        for line in p.read_text().splitlines():
            if line.startswith("VmRSS:"):
                cur = round(float(line.split()[1]) / 1024.0, 2)
            elif line.startswith("VmHWM:"):
                peak = round(float(line.split()[1]) / 1024.0, 2)
        if cur is not None:
            return cur, (peak if peak is not None else cur)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2), round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    return None, None

model_path = sys.argv[2]
input_npy = sys.argv[3]
output_json = sys.argv[4]

t0 = time.perf_counter()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
opts.enable_cpu_mem_arena = False
opts.enable_mem_pattern = False
# External-data FP32 mmap mode: keeps ViT-Base anon RAM at ~29 MiB (vs ~502 MiB protobuf copy!)
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
opts.add_session_config_entry("session.disable_prepacking", "1")
opts.add_session_config_entry("session.use_ort_model_bytes_for_initializers", "1")

sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

arr = np.load(input_npy).astype(np.float32)
outputs = []
if arr.ndim == 4:
    # Run one frame at a time to minimize activation peak RAM
    for i in range(arr.shape[0]):
        o = sess.run([out_name], {inp_name: arr[i:i+1]})[0][0]
        outputs.append(o.tolist())
else:
    o = sess.run([out_name], {inp_name: arr})[0]
    outputs = o.tolist()

elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
rss = get_rss_mb()
if isinstance(rss, tuple):
    cur_rss, peak_rss = rss
else:
    cur_rss, peak_rss = rss, rss

Path(output_json).write_text(json.dumps({
    "outputs": outputs,
    "elapsed_ms": elapsed_ms,
    "child_rss_mb": cur_rss,
    "child_peak_rss_mb": peak_rss,
    "torch_imported": "torch" in sys.modules,
}), encoding="utf-8")
'''


def run_onnx_isolated(
    model_path: Path,
    input_batch: np.ndarray,
    timeout_sec: int = 60,
    max_mem_mb: int = 512,
) -> dict[str, Any]:
    """Execute ONNX Runtime inference in a clean one-shot child process (zero PyTorch)."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    with tempfile.TemporaryDirectory(prefix="tpx_ort_sub_") as td:
        td_p = Path(td)
        in_path = td_p / "input.npy"
        out_path = td_p / "output.json"
        np.save(in_path, np.asarray(input_batch, dtype=np.float32))
        import os
        child_env = os.environ.copy()
        child_env["MALLOC_ARENA_MAX"] = "1"
        child_env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_CODE, str(int(max_mem_mb)), str(model_path), str(in_path), str(out_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=child_env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated ONNX worker failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")
        return json.loads(out_path.read_text(encoding="utf-8"))

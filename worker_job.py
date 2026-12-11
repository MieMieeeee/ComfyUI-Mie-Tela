"""Bind a Windows worker tree to the lifetime of the ComfyUI process."""

import ctypes as c
from ctypes import wintypes as w
import os


def attach_windows_job(process):
    if os.name != "nt":
        return None

    class BasicLimits(c.Structure):
        _fields_ = [
            ("per_process_time", c.c_longlong), ("per_job_time", c.c_longlong),
            ("flags", w.DWORD), ("min_working_set", c.c_size_t), ("max_working_set", c.c_size_t),
            ("active_process_limit", w.DWORD), ("affinity", c.c_size_t),
            ("priority_class", w.DWORD), ("scheduling_class", w.DWORD),
        ]

    class ExtendedLimits(c.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", c.c_ulonglong * 6),
            ("process_limit", c.c_size_t), ("job_limit", c.c_size_t),
            ("peak_process", c.c_size_t), ("peak_job", c.c_size_t),
        ]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, w.INT, c.c_void_p, w.DWORD]
    kernel.SetInformationJobObject.restype = w.BOOL
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.AssignProcessToJobObject.restype = w.BOOL
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.CloseHandle.restype = w.BOOL

    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, int(process._handle))):
        error = c.WinError(c.get_last_error())
        kernel.CloseHandle(job)
        raise error

    return lambda: kernel.CloseHandle(job)

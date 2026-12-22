"""Python ctypes prototype for ggml scheduler callback investigation."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

RUNTIME_DIR = Path(r"C:\AI\llama.cpp")
GGML_DLL = RUNTIME_DIR / "ggml.dll"
GGML_BASE_DLL = RUNTIME_DIR / "ggml-base.dll"

class ggml_tensor(ctypes.Structure):
    pass
ggml_tensor._fields_ = []

class ggml_backend_sched(ctypes.Structure):
    pass
ggml_backend_sched._fields_ = []

GGML_BACKEND_EVAL_CALLBACK = ctypes.WINFUNCTYPE(
    None,
    ctypes.POINTER(ggml_tensor),
    ctypes.c_int,
    ctypes.c_bool,
    ctypes.c_void_p,
)


def main() -> None:
    print("=== GGML Scheduler Callback Prototype ===\n")

    # Load ggml.dll for backend registry functions
    print(f"Loading {GGML_DLL.name}...")
    if not GGML_DLL.exists():
        print(f"ERROR: {GGML_DLL} not found!")
        return 1
    dll_ggml = ctypes.WinDLL(str(GGML_DLL))

    dll_ggml.ggml_backend_reg_count.argtypes = []
    dll_ggml.ggml_backend_reg_count.restype = ctypes.c_int
    dll_ggml.ggml_backend_reg_get.argtypes = [ctypes.c_int]
    dll_ggml.ggml_backend_reg_get.restype = ctypes.c_void_p
    dll_ggml.ggml_backend_init_by_name.argtypes = [ctypes.c_char_p]
    dll_ggml.ggml_backend_init_by_name.restype = ctypes.c_void_p

    # Load ggml-base.dll for computation functions
    print(f"Loading {GGML_BASE_DLL.name}...")
    if not GGML_BASE_DLL.exists():
        print(f"ERROR: {GGML_BASE_DLL} not found!")
        return 1
    dll_base = ctypes.WinDLL(str(GGML_BASE_DLL))

    dll_base.ggml_backend_sched_new.argtypes = [ctypes.c_int]
    dll_base.ggml_backend_sched_new.restype = ctypes.POINTER(ggml_backend_sched)
    dll_base.ggml_backend_sched_free.argtypes = [ctypes.POINTER(ggml_backend_sched)]
    dll_base.ggml_backend_sched_free.restype = None
    dll_base.ggml_backend_sched_set_eval_callback.argtypes = [
        ctypes.POINTER(ggml_backend_sched),
        GGML_BACKEND_EVAL_CALLBACK,
        ctypes.c_void_p,
    ]
    dll_base.ggml_backend_sched_set_eval_callback.restype = None
    dll_base.ggml_time_us.argtypes = []
    dll_base.ggml_time_us.restype = ctypes.c_int64

    # Check backend count
    n_backends = dll_ggml.ggml_backend_reg_count()
    print(f"\nRegistered backends: {n_backends}")

    # Init CPU backend
    print("\nInitializing CPU backend...")
    backend = dll_ggml.ggml_backend_init_by_name(b"CPU")
    if not backend:
        print("  Failed to init CPU backend - may need llama.dll loaded first")
    else:
        print(f"  CPU backend initialized")

    # Create scheduler
    print("\nCreating scheduler with 1 backend...")
    sched = dll_base.ggml_backend_sched_new(1)
    if not sched:
        print("  ggml_backend_sched_new returned NULL")
        return 1
    print(f"  Scheduler created: {sched}")

    # Set up eval callback
    captures = []
    @GGML_BACKEND_EVAL_CALLBACK
    def callback(t_ptr, index, ask, user_data):
        try:
            name_buf = ctypes.string_at(t_ptr, 64)
            name = name_buf.split(b"\x00")[0].decode("utf-8", errors="replace")
        except Exception:
            name = "<unknown>"
        try:
            op = ctypes.c_int32.from_address(ctypes.addressof(t_ptr.contents) + 0x50).value
        except Exception:
            op = -1
        try:
            nelements = ctypes.c_size_t.from_address(
                ctypes.addressof(t_ptr.contents) + 0x80
            ).value
        except Exception:
            nelements = 0
        phase = "ASK" if ask else "EXEC"
        captures.append({"phase": phase, "index": index, "op": op, "name": name[:40], "nelements": nelements})
        print(f"  [CB] {phase:5s} idx={index:3d} op={op:4d} name={name[:40]:40s} nelements={nelements}")

    print("\nSetting eval callback...")
    dll_base.ggml_backend_sched_set_eval_callback(sched, callback, ctypes.c_void_p(0))
    print("  Callback set successfully")

    print(f"\n=== Prototype verified: {len(captures)} callback invocations ===")

    # Clean up
    dll_base.ggml_backend_sched_free(sched)
    print("Scheduler freed.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

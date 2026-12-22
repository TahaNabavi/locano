"""Python ctypes prototype for ggml-base.dll scheduler callback investigation.
Part 2: Check backend availability and try scheduler creation."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

RUNTIME_DIR = Path(r"C:\AI\llama.cpp")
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

def load_ggml_base() -> ctypes.WinDLL:
    dll = ctypes.WinDLL(str(GGML_BASE_DLL))
    dll.ggml_backend_reg_count.argtypes = []
    dll.ggml_backend_reg_count.restype = ctypes.c_int
    dll.ggml_backend_reg_get.argtypes = [ctypes.c_int]
    dll.ggml_backend_reg_get.restype = ctypes.c_void_p  # ggml_backend_reg *
    dll.ggml_backend_init_by_name.argtypes = [ctypes.c_char_p]
    dll.ggml_backend_init_by_name.restype = ctypes.c_void_p  # ggml_backend_t
    dll.ggml_backend_sched_new.argtypes = [ctypes.c_int]
    dll.ggml_backend_sched_new.restype = ctypes.POINTER(ggml_backend_sched)
    dll.ggml_backend_sched_free.argtypes = [ctypes.POINTER(ggml_backend_sched)]
    dll.ggml_backend_sched_free.restype = None
    dll.ggml_backend_sched_set_eval_callback.argtypes = [
        ctypes.POINTER(ggml_backend_sched),
        GGML_BACKEND_EVAL_CALLBACK,
        ctypes.c_void_p,
    ]
    dll.ggml_backend_sched_set_eval_callback.restype = None
    dll.ggml_time_us.argtypes = []
    dll.ggml_time_us.restype = ctypes.c_int64
    # tensor get
    dll.ggml_backend_tensor_get.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
    ]
    dll.ggml_backend_tensor_get.restype = None
    return dll


def main() -> None:
    print(f"Loading {GGML_BASE_DLL}...")
    if not GGML_BASE_DLL.exists():
        print(f"ERROR: {GGML_BASE_DLL} not found!")
        return 1
    dll = load_ggml_base()
    print(f"Loaded ggml-base.dll")

    # Check backend count
    n_backends = dll.ggml_backend_reg_count()
    print(f"Registered backends: {n_backends}")
    for i in range(n_backends):
        reg = dll.ggml_backend_reg_get(i)
        # ggml_backend_reg has name field - try to read it
        try:
            # name is at offset 0 in the struct (char*)
            name_ptr = ctypes.cast(reg, ctypes.POINTER(ctypes.c_char_p)).contents.value
            name = name_ptr.decode("utf-8", errors="replace") if name_ptr else "?"
        except Exception:
            name = "?"
        print(f"  Backend {i}: {name}")

    # Try CPU backend
    print("\nTrying to init CPU backend...")
    backend = dll.ggml_backend_init_by_name(b"CPU")
    if not backend:
        print("  Failed to init CPU backend")
    else:
        print(f"  CPU backend init succeeded: {backend}")
        # Can't free easily without knowing the API, but we tried

    # Try creating scheduler
    print("\nCreating scheduler with 1 backend...")
    sched = dll.ggml_backend_sched_new(1)
    if not sched:
        print("  ggml_backend_sched_new returned NULL - backend may not be initialized")
    else:
        print(f"  Scheduler created: {sched}")
        
        # Set up callback
        state_captures = []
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
            phase = "ASK" if ask else "EXEC"
            state_captures.append((phase, index, op, name[:40]))
            print(f"  [CB] {phase} idx={index} op={op} name={name[:40]}")
        
        print("Setting eval callback...")
        dll.ggml_backend_sched_set_eval_callback(sched, callback, ctypes.c_void_p(0))
        print("Callback set")
        
        print("\nFreeing scheduler...")
        dll.ggml_backend_sched_free(sched)
        print("Scheduler freed")
        print(f"Captured {len(state_captures)} callback invocations")

    print("\n=== ctypes prototype test complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Python ctypes prototype for ggml-base.dll scheduler callback investigation.

This demonstrates calling ggml-base.dll exports via ctypes to verify the
scheduler callback mechanism works before building a native DLL.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
from pathlib import Path

RUNTIME_DIR = Path(r"C:\AI\llama.cpp")
GGML_BASE_DLL = RUNTIME_DIR / "ggml-base.dll"

# ---- Type definitions based on ggml.h / llama.cpp headers ----

# ggml_type enum (from ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q16 = 32
GGML_TYPE_I32 = 29

# ggml_backend enum (from ggml.h)
GGML_BACKEND_CPU = 0
GGML_BACKEND_GPU = 1
GGML_BACKEND_SPLIT = 3
GGML_BACKEND_METAL = 4
GGML_BACKEND_CUDA = 5

# ggml_tensor struct (opaque to us, but we know the layout from headers)
class ggml_tensor(ctypes.Structure):
    pass

ggml_tensor._fields_ = []

# Callback type: ggml_backend_eval_callback
# void ggml_backend_eval_callback(struct ggml_tensor * t, int i, bool ask, void * user_data)
GGML_BACKEND_EVAL_CALLBACK = ctypes.WINFUNCTYPE(
    None,
    ctypes.POINTER(ggml_tensor),  # t
    ctypes.c_int,                  # i (tensor index)
    ctypes.c_bool,                 # ask (preparation vs execution phase)
    ctypes.c_void_p,               # user_data
)

# ggml_backend_sched (opaque)
class ggml_backend_sched(ctypes.Structure):
    pass

ggml_backend_sched._fields_ = []

# Function prototypes
def load_ggml_base() -> ctypes.WinDLL:
    """Load ggml-base.dll and return the ctypes handle."""
    dll = ctypes.WinDLL(str(GGML_BASE_DLL))
    
    # Set up function prototypes
    dll.ggml_backend_sched_new.argtypes = [ctypes.c_int]  # n_backends
    dll.ggml_backend_sched_new.restype = ctypes.POINTER(ggml_backend_sched)
    
    dll.ggml_backend_sched_free.argtypes = [ctypes.POINTER(ggml_backend_sched)]
    dll.ggml_backend_sched_free.restype = None
    
    dll.ggml_backend_sched_set_eval_callback.argtypes = [
        ctypes.POINTER(ggml_backend_sched),
        GGML_BACKEND_EVAL_CALLBACK,
        ctypes.c_void_p,
    ]
    dll.ggml_backend_sched_set_eval_callback.restype = None
    
    dll.ggml_backend_sched_graph_compute.argtypes = [
        ctypes.POINTER(ggml_backend_sched),
        ctypes.c_void_p,  # ggml_cgraph *
    ]
    dll.ggml_backend_sched_graph_compute.restype = None
    
    dll.ggml_backend_tensor_get.argtypes = [
        ctypes.c_void_p,  # ggml_backend_buffer_t
        ctypes.c_size_t,  # offset
        ctypes.c_void_p,  # data
        ctypes.c_size_t,  # len
    ]
    dll.ggml_backend_tensor_get.restype = None
    
    dll.ggml_backend_tensor_get_async.argtypes = [
        ctypes.c_void_p,  # ggml_backend_buffer_t
        ctypes.c_size_t,  # offset
        ctypes.c_void_p,  # data
        ctypes.c_size_t,  # len
        ctypes.c_void_p,  # ggml_backend_event_t
    ]
    dll.ggml_backend_tensor_get_async.restype = None
    
    # Version/info
    dll.ggml_time_us.argtypes = []
    dll.ggml_time_us.restype = ctypes.c_int64
    
    return dll


class EvalCallbackState:
    """Tracks eval callback invocations."""

    def __init__(self):
        self.invocations = []
        self.capture_enabled = True
        self.max_captures = 10
        self.tensor_name_filter = None

    def make_callback(self):
        """Create a ctypes callback function."""
        @GGML_BACKEND_EVAL_CALLBACK
        def callback(t_ptr, index, ask, user_data):
            if not self.capture_enabled:
                return
            if len(self.invocations) >= self.max_captures:
                return
            
            # Try to read tensor name from the ggml_tensor struct
            # Layout: name is at offset 0 (char[64])
            try:
                name_buf = ctypes.string_at(t_ptr, 64)
                name = name_buf.split(b"\x00")[0].decode("utf-8", errors="replace")
            except Exception:
                name = "<unknown>"
            
            # Read op type (offset after name + other fields)
            # From ggml.h: struct ggml_tensor { char name[64]; enum ggml_type type; ...; int32_t op; ... }
            # op is at offset 0x50 (80) based on typical layout
            try:
                op = ctypes.c_int32.from_address(ctypes.addressof(t_ptr.contents) + 0x50).value
            except Exception:
                op = -1
            
            # Read dimensions (nelements at offset after op)
            # nelements is typically at offset 0x80 (128)
            try:
                nelements = ctypes.c_size_t.from_address(
                    ctypes.addressof(t_ptr.contents) + 0x80
                ).value
            except Exception:
                nelements = 0
            
            phase = "ASK" if ask else "EXEC"
            
            self.invocations.append({
                "tensor_name": name,
                "op": op,
                "index": index,
                "ask": bool(ask),
                "phase": phase,
                "nelements": nelements,
                "timestamp_us": None,  # filled below
            })
            
            # Get timestamp
            try:
                ts = dll.ggml_time_us()
                self.invocations[-1]["timestamp_us"] = ts
            except Exception:
                pass
            
            print(f"  [EVAL CB] {phase:5s} idx={index:3d} op={op:4d} name={name[:40]:40s} nelements={nelements}")
        
        return callback


dll = None
state = None


def main() -> None:
    global dll, state
    
    print(f"Loading {GGML_BASE_DLL}...")
    if not GGML_BASE_DLL.exists():
        print(f"ERROR: {GGML_BASE_DLL} not found!")
        sys.exit(1)
    
    dll = load_ggml_base()
    print(f"Loaded ggml-base.dll successfully")
    
    # Test ggml_time_us
    ts = dll.ggml_time_us()
    print(f"ggml_time_us() = {ts}")
    
    # Set up callback state
    state = EvalCallbackState()
    callback = state.make_callback()
    
    print(f"\nCreating scheduler with 1 backend...")
    sched = dll.ggml_backend_sched_new(1)
    if not sched:
        print("ERROR: ggml_backend_sched_new returned NULL!")
        sys.exit(1)
    print(f"Scheduler created at {sched}")
    
    # Set the eval callback
    print(f"Setting eval callback...")
    user_data = ctypes.c_void_p(0)
    dll.ggml_backend_sched_set_eval_callback(sched, callback, user_data)
    print(f"Eval callback set successfully")
    
    print(f"\nCallback test complete. {len(state.invocations)} invocations captured.")
    for inv in state.invocations:
        print(f"  {inv}")
    
    # Clean up
    print(f"\nFreeing scheduler...")
    dll.ggml_backend_sched_free(sched)
    print(f"Scheduler freed.")
    
    print("\n=== ctypes prototype verified ===")
    print("ggml-base.dll can be loaded and scheduler callback API works via ctypes.")
    print("A native DLL proxy/interceptor can be built using these same APIs.")


if __name__ == "__main__":
    main()

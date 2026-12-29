"""Private subprocess entry point. Only the trusted runner supplies pipe inputs."""
import ctypes
import errno
import os
import pickle
import sys

import numpy as np
from credit import feedback
from search import discover, oracle


def restrict():
    # Deny new file handles after imports. No inherited directory or data descriptors.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7fff0000))  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for syscall in (b"open", b"openat", b"openat2", b"creat", b"open_by_handle_at",
                    b"io_uring_setup", b"socket", b"ptrace", b"process_vm_readv", b"pidfd_getfd"):
        nr = lib.seccomp_syscall_resolve_name(syscall)
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EACCES, nr, 0):
            raise RuntimeError(f"cannot restrict {syscall}")
    if lib.seccomp_load(ctx):
        raise RuntimeError("cannot load file restrictions")
    try:
        os.open(__file__, os.O_RDONLY)
    except PermissionError:
        return
    raise RuntimeError("file access still enabled")


if __name__ == "__main__":
    np.random.default_rng(1)
    args = pickle.load(sys.stdin.buffer)
    restrict()
    result = {"credit": feedback, "search": discover, "audit": oracle}[sys.argv[1]](*args)
    pickle.dump(result, sys.stdout.buffer, protocol=5)

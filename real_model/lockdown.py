"""Linux only: this process gives up the network, new processes and file writes, for good.

A seccomp filter needs no special rights, so it works inside a rented container. x86-64 only.
"""
import ctypes
import errno
import platform
import struct

LOAD, JEQ, JGE, JSET, RET = 0x20, 0x15, 0x35, 0x45, 0x06
ALLOW, DENY, KILL = 0x7FFF0000, 0x00050000 | errno.EPERM, 0x80000000
WRITES = 0o1 | 0o2 | 0o100 | 0o1000 | 0o2000 | 0o20000000  # WRONLY RDWR CREAT TRUNC APPEND TMPFILE
OPENS = {2: 1, 257: 2}  # open, openat: which argument holds the flags
DENIED = [41, 42, 43, 49, 53, 288,  # socket connect accept bind socketpair accept4
          56, 57, 58, 59, 322, 435,  # clone fork vfork execve execveat clone3
          62, 101, 129, 200, 234, 297, 310, 311, 424, 425, 434, 438,  # signals to others, ptrace, io_uring, pidfd
          76, 77, 82, 83, 84, 85, 86, 87, 88, 90, 91, 92, 93, 94, 132, 133, 235, 258, 259, 260, 261, 263, 264, 265, 266, 268, 280, 316, 437, 452,  # file changes
          160, 302, 165, 166, 272, 308, 321]  # limits, mounts, namespaces, bpf


def program():
    ins = lambda code, k, yes=0, no=0: struct.pack("HBBI", code, yes, no, k & 0xFFFFFFFF)
    out = [ins(LOAD, 4), ins(JEQ, 0xC000003E, 1, 0), ins(RET, KILL),  # another architecture's calls
           ins(LOAD, 0), ins(JGE, 0x40000000, 0, 1), ins(RET, KILL)]
    for n in DENIED:
        out += [ins(JEQ, n, 0, 1), ins(RET, DENY)]
    for n, arg in OPENS.items():
        out += [ins(JEQ, n, 0, 4), ins(LOAD, 16 + 8 * arg), ins(JSET, WRITES, 0, 1), ins(RET, DENY), ins(RET, ALLOW)]
    return out + [ins(RET, ALLOW)]


def lock():
    if platform.machine() != "x86_64":
        raise RuntimeError("the Linux sandbox only knows x86-64")
    code = b"".join(program())
    buf = ctypes.create_string_buffer(code, len(code))

    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    prog, libc = Prog(len(code) // 8, ctypes.addressof(buf)), ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.addressof(prog), 0, 0):  # no new privileges, then the filter
        raise OSError(ctypes.get_errno(), "could not lock the process down")

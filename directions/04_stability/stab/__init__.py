"""Stability study (direction 4). Paths depend on STAB_SITE: unset = this
folder's results/, cache/, ckpt/, queue/, logs/; STAB_SITE=pc = results_pc/,
cache_pc/, ... so runs from another machine never mix with or skip on the
cloud ones."""
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.environ.get('STAB_SITE', '')


def d(name, *rest):
    return os.path.join(HERE, f'{name}_{SITE}' if SITE else name, *rest)


class file_lock:
    """Exclusive lock on path (fcntl on Linux, msvcrt on Windows)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, 'a+')
        if os.name == 'nt':
            import msvcrt
            import time
            while True:
                try:
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        if os.name == 'nt':
            import msvcrt
            try:
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        self.f.close()


def pid_alive(pid):
    if pid is None or pid <= 0:
        return False
    if os.name == 'nt':           # os.kill(pid, 0) would TERMINATE it on Windows
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))   # QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

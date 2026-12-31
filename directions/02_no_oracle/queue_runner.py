"""
queue_runner.py — run a job list N at a time; safe to kill and re-run.

    python directions/02_no_oracle/queue_runner.py directions/02_no_oracle/jobs/stage1.txt -P 4

A job line is the argument list of run.py ("--task forager --method sym_eml
--seed 3 [--gen-mult 4]"); '#' starts a comment. The queue keeps no state of
its own: a job is done when its result JSON exists, and a started job resumes
from its per-generation checkpoint. So after a crash, a power cut or a
container restart the same command picks up exactly where things stopped.
Two runners (or two machines sharing the folder) do not take the same job:
each job holds a lock file with host and pid; a lock whose process is gone on
this host is taken over. --root moves results/ and ckpt/ (e.g. to a disk on
another PC); logs go to <root>/logs/.
"""
from __future__ import annotations

import argparse
import os
import platform
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import paths  # noqa: E402


def parse(line):
    a = shlex.split(line.split('#', 1)[0])
    if not a:
        return None
    d = dict(zip(a[::2], a[1::2]))
    return a, (d['--task'], d['--method'], int(d['--seed']),
               float(d.get('--pop-mult', 1)), float(d.get('--gen-mult', 1)),
               float(d.get('--games-mult', 1)))


def _alive(pid):
    if os.name == 'nt':
        # os.kill(pid, 0) would TERMINATE the process on Windows
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)   # QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259     # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return b'run.py' in f.read()
    except OSError:
        return True                           # not Linux: trust kill(0)


def busy_elsewhere(own):
    """run.py jobs on this machine not started by this runner (Linux only):
    jobs of an earlier runner keep going after a restart, and still use cores."""
    if not os.path.isdir('/proc'):
        return 0
    n = 0
    for d in os.listdir('/proc'):
        if d.isdigit() and int(d) not in own:
            try:
                with open(f'/proc/{d}/cmdline', 'rb') as f:
                    c = f.read()
            except OSError:
                continue
            if b'02_no_oracle/run.py' in c and b'--task' in c:
                n += 1
    return n


def take_lock(lock):
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    me = f'{platform.node()} {os.getpid()}'
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                host, pid = open(lock).read().split()
            except Exception:
                host, pid = platform.node(), '0'
            if host == platform.node() and not _alive(int(pid)):
                os.remove(lock)               # stale: its process is gone
                continue
            return False
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('jobs', nargs='+')
    p.add_argument('-P', type=int, default=max(1, (os.cpu_count() or 2)))
    p.add_argument('--root', default=HERE)
    a = p.parse_args()
    jobs = []
    for jf in a.jobs:
        with open(jf) as f:
            jobs += [j for j in map(parse, f) if j]
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1'}
    logs = os.path.join(a.root, 'logs')
    os.makedirs(logs, exist_ok=True)
    running = {}                               # Popen -> (lock, name)
    pending = list(jobs)
    while pending or running:
        for pr in [pr for pr in running if pr.poll() is not None]:
            lock, name = running.pop(pr)
            print(time.strftime('%H:%M:%S'), 'done' if pr.returncode == 0
                  else f'FAILED rc={pr.returncode}', name, flush=True)
            if os.path.exists(lock):
                os.remove(lock)
        while pending and len(running) + busy_elsewhere(
                {pr.pid for pr in running}) < a.P:
            args, (task, method, seed, pm, gm, km) = pending.pop(0)
            res, ckpt = paths(task, method, seed, pm, gm, a.root, km)
            if os.path.exists(res):
                continue
            lock = ckpt.rstrip('/') + '.lock'
            if not take_lock(lock):
                continue
            name = os.path.relpath(res, a.root)
            log = open(os.path.join(logs, name.replace(os.sep, '__') + '.log'), 'a')
            pr = subprocess.Popen([sys.executable, os.path.join(HERE, 'run.py'),
                                   *args, '--root', a.root],
                                  stdout=log, stderr=subprocess.STDOUT, env=env)
            with open(lock, 'w') as f:        # the lock names the worker itself
                f.write(f'{platform.node()} {pr.pid}')
            running[pr] = (lock, name)
            print(time.strftime('%H:%M:%S'), 'start', name, flush=True)
        time.sleep(2)
    print('queue empty', flush=True)


if __name__ == '__main__':
    main()

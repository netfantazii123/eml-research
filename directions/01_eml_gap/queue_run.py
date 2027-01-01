"""
queue_run.py — run a job list with N workers; safe to kill and re-run.

    python directions/01_eml_gap/queue_run.py jobs/medium_stage1.txt -P 4

Each line of the job file is the argument list of one command, e.g.
    medium eml_const dock 3
    tetris eml_const 20
A job is done when its result file exists (the job script writes it
atomically at the very end). A job in progress holds an OS lock (flock / msvcrt.locking) on
locks/<job>.lock for its whole lifetime; the OS releases it when the worker
dies (power cut, kill, container restart), so the job is free again at once,
and two queue processes on one machine never run the same job. Interrupted jobs
resume from their own per-generation checkpoint, so re-running this command is
all a restart needs. Works the same on Linux and Windows.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOCKS = os.path.join(HERE, 'locks')
LOGS = os.path.join(HERE, 'logs')


def job_cmd(parts):
    kind = parts[0]
    if kind == 'medium':
        v, t, s = parts[1:4]
        return ([sys.executable, os.path.join(HERE, 'run_medium.py'),
                 '--variant', v, '--task', t, '--seed', s],
                os.path.join(HERE, 'results', 'medium', v, t, f'seed_{s}.json'))
    if kind in ('tetris', 'flappy'):
        v, s = parts[1:3]
        return ([sys.executable, os.path.join(HERE, f'run_{kind}.py'),
                 '--variant', v, '--seed', s],
                os.path.join(HERE, 'results', kind, v, f'seed_{s}.json'))
    if kind == 'selftest':          # for tests: append pid, wait, write result
        out = parts[2]
        code = (f"import os,time; open({out!r}+'.runs','a').write(str(os.getpid())+'\\n');"
                f"time.sleep(float({parts[1]!r})); open({out!r},'w').write('ok')")
        return [sys.executable, '-c', code], out
    raise ValueError(f'unknown job kind {kind!r}')


def _os_lock(fd):
    """Non-blocking exclusive OS lock on an open file; held until close.
    The OS drops it when the process dies (power cut, kill), so a dead
    worker's job is free again at once and two live workers can never hold
    the same job: no mtime heuristics, no remove-then-create race."""
    try:
        if os.name == 'nt':
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def try_lock(name):
    """Returns an open fd holding the job's lock, or None if another live
    worker (in any process on this machine) holds it."""
    safe = re.sub(r'[^A-Za-z0-9_.-]', '_', name)[-120:]
    path = os.path.join(LOCKS, safe + '.lock')
    os.makedirs(LOCKS, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR)
    if not _os_lock(fd):
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, f'{os.getpid()} {time.time()}\n'.encode())
    return fd


def worker(jobs, lock, stats):
    while True:
        with lock:
            pick = None
            for parts in jobs:
                cmd, out = job_cmd(parts)
                name = '_'.join(parts)
                if os.path.exists(out) or name in stats['taken']:
                    continue
                lk = try_lock(name)
                if lk:
                    stats['taken'].add(name)
                    pick = (parts, cmd, out, name, lk)
                    break
            if pick is None:
                return
        parts, cmd, out, name, lk = pick
        os.makedirs(LOGS, exist_ok=True)
        with open(os.path.join(LOGS, re.sub(r'[^A-Za-z0-9_.-]', '_', name)[-120:] + '.log'), 'a') as log:
            log.write(f'--- start {time.ctime()}\n')
            log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT)
            proc.wait()
            log.write(f'--- exit {proc.returncode} {time.ctime()}\n')
        os.close(lk)                          # releases the OS lock
        status = 'ok' if os.path.exists(out) else f'FAIL rc={proc.returncode}'
        print(f'{time.strftime("%H:%M:%S")} {name}: {status}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('jobfile')
    p.add_argument('-P', type=int, default=max(1, (os.cpu_count() or 2) - 0))
    a = p.parse_args()
    jobs = [l.split() for l in open(a.jobfile)
            if l.strip() and not l.startswith('#')]
    todo = sum(1 for j in jobs if not os.path.exists(job_cmd(j)[1]))
    print(f'{len(jobs)} jobs, {todo} to do, {a.P} workers', flush=True)
    lock = threading.Lock()
    stats = {'taken': set()}
    ths = [threading.Thread(target=worker, args=(jobs, lock, stats))
           for _ in range(a.P)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    left = sum(1 for j in jobs if not os.path.exists(job_cmd(j)[1]))
    print(f'finished, {left} jobs without a result', flush=True)


if __name__ == '__main__':
    main()

"""
queue_run.py — run a job list with N workers; safe to kill and re-run.

    python directions/01_eml_gap/queue_run.py jobs/medium_stage1.txt -P 4

Each line of the job file is the argument list of one command, e.g.
    medium eml_const dock 3
    tetris eml_const 20
A job is done when its result file exists (the job script writes it
atomically at the very end). A job in progress holds a lock file whose mtime
the worker refreshes every 30 s; a lock older than 5 minutes belongs to a dead
worker (power cut, container restart) and is taken over. Interrupted jobs
resume from their own per-generation checkpoint, so re-running this command is
all a restart needs. Works the same on Linux and Windows.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOCKS = os.path.join(HERE, 'locks')
LOGS = os.path.join(HERE, 'logs')
STALE = 300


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
    raise ValueError(f'unknown job kind {kind!r}')


def try_lock(name):
    path = os.path.join(LOCKS, name + '.lock')
    os.makedirs(LOCKS, exist_ok=True)
    if os.path.exists(path):
        try:
            if time.time() - os.path.getmtime(path) < STALE:
                return None
            os.remove(path)                       # dead worker's lock
        except FileNotFoundError:
            pass
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, f'{os.getpid()} {time.time()}\n'.encode())
    os.close(fd)
    return path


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
        with open(os.path.join(LOGS, name + '.log'), 'a') as log:
            log.write(f'--- start {time.ctime()}\n')
            log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT)
            while True:
                try:
                    proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    try:
                        os.utime(lk)
                    except FileNotFoundError:
                        pass
            log.write(f'--- exit {proc.returncode} {time.ctime()}\n')
        try:
            os.remove(lk)
        except FileNotFoundError:
            pass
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

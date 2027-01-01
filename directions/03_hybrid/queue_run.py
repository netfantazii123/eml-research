"""
queue_run.py — run the direction-3 job list, resumably, N jobs at a time.

    python directions/03_hybrid/queue_run.py -P 4            # everything
    python directions/03_hybrid/queue_run.py -P 2 --only flappy
    python directions/03_hybrid/queue_run.py --status

One command for every machine (cloud or the user's PC). A job is done when its
result file exists and parses; anything else is (re)started, and every job
resumes from its own checkpoint, so after a power cut or a container restart
the same command simply continues. Jobs come from jobs.py (the list is
deterministic, so nothing about the queue needs to be saved except the
results themselves). Running two queues on the same folder is safe: a job is
claimed with a lock file that names the claiming process, and a lock whose
process is gone (or is from before a reboot) is taken over.

--on-done CMD runs CMD (shell) after each finished job, e.g. a sync script.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jobs as J  # noqa: E402

STATE = os.path.join(HERE, 'state')
LOCKS = os.path.join(STATE, 'locks')
LOGS = os.path.join(STATE, 'logs')


def boot_id() -> str:
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            return f.read().strip()
    except OSError:
        try:
            import ctypes
            ms = ctypes.windll.kernel32.GetTickCount64()
            return str(round(time.time() - ms / 1000.0, -1))   # boot time, ~10 s
        except Exception:
            return 'unknown'


def pid_alive(pid: int) -> bool:
    if os.name == 'nt':
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_path(job):
    return os.path.join(LOCKS, job['id'] + '.lock')


def lock_is_live(path) -> bool:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if d.get('host') != socket.gethostname() or d.get('boot') != boot_id():
        # Another machine's lock on a shared folder is respected only if fresh.
        return d.get('host') != socket.gethostname() and \
            time.time() - os.path.getmtime(path) < 600
    return pid_alive(int(d.get('pid', -1)))


def claim(job) -> bool:
    os.makedirs(LOCKS, exist_ok=True)
    p = lock_path(job)
    if os.path.exists(p):
        if lock_is_live(p):
            return False
        os.remove(p)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w') as f:
        json.dump({'pid': os.getpid(), 'host': socket.gethostname(),
                   'boot': boot_id(), 'started': time.time()}, f)
    return True


def touch_locks(running):
    for job, _ in running:
        try:
            os.utime(lock_path(job))
        except OSError:
            pass


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('-P', type=int, default=max(1, (os.cpu_count() or 2)))
    p.add_argument('--only', default=None,
                   help='comma list of substrings a job id must contain')
    p.add_argument('--status', action='store_true')
    p.add_argument('--on-done', default=None)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--cap', action='append', default=[],
                   help='PREFIX=N: at most N running jobs whose id starts with '
                        'PREFIX (e.g. flappy=2 keeps slots for the short jobs)')
    a = p.parse_args(argv)
    os.makedirs(LOGS, exist_ok=True)
    only = a.only.split(',') if a.only else None
    jobs = [j for j in J.all_jobs() if not only or any(o in j['id'] for o in only)]

    if a.status:
        n_done = 0
        for j in jobs:
            d = J.is_done(j)
            n_done += d
            st = 'done' if d else ('RUNNING' if os.path.exists(lock_path(j))
                                   and lock_is_live(lock_path(j)) else 'todo')
            print(f'{st:8s} {j["id"]}')
        print(f'{n_done}/{len(jobs)} done')
        return

    running: list = []
    pending = [j for j in jobs if not J.is_done(j)]
    print(f'{len(pending)} of {len(jobs)} jobs to do, {a.P} at a time', flush=True)
    while pending or running:
        for job, proc in list(running):
            if proc.poll() is not None:
                running.remove((job, proc))
                ok = J.is_done(job)
                print(f'{time.strftime("%H:%M:%S")} {"done  " if ok else "FAILED"}'
                      f' {job["id"]} (exit {proc.returncode})', flush=True)
                try:
                    os.remove(lock_path(job))
                except OSError:
                    pass
                if a.on_done:
                    subprocess.call(a.on_done, shell=True)
                if not ok:
                    job['fails'] = job.get('fails', 0) + 1
                    if job['fails'] < 3:
                        pending.append(job)
        caps = dict((c.split('=')[0], int(c.split('=')[1])) for c in a.cap)
        skipped = []
        while len(running) < a.P and pending:
            job = pending.pop(0)
            # A cap only holds while other work is waiting for the slot.
            full = [pre for pre, n in caps.items() if job['id'].startswith(pre)
                    and sum(j['id'].startswith(pre) for j, _ in running) >= n
                    and any(not q['id'].startswith(pre) for q in pending)]
            if full:
                skipped.append(job)
                continue
            if J.is_done(job) or not claim(job):
                continue
            log = open(os.path.join(LOGS, job['id'] + '.log'), 'a')
            log.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} start\n')
            log.flush()
            env = dict(os.environ, PYTHONUNBUFFERED='1', **job.get('env', {}))
            proc = subprocess.Popen([a.python] + job['argv'], cwd=J.ROOT,
                                    stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((job, proc))
            print(f'{time.strftime("%H:%M:%S")} start  {job["id"]}', flush=True)
        pending = skipped + pending
        touch_locks(running)
        time.sleep(5)
    print('queue empty', flush=True)


if __name__ == '__main__':
    main()

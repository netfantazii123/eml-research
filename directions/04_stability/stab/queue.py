"""
queue.py — a resumable job queue that survives kills, power cuts and restarts.

    python -m stab.queue run jobs/short.txt -P 4      # start / resume
    python -m stab.queue status jobs/short.txt

A jobs file has one job per line: the arguments of `python -m stab.medium`
(or any module given as `module=stab.xxx` first). A job is done when it
exited 0 (the module itself also skips a job whose result file exists), and
all state is on disk next to the results:

    queue/<jobsfile>/locks/<n>      a running job: {"pid", "host", "t"}
    queue/<jobsfile>/done/<n>       exit code 0 seen
    queue/<jobsfile>/fail/<n>       non-zero exit (retried up to 2 times)

A lock whose pid is not alive on this host, or whose host is another machine
and which is older than 6 h, is stale and is taken over. Every run resumes
from its own per-generation checkpoint, so a killed job loses at most one
generation. Running the same command again is all a restart needs.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST = socket.gethostname()


def _jobs(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith('#')]


def _qdir(path):
    return os.path.join(HERE, 'queue', os.path.splitext(os.path.basename(path))[0])


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _try_lock(lock):
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    if os.path.exists(lock):
        try:
            with open(lock) as f:
                d = json.load(f)
        except Exception:
            d = {'host': HOST, 'pid': -1, 't': 0}
        if d['host'] == HOST and (_alive(d['pid']) or _alive(d.get('child', -1))):
            return False
        if d['host'] != HOST and time.time() - d['t'] < 6 * 3600:
            return False
        os.remove(lock)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w') as f:
        json.dump({'pid': os.getpid(), 'host': HOST, 't': time.time()}, f)
    return True


def _cmd(line):
    parts = line.split()
    mod = 'stab.medium'
    if parts and parts[0].startswith('module='):
        mod = parts.pop(0).split('=', 1)[1]
    return [sys.executable, '-m', mod] + parts


def worker(path, wid):
    q = _qdir(path)
    logs = os.path.join(HERE, 'logs', os.path.basename(q))
    os.makedirs(logs, exist_ok=True)
    while True:
        jobs = _jobs(path)
        ran = False
        for n, line in enumerate(jobs):
            if os.path.exists(os.path.join(q, 'done', str(n))):
                continue
            fails = os.path.join(q, 'fail', str(n))
            nf = int(open(fails).read()) if os.path.exists(fails) else 0
            if nf >= 3:
                continue
            lock = os.path.join(q, 'locks', str(n))
            if not _try_lock(lock):
                continue
            ran = True
            with open(os.path.join(logs, f'{n}.log'), 'a') as log:
                log.write(f'\n=== {time.ctime()} {HOST} w{wid}: {line}\n')
                log.flush()
                ch = subprocess.Popen(_cmd(line), cwd=HERE, stdout=log,
                                      stderr=subprocess.STDOUT)
                with open(lock, 'w') as f:
                    json.dump({'pid': os.getpid(), 'child': ch.pid,
                               'host': HOST, 't': time.time()}, f)
                rc = ch.wait()
            mark = 'done' if rc == 0 else 'fail'
            os.makedirs(os.path.join(q, mark), exist_ok=True)
            if rc == 0:
                open(os.path.join(q, 'done', str(n)), 'w').write(time.ctime())
            else:
                open(fails, 'w').write(str(nf + 1))
            os.remove(lock)
            break                       # re-read the jobs file (it may grow)
        if not ran:
            return


def status(path):
    q = _qdir(path)
    jobs = _jobs(path)
    d = sum(os.path.exists(os.path.join(q, 'done', str(n))) for n in range(len(jobs)))
    r = len(os.listdir(os.path.join(q, 'locks'))) if os.path.isdir(os.path.join(q, 'locks')) else 0
    fl = os.listdir(os.path.join(q, 'fail')) if os.path.isdir(os.path.join(q, 'fail')) else []
    print(f'{path}: {d}/{len(jobs)} done, {r} running, failed {sorted(fl)}')


def main():
    cmd, path = sys.argv[1], sys.argv[2]
    P = int(sys.argv[sys.argv.index('-P') + 1]) if '-P' in sys.argv else 1
    if cmd == 'status':
        return status(path)
    procs = [subprocess.Popen([sys.executable, '-m', 'stab.queue', 'worker', path, str(i)],
                              cwd=HERE) for i in range(P)] if cmd == 'run' else []
    if cmd == 'worker':
        return worker(path, int(sys.argv[3]))
    for p in procs:
        p.wait()
    status(path)


if __name__ == '__main__':
    main()

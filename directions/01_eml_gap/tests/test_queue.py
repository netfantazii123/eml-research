"""Two queue processes on one job list run every job exactly once, and a job
whose worker was killed is picked up again by the next queue run."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(HERE, 'queue_run.py')


def test_two_queues_no_double_run(tmp_path):
    jobs = tmp_path / 'jobs.txt'
    outs = [str(tmp_path / f'out{i}') for i in range(6)]
    jobs.write_text(''.join(f'selftest 0.5 {o}\n' for o in outs))
    ps = [subprocess.Popen([sys.executable, Q, str(jobs), '-P', '3'])
          for _ in range(2)]
    for p in ps:
        p.wait(timeout=60)
    for o in outs:
        assert open(o).read() == 'ok'
        assert len(open(o + '.runs').read().split()) == 1


def test_killed_queue_job_is_retaken(tmp_path):
    jobs = tmp_path / 'jobs.txt'
    out = str(tmp_path / 'slow')
    jobs.write_text(f'selftest 30 {out}\n')
    p = subprocess.Popen([sys.executable, Q, str(jobs), '-P', '1'],
                         start_new_session=True)
    time.sleep(3)
    os.killpg(p.pid, 9)                  # power cut: queue and job die
    p.wait()
    assert not os.path.exists(out)
    jobs.write_text(f'selftest 0.1 {out}\n')
    subprocess.run([sys.executable, Q, str(jobs), '-P', '1'], timeout=60)
    assert open(out).read() == 'ok'

"""Many workers on one queue: every job runs exactly once (the old
stale-lock check could start a job 2-3 times)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_each_job_once(tmp_path):
    out = tmp_path / 'ran.txt'
    jobs = tmp_path / 'qtest.txt'
    jobs.write_text(''.join(f'module=stab._testjob {out} {i}\n' for i in range(60)))
    env = dict(os.environ, STAB_SITE='pytest')
    subprocess.check_call([sys.executable, '-m', 'stab.queue', 'run', str(jobs),
                           '-P', '12'], cwd=HERE, env=env)
    ran = out.read_text().split()
    assert sorted(ran, key=int) == [str(i) for i in range(60)]
    import shutil
    for n in ('queue_pytest', 'logs_pytest'):
        shutil.rmtree(os.path.join(HERE, n), ignore_errors=True)

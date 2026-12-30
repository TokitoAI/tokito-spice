"""Resource-bounded subprocess runner (single CPU, no network need, scratch cwd/HOME)."""
import os
import resource
import signal
import subprocess
import time

SAFE_PATH = "/usr/bin:/bin"


def _limits(cpu_s, as_bytes, fsize):
    def pre():
        try:
            os.sched_setaffinity(0, {0})          # single CPU
        except (AttributeError, OSError):
            pass
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
        resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    return pre


def run_bounded(argv, cwd, stdout_path, stderr_path, wall_s=30, as_gb=3.0, fsize_mb=400, env_extra=None):
    """Run argv with stdin closed, stdout/stderr to files, wall+CPU+memory+file-size limits.
    Returns dict(rc, wall, timed_out, signal)."""
    env = {"PATH": SAFE_PATH, "HOME": cwd, "TMPDIR": cwd, "LANG": "C", "LC_ALL": "C",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "RUST_BACKTRACE": "0"}
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    with open(stdout_path, "wb") as so, open(stderr_path, "wb") as se:
        p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                             preexec_fn=_limits(int(wall_s) + 5, int(as_gb * 2 ** 30), fsize_mb * 2 ** 20))
        timed_out = False
        try:
            p.wait(timeout=wall_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        else:
            try:
                os.killpg(p.pid, signal.SIGKILL)   # reap stragglers
            except ProcessLookupError:
                pass
    rc = p.returncode
    return dict(rc=rc, wall=round(time.time() - t0, 3), timed_out=timed_out,
                signal=(-rc if rc is not None and rc < 0 else None))

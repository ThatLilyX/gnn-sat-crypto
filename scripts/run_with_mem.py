"""Run a command and report wall time plus peak RSS of the main process and of the whole
process tree (main + joblib/loky workers + solver subprocesses), sampled every 0.25 s.

    python scripts/run_with_mem.py -- <command> [args...]
"""
import subprocess
import sys
import time

import psutil


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    t0 = time.perf_counter()
    proc = subprocess.Popen(argv)
    p = psutil.Process(proc.pid)
    peak_main = peak_tree = peak_procs = 0
    while proc.poll() is None:
        try:
            procs = [p] + p.children(recursive=True)
            rss = []
            for q in procs:
                try:
                    rss.append(q.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak_main = max(peak_main, rss[0] if rss else 0)
            peak_tree = max(peak_tree, sum(rss))
            peak_procs = max(peak_procs, len(rss))
        except psutil.NoSuchProcess:
            pass
        time.sleep(0.25)
    wall = time.perf_counter() - t0
    gb = 1024 ** 3
    print(f"[run_with_mem] exit={proc.returncode} wall={wall:.1f}s peak_main_rss={peak_main / gb:.2f}GB "
          f"peak_tree_rss={peak_tree / gb:.2f}GB peak_procs={peak_procs}", file=sys.stderr)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()

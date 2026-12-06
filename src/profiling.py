"""
Per-phase wall times, peak RAM and peak GPU memory for train_rlaf.py.

Every iteration appends one row to <model_dir>/timing.csv. At the end, <model_dir>/timing_summary.json projects the
cost of a full run (training.iterations -> full_run_iterations) from the measured iterations.
"""
import json
import os
import threading
import time
from collections import defaultdict

import numpy as np
import psutil
import torch

GB = 1024 ** 3


class ResourceMonitor:
    """ Samples RSS of this process and of its whole process tree (solver workers, solver subprocesses). """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.proc = psutil.Process()
        self.peak_main = self.peak_tree = 0
        self.total_peak_main = self.total_peak_tree = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        try:
            main = self.proc.memory_info().rss
            tree = main
            for child in self.proc.children(recursive=True):
                try:
                    tree += child.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            return
        self.peak_main, self.peak_tree = max(self.peak_main, main), max(self.peak_tree, tree)
        self.total_peak_main = max(self.total_peak_main, main)
        self.total_peak_tree = max(self.total_peak_tree, tree)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def reset_peaks(self) -> tuple[float, float]:
        """ Returns the peaks since the last reset in GB, and resets them. """
        self._sample()
        peaks = self.peak_main / GB, self.peak_tree / GB
        self.peak_main = self.peak_tree = 0
        return peaks

    def stop(self) -> None:
        self._stop.set()


class RunProfiler:

    def __init__(self, model_dir: str, iterations: int, val_interval: int, full_run_iterations: int = 2000,
                 keep_csv: bool = False):
        os.makedirs(model_dir, exist_ok=True)
        self.csv_path = os.path.join(model_dir, "timing.csv")
        self.summary_path = os.path.join(model_dir, "timing_summary.json")
        self.iterations, self.val_interval, self.full_run_iterations = iterations, val_interval, full_run_iterations
        self.cuda = torch.cuda.is_available()
        self.monitor = ResourceMonitor()
        self.setup = {}
        self.rows = []
        self._phases = defaultdict(float)
        self._iter_start = None
        self._last = time.perf_counter()
        if os.path.exists(self.csv_path) and not keep_csv:  # keep_csv: resumed run appends
            os.remove(self.csv_path)

    def mark(self, name: str) -> None:
        """ Charges the time since the previous mark (or the start of the iteration) to phase `name`. """
        if self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        target = self.setup if self._iter_start is None else self._phases
        target[name] = target.get(name, 0.0) + now - self._last
        self._last = now

    def start_iteration(self) -> None:
        if self._iter_start is None:  # end of setup: record setup-phase peaks separately
            main, tree = self.monitor.reset_peaks()
            self.setup.update(peak_rss_main_gb=main, peak_rss_tree_gb=tree)
        self._phases = defaultdict(float)
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._iter_start = self._last = time.perf_counter()

    def end_iteration(self, iteration: int, num_solver_calls: int) -> dict:
        main, tree = self.monitor.reset_peaks()
        row = {"iteration": iteration, "total_s": time.perf_counter() - self._iter_start,
               **{f"{k}_s": v for k, v in self._phases.items()},
               "solver_calls": num_solver_calls, "peak_rss_main_gb": main, "peak_rss_tree_gb": tree}
        if self.cuda:
            row["peak_gpu_allocated_gb"] = torch.cuda.max_memory_allocated() / GB
            row["peak_gpu_reserved_gb"] = torch.cuda.max_memory_reserved() / GB
        self.rows.append(row)
        header = not os.path.exists(self.csv_path)
        cols = ["iteration", "total_s", "val_s", "sample_s", "solve_s", "build_s", "update_s", "ckpt_s",
                "solver_calls", "peak_rss_main_gb", "peak_rss_tree_gb", "peak_gpu_allocated_gb", "peak_gpu_reserved_gb"]
        with open(self.csv_path, "a") as fp:
            if header:
                fp.write(",".join(cols) + "\n")
            fp.write(",".join(f"{row.get(c, 0.0):.4g}" if c != "iteration" else str(iteration) for c in cols) + "\n")
        print("timing: " + ", ".join(f"{k}={v:.3g}" for k, v in row.items() if k != "iteration"))
        return row

    def finish(self) -> dict:
        self.monitor.stop()
        rows = self.rows[1:] if len(self.rows) > 1 else self.rows  # iteration 0 includes warm-up
        no_val = [r["total_s"] - r.get("val_s", 0.0) for r in rows]
        val = [r["val_s"] for r in rows if r.get("val_s", 0.0) > 0] or [r["val_s"] for r in self.rows if "val_s" in r]
        per_iter = float(np.mean(no_val))
        per_val = float(np.mean(val)) if val else 0.0
        k = self.full_run_iterations
        setup_s = sum(v for key, v in self.setup.items() if not key.startswith("peak"))
        projected = setup_s + k * per_iter + int(np.ceil(k / self.val_interval)) * per_val
        phases = sorted({key for r in rows for key in r if key.endswith("_s") and key != "total_s"})
        summary = {
            "measured_iterations": len(self.rows),
            "setup": self.setup,
            "mean_phase_s_excluding_iteration_0": {p: float(np.mean([r.get(p, 0.0) for r in rows])) for p in phases},
            "mean_iteration_s_without_validation": per_iter,
            "mean_validation_s": per_val,
            "full_run_iterations": k,
            "projected_full_run_h": projected / 3600,
            "peak_rss_main_gb": self.monitor.total_peak_main / GB,
            "peak_rss_tree_gb": self.monitor.total_peak_tree / GB,
        }
        if self.cuda:
            summary["peak_gpu_allocated_gb"] = max(r["peak_gpu_allocated_gb"] for r in self.rows)
            summary["peak_gpu_reserved_gb"] = max(r["peak_gpu_reserved_gb"] for r in self.rows)
            summary["gpu"] = torch.cuda.get_device_name(0)
            summary["gpu_total_gb"] = torch.cuda.get_device_properties(0).total_memory / GB
        with open(self.summary_path, "w") as fp:
            json.dump(summary, fp, indent=2)
        print(json.dumps(summary, indent=2))
        return summary

"""Unlabelled CNFs load for prediction, and the harness reads the predictions of the split it scores."""
import os

import numpy as np

from coretask.data import load_instance
from eval_harness import core_var_params

CNF_TEXT = "p cnf 3 4\n1 2 0\n-1 2 0\n1 -2 3 0\n-2 0\n"


def write_cnf(folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "tiny.cnf")
    with open(path, "w") as f:
        f.write(CNF_TEXT)
    return path


def test_load_instance_without_labels(tmp_path):
    data = load_instance(write_cnf(tmp_path / "test10"))
    assert data is not None and data["var"].num_nodes == 3
    assert "y" not in data["var"]
    assert data["lit"].num_nodes == 6


def test_core_var_params_reads_split_named_preds(tmp_path):
    path = write_cnf(tmp_path / "data" / "val22")
    run = tmp_path / "run"
    run.mkdir()
    np.savez(run / "preds_val22.npz", **{"tiny.cnf": np.array([0.0, 0.5, 1.0], dtype=np.float32)})
    (params,) = core_var_params(f"core={run}:0.2", [path])
    np.testing.assert_allclose(params[:, 0], 0.0)
    np.testing.assert_allclose(params[:, 1], [1.0, 1.1, 1.2])


def test_summary_ratio_skips_timed_out_pairs(tmp_path):
    import pandas as pd
    from eval_harness import summarize
    base = {"seed": 1, "gnn_s": np.nan, "conflicts": 0, "propagations": 0, "cpu_s": 1.0, "wall_s": 1.0}
    plain = [{**base, "config": "plain", "instance": "a", "decisions": 100.0, "timeout": False},
             {**base, "config": "plain", "instance": "b", "decisions": np.nan, "timeout": True}]
    model = [{**base, "config": "m", "instance": "a", "decisions": 50.0, "timeout": False},
             {**base, "config": "m", "instance": "b", "decisions": 10.0, "timeout": False}]
    pd.DataFrame(plain).to_csv(tmp_path / "plain.csv", index=False)
    pd.DataFrame(model).to_csv(tmp_path / "m.csv", index=False)
    row = [line for line in summarize(str(tmp_path)).splitlines() if line.startswith("| m |")][0]
    assert "| 0.50x |" in row  # instance b is left out of both means

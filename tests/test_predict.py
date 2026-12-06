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

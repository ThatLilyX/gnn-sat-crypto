import os
import random

import hydra
import numpy as np
import pandas as pd
import torch

import wandb
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader
from torch_geometric.seed import seed_everything

from evaluate_guided_solver import load_checkpoint
from src.data.dataset import DimacsCNFDataset, RLTrainingDataset
from src.policy.evaluate import sample_var_params, compute_solver_stats
from src.model.model import GNN, init_model
from src.data.transform import AddNodeFeatures
from src.profiling import RunProfiler

from src.training.dpo import train_dpo
from src.training.grpo import train_grpo, get_grpo_advantage

import warnings
warnings.filterwarnings("ignore", category=UserWarning)


def log_solver_metrics(
        solver_stats: pd.DataFrame,
        iteration: int,
        global_step: int,
        prefix: str = "train",
        add_target_histogram: bool = False,
        target_stat: str = "decisions",
) -> None:
    keys = ["decisions", "conflicts", "propagations", "restarts", "CPU time"]
    metrics = {f"{prefix}/{key}": solver_stats[key].mean() for key in keys if key in solver_stats.columns}

    print(
        f"Solver metrics at iteration {iteration} ({prefix}): \n"
        + "\n".join(f"{key}: {val:.2f}" for key, val in metrics.items())
    )

    metrics[f"iteration"] = iteration
    metrics[f"global_step"] = global_step

    for key in keys:
        if key in metrics:
            metrics[f"{prefix}/{key}_histogram"] = wandb.Histogram(solver_stats[key])

    if add_target_histogram:
        grouped = solver_stats[["cnf_id", target_stat]].groupby("cnf_id")
        target_mean = grouped.mean().loc[solver_stats["cnf_id"]]
        target_mean = target_mean[target_stat].to_numpy()
        if not np.any(np.isnan(target_mean)):
            metrics[f"{prefix}/{target_stat}_histogram_mean"] = wandb.Histogram(target_mean)
        target_std = grouped.std().loc[solver_stats["cnf_id"]]
        target_std = target_std[target_stat].to_numpy()
        if not np.any(np.isnan(target_std)):
            metrics[f"{prefix}/{target_stat}_histogram_std"] = wandb.Histogram(target_std)

    wandb.log(metrics, step=global_step)


def save_model(model: GNN, cfg: DictConfig, checkpoint_name: str = "last") -> None:
    model_dir = cfg.model_dir
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    cfg_path = os.path.join(model_dir, "config.yaml")
    with open(cfg_path, "w") as f:
        OmegaConf.save(cfg, f)
    ckpt_path = os.path.join(model_dir, f"{checkpoint_name}.pt")
    state_dict = model.state_dict()
    torch.save(state_dict, ckpt_path)


@hydra.main(version_base=None, config_path="configs", config_name="config_train_rlaf")
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)
    print(OmegaConf.to_yaml(cfg))
    seed_everything(cfg.seed)

    wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.name,
        config=OmegaConf.to_container(cfg),
    )

    # per-phase wall times, peak RAM and GPU memory -> <model_dir>/timing.csv and timing_summary.json
    # Resume after a spot-GPU preemption: <model_dir>/last.pt is written at the end of every iteration.
    last_path = os.path.join(cfg.model_dir, "last.pt")
    resume_state = None
    if os.path.exists(last_path):
        resume_state = torch.load(last_path, map_location="cpu", weights_only=False)
        def comparable(c):  # extending a run (iterations) or changing the solver pool size is fine
            c = OmegaConf.create(c)
            c.training.iterations, c.solver.num_workers = 0, 0
            return OmegaConf.to_container(c)
        assert comparable(resume_state["cfg"]) == comparable(OmegaConf.to_container(cfg)), \
            f"{last_path} was written with a different config"
        print(f"Resuming from {last_path} after iteration {resume_state['iteration']}")
        if resume_state["iteration"] + 1 >= cfg.training.iterations:
            print(f"{cfg.model_name}: already finished, skipping")
            wandb.finish()
            return

    profiler = RunProfiler(
        model_dir=cfg.model_dir,
        iterations=cfg.training.iterations,
        val_interval=cfg.val_interval,
        full_run_iterations=OmegaConf.select(cfg, "full_run_iterations", default=2000),
        keep_csv=resume_state is not None,
    )

    if cfg.from_checkpoint is not None:
        model, transform, _ = load_checkpoint(cfg.from_checkpoint)
    else:
        transform = AddNodeFeatures()
        model = init_model(cfg, transform)

    # Solver workers read the CNF files themselves (compute_solver_stats passes paths), so the parsed clause
    # lists are not kept: ~1.5 MB per CRYPTO(22) instance, about 30 GB for the paper's 20K training set.
    profiler.mark("model_init")
    dataset_train = DimacsCNFDataset(
        path=cfg.dataset.train_path,
        transform=transform,
        keep_clauses=False,
    )
    profiler.mark("load_train")
    loader_train = DataLoader(
        dataset=dataset_train,
        batch_size=cfg.loader.batch_size,
        num_workers=cfg.loader.num_workers,
        shuffle=True,
    )

    dataset_val = DimacsCNFDataset(
        path=cfg.dataset.val_path,
        transform=transform,
        keep_clauses=False,
    )
    profiler.mark("load_val")
    loader_val = DataLoader(
        dataset=dataset_val,
        batch_size=cfg.loader.batch_size,
        num_workers=cfg.loader.num_workers,
        shuffle=False,
    )

    assert cfg.training.cnf_per_iter % cfg.loader.batch_size == 0
    train_sample_num_batches = cfg.training.cnf_per_iter // cfg.loader.batch_size

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device {device}")
    # Move the model before building the optimizer, so a resumed optimizer state
    # (loaded with map_location="cpu") is cast onto the same device as the params.
    model.to(device)

    optim = torch.optim.AdamW(
        params=model.parameters(),
        lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
        maximize=True,
    )

    warmup_iterations = 5
    def lr_lambda(step):
        if step < warmup_iterations:
            # Warmup from 0 to 1.0
            return float(step + 1) / float(warmup_iterations)
        else:
            return 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    if cfg.ckpt_interval is not None and resume_state is None:
        print(f"Saving checkpoint at iteration 0")
        save_model(model, cfg, f"iter=0")

    best_score = np.inf
    global_step = 0
    start_iteration = 0
    val_history = []
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        optim.load_state_dict(resume_state["optim"])
        sched.load_state_dict(resume_state["sched"])
        best_score, global_step = resume_state["best_score"], resume_state["global_step"]
        val_history = resume_state["val_history"]
        start_iteration = resume_state["iteration"] + 1
        rng = resume_state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])

    for iteration in range(start_iteration, cfg.training.iterations):
        print(f" ----------------------- {'GRPO' if cfg.method == 'grpo' else 'DPO'} Iteration {iteration} ----------------------- ")
        profiler.start_iteration()

        # validate if necessary
        if iteration % cfg.val_interval == 0:
            data_list_val = sample_var_params(
                model=model,
                loader=loader_val,
                num_samples=1,
                device=device,
                use_mode=True,
                scale_sigma=cfg.scale_sigma,
            )

            solver_stats_val = compute_solver_stats(
                dataset=dataset_val,
                data_list=data_list_val,
                num_workers=cfg.solver.num_workers,
                solver=cfg.solver.solver,
                **cfg.solver.params,
            )

            log_solver_metrics(
                solver_stats=solver_stats_val,
                iteration=iteration,
                global_step=global_step,
                prefix="val",
                add_target_histogram=True,
                target_stat=cfg.training.target_stat
            )

            score = solver_stats_val[cfg.training.target_stat].mean()
            val_history.append({"iteration": iteration, **{k: float(solver_stats_val[k].mean()) for k in
                                ["decisions", "conflicts", "propagations", "CPU time"] if k in solver_stats_val}})
            if score < best_score:
                print("Saving new best checkpoint")
                save_model(model, cfg, "best")
                best_score = score
            profiler.mark("val")

        data_list_train = sample_var_params(
            model=model,
            loader=loader_train,
            num_samples=cfg.training.num_samples,
            max_num_batches=train_sample_num_batches,
            device=device,
            scale_sigma=cfg.scale_sigma,
        )
        profiler.mark("sample")

        solver_stats = compute_solver_stats(
            dataset=dataset_train,
            data_list=data_list_train,
            num_workers=cfg.solver.num_workers,
            solver=cfg.solver.solver,
            **cfg.solver.params,
        )
        profiler.mark("solve")

        log_solver_metrics(
            solver_stats=solver_stats,
            iteration=iteration,
            global_step=global_step,
            prefix="train",
            add_target_histogram=True,
            target_stat=cfg.training.target_stat,
        )

        if cfg.method == "grpo":
            solver_stats["advantage"] = get_grpo_advantage(solver_stats, cfg.training.target_stat)
            iteration_dataset = RLTrainingDataset(
                data_list=data_list_train,
                solver_stats=solver_stats,
                target_stat="advantage",
                objective="maximize",
            )
        else:
            iteration_dataset = RLTrainingDataset(
                data_list=data_list_train,
                solver_stats=solver_stats,
                target_stat=cfg.training.target_stat
            )

        iteration_loader = DataLoader(
            dataset=iteration_dataset,
            batch_size=cfg.loader.batch_size,
            num_workers=cfg.loader.num_workers,
            shuffle=True
        )
        profiler.mark("build")

        if cfg.method == "grpo":
            global_step = train_grpo(
                model=model,
                optim=optim,
                sched=sched,
                loader=iteration_loader,
                steps=cfg.training.steps_per_iter,
                clip_ratio=cfg.training.clip_ratio,
                kl_penalty=cfg.training.kl_penalty,
                global_step=global_step,
                device=device,
                use_amp=cfg.training.use_amp,
                scale_sigma=cfg.scale_sigma,
            )
        else:
            global_step = train_dpo(
                model=model,
                optim=optim,
                sched=sched,
                loader=iteration_loader,
                steps=cfg.training.steps_per_iter,
                beta=cfg.training.beta,
                kl_penalty=cfg.training.kl_penalty,
                global_step=global_step,
                device=device,
                use_amp=cfg.training.use_amp,
                scale_sigma=cfg.scale_sigma,
            )
        profiler.mark("update")

        if cfg.ckpt_interval is not None and iteration % cfg.ckpt_interval == 0:
            print(f"Saving checkpoint at iteration {iteration}")
            save_model(model, cfg, f"iter={iteration}")
        state = {
            "cfg": OmegaConf.to_container(cfg), "iteration": iteration, "global_step": global_step,
            "best_score": best_score, "val_history": val_history,
            "model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        torch.save(state, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)  # atomic: a preemption mid-save leaves the old last.pt
        pd.DataFrame(val_history).to_csv(os.path.join(cfg.model_dir, "val_history.csv"), index=False)
        profiler.mark("ckpt")

        timing = profiler.end_iteration(iteration, num_solver_calls=len(solver_stats))
        wandb.log({f"timing/{k}": v for k, v in timing.items() if k != "iteration"}, step=global_step)

    profiler.finish()
    wandb.finish()


if __name__ == '__main__':
    main()

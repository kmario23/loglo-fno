"""
Training of LOGLO-FNO, in the two ways of the paper (Table 33):
  one-step (1-step)    the model predicts the state at t+1 from the state at t
  autoregressive (AR)  the model is rolled out over whole trajectories, and trained on all its predictions; used if
                       train.rollout_steps is set (diff_react2d)

Datasets (configs/dataset/): cns_turb2d, kflow2d, wave_gauss2d, ce_rp2d, diff_react2d, trl3d. Run through
scripts/train.py, which loads the Hydra config:
    python scripts/train.py dataset=kflow2d                            # one GPU
    torchrun --nproc_per_node=2 scripts/train.py dataset=kflow2d       # DistributedDataParallel over 2 GPUs
train.batch_size is the global batch size, split evenly over the GPUs.
Every val_every epochs the model is validated, and two checkpoints are kept in checkpoint_dir:
<run_name>.pt with the lowest validation MSE, and <run_name>_freq.pt with the lowest validation frequency error.
Datasets with a separate test split (wave_gauss2d, ce_rp2d, trl3d) evaluate both checkpoints on it after training.
Training stops early if the loss becomes NaN, and keeps the checkpoints saved until then.
"""
import contextlib
import math
import os
import time
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from loglo_fno.datasets import (
    CERP2DPoseidon_1StepDataset,
    CERP2DPoseidon_AutoRegDataset,
    CNS2DTurbPDEBench_1StepDataset,
    CNS2DTurbPDEBench_AutoRegDataset,
    DiffReact2DPDEBench_1StepDataset,
    DiffReact2DPDEBench_AutoRegDataset,
    KolmogorovFlow2DMNO_1StepDataset,
    KolmogorovFlow2DMNO_AutoRegDataset,
    SampleDataset,
    TheWellTurbRad3D_1StepMultiHDF5Dataset,
    TheWellTurbRad3D_AutoregEvalMultiHDF5Dataset,
    WaveGauss2DPoseidon_1StepDataset,
    WaveGauss2DPoseidon_AutoRegDataset,
)
from loglo_fno.losses import RadialBinnedSpectralLoss, RelativeL2Loss, SPHERELoss2D, SPHERELoss3D
from loglo_fno.model import LOGLO_FNO, rollout
from loglo_fno.utils import GPUMemoryTracker, highfreq_dynamic_gaussian_noise, num_trainable_params, set_random_seeds

TIME_FUTURE = 1   # states that the model predicts per call; rollouts call it repeatedly

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]   # (xx, yy, grid, pde_param)


def num_initial_states(cfg: DictConfig) -> int:
    """States that the model takes as input: dataset.initial_step, or 1 where it is not set"""
    return cfg.dataset.get("initial_step", 1)


def build_dataset(cfg: DictConfig, split: str, rollout_steps: int | None = None) -> SampleDataset | None:
    """
    Dataset of a split ("train", "val" or "test"): one-step samples, i.e. the initial states and the next one, or with
    rollout_steps, trajectories of rollout_steps states (including the initial ones) for autoregressive training and
    evaluation.
    cns_turb2d, kflow2d and diff_react2d have no separate test split (None): they validate on their held-out
    trajectories.
    """
    data, initial_step = cfg.dataset, num_initial_states(cfg)
    if data.name == "cns_turb2d":
        if split == "test":
            return None
        common: dict[str, Any] = {"reduced_resolution": data.reduced_resolution, "initial_step": initial_step,
                                  "if_test": split == "val"}
        if rollout_steps is None:
            return CNS2DTurbPDEBench_1StepDataset(data.path, **common)
        return CNS2DTurbPDEBench_AutoRegDataset(data.path, rollout_steps=rollout_steps, **common)
    if data.name == "kflow2d":
        if split == "test":
            return None
        common = {"reduced_resolution": data.reduced_resolution, "initial_step": initial_step,
                  "if_test": split == "val"}
        if rollout_steps is None:
            return KolmogorovFlow2DMNO_1StepDataset(data.path, **common)
        return KolmogorovFlow2DMNO_AutoRegDataset(data.path, rollout_steps=rollout_steps, **common)
    if data.name == "trl3d":
        directory = {"train": data.train_split, "val": data.val_split, "test": data.get("test_split")}[split]
        if directory is None:   # e.g. test_split: null
            return None
        common = {"initial_step": initial_step, "reduced_resolution": data.reduced_resolution,
                  "normalize_data": data.normalize}
        files = [os.path.join(data.path, directory, "*.hdf5")]
        if rollout_steps is None:
            return TheWellTurbRad3D_1StepMultiHDF5Dataset(files, **common)
        return TheWellTurbRad3D_AutoregEvalMultiHDF5Dataset(files, rollout_steps=rollout_steps, **common)
    if data.name in ("wave_gauss2d", "ce_rp2d"):
        if split == "test" and data.get("test_split") is None:
            return None
        common = {"split": split, "reduced_resolution": data.reduced_resolution, "initial_step": initial_step,
                  "normalize_data": data.normalize}
        if data.name == "wave_gauss2d":
            if rollout_steps is None:
                return WaveGauss2DPoseidon_1StepDataset(data.path, **common)
            return WaveGauss2DPoseidon_AutoRegDataset(data.path, rollout_steps=rollout_steps, **common)
        if rollout_steps is None:
            return CERP2DPoseidon_1StepDataset(data.path, **common)
        return CERP2DPoseidon_AutoRegDataset(data.path, rollout_steps=rollout_steps, **common)
    if data.name == "diff_react2d":
        if split == "test":
            return None
        common = {"reduced_resolution": data.reduced_resolution, "initial_step": initial_step,
                  "if_test": split == "val"}
        if rollout_steps is None:
            return DiffReact2DPDEBench_1StepDataset(data.path, **common)
        return DiffReact2DPDEBench_AutoRegDataset(data.path, rollout_steps=rollout_steps, **common)
    raise ValueError(f"Unknown dataset: {data.name}")


def patch_sizes(cfg: DictConfig) -> list[int | tuple[int, ...]]:
    """model.patch_sizes as ints or tuples (one size per spatial dim)"""
    sizes = cast(list[Any], OmegaConf.to_container(cfg.model.patch_sizes))
    return [p if isinstance(p, int) else tuple(p) for p in sizes]


def build_model(cfg: DictConfig) -> LOGLO_FNO:
    data, m = cfg.dataset, cfg.model
    return LOGLO_FNO(in_channels=data.num_channels,
                     out_channels=data.num_channels,
                     hidden_channels=m.width,
                     num_layers=m.num_layers,
                     global_modes=m.modes,
                     spatial_dim=data.spatial_dim,
                     patch_sizes=patch_sizes(cfg),
                     use_hfp=m.use_hfp,
                     apply_highfreq_noise=m.apply_highfreq_noise,
                     noise_scale_factor=m.noise_scale_factor,
                     highfreq_noise_fn=highfreq_dynamic_gaussian_noise if m.apply_highfreq_noise else None,
                     initial_step=num_initial_states(cfg),
                     time_future=TIME_FUTURE,
                     use_pde_param=m.use_pde_param,
                     pde_param_dim=data.pde_param_dim,
                     share_local_spectral_convs_across_layers=m.share_local_spectral_convs_across_layers,
                     share_fno_skip_global_local=m.share_fno_skip_global_local,
                     use_warp=m.get("use_warp", False))   # checkpoints written before use_warp existed lack it


def build_optimizer(cfg: DictConfig, parameters: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
    o = cfg.optim
    if o.name == "adam":
        return torch.optim.Adam(parameters, lr=o.lr, weight_decay=o.weight_decay)
    if o.name == "adamw":
        return torch.optim.AdamW(parameters, lr=o.lr, weight_decay=o.weight_decay, amsgrad=o.amsgrad)
    raise ValueError(f"Unknown optimizer: {o.name}")


def build_scheduler(cfg: DictConfig, optimizer: torch.optim.Optimizer,
                    steps_per_epoch: int) -> torch.optim.lr_scheduler.LRScheduler:
    s = cfg.scheduler
    if s.name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=s.step_size, gamma=s.gamma)
    if s.name == "MultiStepLR":
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(s.milestones), gamma=s.gamma)
    if s.name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    if s.name == "OneCycleLR":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.optim.lr, epochs=cfg.train.epochs,
                                                   steps_per_epoch=steps_per_epoch)
    raise ValueError(f"Unknown scheduler: {s.name}")


class TrainingLosses:
    """
    The training objective, and the metrics logged for each batch. The metrics are averaged over the predicted steps;
    in the objective, the MSE of the steps of an autoregressive rollout is summed.
    spatial_shape: shape of the grid of the fields, e.g. (128, 128)
    """

    def __init__(self, cfg: DictConfig, spatial_shape: tuple[int, ...]):
        t = cfg.train
        if t.objective not in ("mse", "rel_l2"):
            raise ValueError(f"Unknown objective: {t.objective}")
        self.objective = t.objective
        # the terms summed into the objective, e.g. ["mse", "freq", "sphere"]
        self.objective_terms = ([t.objective] + (["freq"] if t.radial_binned_spectral_loss else [])
                                + (["sphere"] if t.sphere_loss else []))
        self.rel_l2 = RelativeL2Loss()
        # also computed as a metric ("freq") when it is not part of the objective, unless the grid is too small for it
        radial_binned_spectral_loss = RadialBinnedSpectralLoss(
            domain_lengths=tuple(t.radial_binned_spectral_loss_domain_lengths),
            i_low=t.radial_binned_spectral_loss_i_low, i_high=t.radial_binned_spectral_loss_i_high,
            bands=tuple(t.radial_binned_spectral_loss_bands))
        if t.radial_binned_spectral_loss:
            radial_binned_spectral_loss.check_grid(spatial_shape)
        self.radial_binned_spectral_loss = (None if radial_binned_spectral_loss.empty_bands(spatial_shape)
                                            else radial_binned_spectral_loss)
        self.sphere_loss: nn.Module | None = None
        if t.sphere_loss:
            patch_size = t.sphere_loss_patch_size or patch_sizes(cfg)[-1]
            patch_size = patch_size if isinstance(patch_size, int) else tuple(patch_size)
            if cfg.dataset.spatial_dim == 2:
                if not isinstance(patch_size, int):
                    if len(set(patch_size)) != 1:
                        raise ValueError(f"The 2D SPHERE loss needs square patches, got {patch_size}")
                    patch_size = patch_size[0]
                self.sphere_loss = SPHERELoss2D(patch_size=patch_size)
            else:
                self.sphere_loss = SPHERELoss3D(patch_size=patch_size)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """
        pred, target: [batch, *spatial, predicted steps, channels]
        Returns the objective to minimize and a dict of the metrics as floats
        """
        metrics = {"mse": F.mse_loss(pred, target), "rel_l2": self.rel_l2(pred, target)}
        if self.radial_binned_spectral_loss is not None:
            metrics["freq"] = self.radial_binned_spectral_loss(pred, target)
        objective = metrics[self.objective]
        if self.objective == "mse":
            objective = objective * pred.shape[-2]
        if "freq" in self.objective_terms:
            objective = objective + metrics["freq"]
        if self.sphere_loss is not None:
            metrics["sphere"] = self.sphere_loss(pred, target)
            objective = objective + metrics["sphere"]
        metrics["objective"] = objective
        return objective, {name: value.item() for name, value in metrics.items()}


def run_epoch(model: nn.Module, loader: Iterable[Batch], losses: TrainingLosses, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None,
              scheduler: torch.optim.lr_scheduler.LRScheduler | None = None, train_cfg: DictConfig | None = None,
              mem_tracker: GPUMemoryTracker | None = None) -> dict[str, float]:
    """
    One pass over loader, which trains the model if an optimizer is given (and steps the scheduler, if given, every
    batch); train_cfg (cfg.train) sets the gradient clipping. Returns the metrics averaged over the samples of all
    processes.
    """
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    num_samples = 0

    with torch.set_grad_enabled(training):
        for xx, yy, grid, pde_param in loader:
            # xx: [batch, *spatial, initial states, channels], yy: the initial states followed by those to predict
            xx, yy, grid, pde_param = (t.to(device, non_blocking=True) for t in (xx, yy, grid, pde_param))
            target = yy[..., xx.shape[-2]:, :]   # [batch, *spatial, predicted steps, channels]; one step or a rollout

            with mem_tracker if mem_tracker is not None else contextlib.nullcontext():
                pred = rollout(model, xx, grid, pde_param, num_steps=target.shape[-2])
                objective, metrics = losses(pred, target)
                if optimizer is not None:
                    optimizer.zero_grad()
                    objective.backward()
                    if train_cfg is not None and train_cfg.grad_clip_norm is not None:
                        nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
                    if train_cfg is not None and train_cfg.grad_clip_value is not None:
                        nn.utils.clip_grad_value_(model.parameters(), train_cfg.grad_clip_value)

            if optimizer is not None:
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            batch_size = yy.shape[0]
            num_samples += batch_size
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value * batch_size

    # sum over the processes (DistributedDataParallel), then average over the samples
    names = sorted(totals)
    sums = torch.tensor([totals[name] for name in names] + [num_samples], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(sums)
    return {name: (sums[i] / sums[-1]).item() for i, name in enumerate(names)}


def run_name(cfg: DictConfig) -> str:
    """Checkpoint (and wandb run) name: cfg.run_name, or one built from the main settings"""
    if cfg.run_name:
        return cfg.run_name
    m, t = cfg.model, cfg.train
    largest_patch = patch_sizes(cfg)[-1]
    patch_label = largest_patch if isinstance(largest_patch, int) else "x".join(map(str, largest_patch))
    name = (f"{cfg.dataset.name}_loglofno_modes{m.modes}_width{m.width}_psize{patch_label}_lr{cfg.optim.lr:g}"
            f"_seed{cfg.seed}")
    if t.radial_binned_spectral_loss:
        name += (f"_radial_binned_spectral_loss_iLow{t.radial_binned_spectral_loss_i_low}"
                 f"_iHigh{t.radial_binned_spectral_loss_i_high}")
        if set(t.radial_binned_spectral_loss_bands) != {"mid", "high"}:
            name += "_bands-" + "-".join(t.radial_binned_spectral_loss_bands)
    if t.rollout_steps is not None:
        name += f"_ar{t.rollout_steps}"   # autoregressive training
    if m.get("use_warp", False):
        name += "_warp"   # keeps the checkpoints of the Warp and PyTorch runs apart
    return name


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def save_checkpoint(path: Path, model: nn.Module, epoch: int, val_metrics: dict[str, float], cfg: DictConfig) -> None:
    torch.save({"epoch": epoch,
                "model_state_dict": _unwrap(model).state_dict(),
                "val_metrics": val_metrics,
                "config": OmegaConf.to_container(cfg, resolve=True)},
               path)


def test_checkpoints(model: nn.Module, checkpoint_paths: Sequence[Path], test_loader: Iterable[Batch],
                     losses: TrainingLosses, device: torch.device, is_main: bool) -> dict[str, float]:
    """
    Evaluates each checkpoint on the test split, and stores the metrics in it ("test_metrics").
    Returns the metrics as {"test/<metric>" for the first checkpoint, "test_<suffix>/<metric>" for the others}.
    """
    if dist.is_initialized():
        dist.barrier()   # rank 0 has written the checkpoints
    unwrapped = _unwrap(model)
    results = {}
    for i, path in enumerate(checkpoint_paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        unwrapped.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = run_epoch(model, test_loader, losses, device)
        prefix = "test" if i == 0 else "test_" + path.stem.rsplit("_", 1)[-1]
        results.update({f"{prefix}/{metric}": value for metric, value in test_metrics.items()})
        if is_main:
            print(f"test, {path.name} (epoch {checkpoint['epoch']}): "
                  + ", ".join(f"{metric} {value:.5g}" for metric, value in test_metrics.items()), flush=True)
            checkpoint["test_metrics"] = test_metrics
            torch.save(checkpoint, path)
    return results


def setup_distributed() -> tuple[int, int, torch.device]:
    """
    Returns (rank, world_size, device). Under torchrun every process trains on its own GPU;
    otherwise there is a single process.
    """
    if "WORLD_SIZE" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    return dist.get_rank(), dist.get_world_size(), device


def build_loader(dataset: SampleDataset, cfg: DictConfig, shuffle: bool, rank: int, world_size: int) -> DataLoader:
    """DataLoader of this process: with several processes, each gets its own shard of the dataset"""
    sampler: DistributedSampler | None = None
    if world_size > 1:
        # pads the shards to equal length by repeating a few samples when len(dataset) % world_size != 0
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, seed=cfg.seed)
    return DataLoader(dataset, batch_size=cfg.train.batch_size // world_size, shuffle=shuffle and sampler is None,
                      sampler=sampler, num_workers=cfg.train.num_workers, pin_memory=True)


def run_training(cfg: DictConfig) -> None:
    rank, world_size, device = setup_distributed()
    is_main = rank == 0
    if cfg.train.batch_size % world_size != 0:
        raise ValueError(f"train.batch_size={cfg.train.batch_size} must be divisible by the number of GPUs "
                         f"({world_size})")
    if cfg.train.rollout_steps is None and num_initial_states(cfg) != 1:
        raise ValueError(f"One-step training uses one input state, got dataset.initial_step={num_initial_states(cfg)}; "
                         f"set train.rollout_steps for autoregressive training with more")
    if cfg.train.val_every != 1 and is_main:
        last_validated = (cfg.train.epochs - 1) // cfg.train.val_every * cfg.train.val_every
        warnings.warn(f"train.val_every={cfg.train.val_every}: checkpoints are only saved in validated epochs, the "
                      f"last of which is epoch {last_validated} of 0..{cfg.train.epochs - 1}", stacklevel=2)

    # different noise and data order per process; DDP copies rank 0's initial weights
    set_random_seeds(cfg.seed + rank)
    torch.set_float32_matmul_precision("high")  # use TF32 when supported
    if is_main:
        print(OmegaConf.to_yaml(cfg, resolve=True), flush=True)

    train_data, val_data, test_data = (build_dataset(cfg, split, rollout_steps=cfg.train.rollout_steps)
                                       for split in ("train", "val", "test"))
    if train_data is None or val_data is None:
        raise ValueError(f"{cfg.dataset.name} needs a training and a validation split")
    train_loader = build_loader(train_data, cfg, shuffle=True, rank=rank, world_size=world_size)
    val_loader = build_loader(val_data, cfg, shuffle=False, rank=rank, world_size=world_size)

    model: nn.Module = build_model(cfg).to(device)
    if is_main:
        xx, yy, grid, _ = train_data[0]
        num_test = len(test_data) if test_data is not None else 0
        print(f"{len(train_data)} training, {len(val_data)} validation and {num_test} test samples; "
              f"input {tuple(xx.shape)}, target {tuple(yy[..., xx.shape[-2]:, :].shape)}, grid {tuple(grid.shape)}")
        print(model)
        print(f"Total parameters = {num_trainable_params(model)}")
        print(f"{world_size} process(es); batch size {cfg.train.batch_size // world_size} per GPU, "
              f"{cfg.train.batch_size} in total", flush=True)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)

    optimizer = build_optimizer(cfg, model.parameters())
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=len(train_loader))
    step_scheduler_every_batch = cfg.scheduler.name == "OneCycleLR"
    losses = TrainingLosses(cfg, spatial_shape=tuple(train_data.grid.shape[:-1]))

    # checkpoints are kept for the lowest validation MSE ("mse") and frequency error ("freq")
    checkpoint_dir = Path(cfg.checkpoint_dir)
    name = run_name(cfg)
    checkpoint_paths = {"mse": checkpoint_dir / f"{name}.pt"}
    if losses.radial_binned_spectral_loss is not None:
        checkpoint_paths["freq"] = checkpoint_dir / f"{name}_freq.pt"
    best_val = {metric: math.inf for metric in checkpoint_paths}

    wandb_run = None
    if is_main:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"Objective: {' + '.join(losses.objective_terms)}")
        if losses.radial_binned_spectral_loss is None:
            print("The radial binned spectral loss is not used, and not logged either, since the grid is too small for "
                  "its frequency bands")
        elif "freq" not in losses.objective_terms:
            print("The radial binned spectral loss is not used for training, only logged (freq)")
        print(f"Checkpoints: {' and '.join(map(str, checkpoint_paths.values()))}", flush=True)
        if cfg.wandb.enabled:
            import wandb
            wandb_run = wandb.init(name=name, project=cfg.wandb.project, entity=cfg.wandb.entity, group=cfg.wandb.group,
                                   config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)))

    mem_tracker = GPUMemoryTracker(device)

    for epoch in range(cfg.train.epochs):
        start = time.perf_counter()
        lr = float(scheduler.get_last_lr()[0])
        mem_tracker.enabled = epoch == 0   # peak GPU memory, measured on the first epoch only
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)   # a different shuffle every epoch

        train_metrics = run_epoch(model, train_loader, losses, device, optimizer,
                                  scheduler=scheduler if step_scheduler_every_batch else None,
                                  train_cfg=cfg.train, mem_tracker=mem_tracker)
        if mem_tracker.enabled and is_main:
            mem_tracker.summary()
        log = {f"train/{metric}": value for metric, value in train_metrics.items()}

        # a NaN loss gives NaN gradients, and with them NaN weights, from which training cannot recover
        diverged = math.isnan(train_metrics["objective"])

        if epoch % cfg.train.val_every == 0 and not diverged:
            val_metrics = run_epoch(model, val_loader, losses, device)
            log.update({f"val/{metric}": value for metric, value in val_metrics.items()})
            for metric, path in checkpoint_paths.items():
                if val_metrics[metric] < best_val[metric]:
                    best_val[metric] = val_metrics[metric]
                    if is_main:
                        save_checkpoint(path, model, epoch, val_metrics, cfg)

        if not step_scheduler_every_batch:
            scheduler.step()

        log.update({"lr": lr, "epoch_time": time.perf_counter() - start})
        if is_main:
            print(f"epoch {epoch}: " + ", ".join(f"{key} {value:.5g}" for key, value in log.items()), flush=True)
        if wandb_run is not None:
            wandb_run.log(log, step=epoch)
        if diverged:
            if is_main:
                warnings.warn(f"The loss is NaN in epoch {epoch}: training stops here", stacklevel=2)
            break

    # only those written by this run: an earlier run with the same name may have left others
    saved_checkpoints = [path for metric, path in checkpoint_paths.items() if best_val[metric] < math.inf]
    if not saved_checkpoints:
        raise RuntimeError("No checkpoint was saved, since no epoch had a finite validation error. A lower optim.lr or "
                           "gradient clipping (train.grad_clip_value, train.grad_clip_norm) can help.")
    if test_data is not None:
        test_metrics = test_checkpoints(model, saved_checkpoints,
                                        build_loader(test_data, cfg, shuffle=False, rank=rank, world_size=world_size),
                                        losses, device, is_main)
        if wandb_run is not None:
            wandb_run.summary.update(test_metrics)

    if wandb_run is not None:
        wandb_run.finish()
    if dist.is_initialized():
        dist.destroy_process_group()

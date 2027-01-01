"""
Check the Warp spectral convs (model.use_warp=true) against the PyTorch ones on a dataset config:
same weights and input -> compare the outputs and the gradients of every parameter, then time a one-step training step.
Uses random fields of the dataset's shape, so the data does not need to be downloaded.

    python scripts/check_warp.py dataset=kflow2d
    python scripts/check_warp.py dataset=trl3d train.batch_size=8      # trl3d trains with 8 samples per GPU
"""
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

# both models are on the GPU at once; as in train.py, let the memory cache grow in place (set before importing torch)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for the imports below

from loglo_fno.training import Batch, TrainingLosses, build_model, num_initial_states

REPO = Path(__file__).resolve().parents[1]
# spatial shape the model sees, i.e. after dataset.reduced_resolution
SPATIAL_SHAPES = {"cns_turb2d": (256, 256), "kflow2d": (128, 128), "wave_gauss2d": (128, 128), "ce_rp2d": (128, 128),
                  "diff_react2d": (128, 128), "trl3d": (64, 64, 128)}


def random_batch(cfg: DictConfig, batch_size: int, device: torch.device) -> Batch:
    spatial_shape = SPATIAL_SHAPES[cfg.dataset.name]
    channels, initial_states = cfg.dataset.num_channels, num_initial_states(cfg)
    x = torch.randn(batch_size, *spatial_shape, initial_states * channels, device=device)
    target = x.unflatten(-1, (initial_states, channels))[..., -1:, :] + 0.1 * torch.randn_like(x[..., None, :channels])
    axes = [torch.linspace(0, 1, size, device=device) for size in spatial_shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).expand(batch_size, *spatial_shape, -1)
    pde_param = torch.rand(batch_size, *(1,) * len(spatial_shape), cfg.dataset.pde_param_dim, device=device)
    return x, target, grid, pde_param


def output_and_grads(model: nn.Module, batch: Batch, objective: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
                     ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    x, target, grid, pde_param = batch
    model.zero_grad(set_to_none=True)
    output = model(x, grid, pde_param)
    objective(output, target).backward()
    return output.detach(), {name: p.grad.detach().clone() for name, p in model.named_parameters()
                             if p.grad is not None}


def relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def time_train_step(model: nn.Module, batch: Batch, losses: TrainingLosses, steps: int = 10) -> float:
    x, target, grid, pde_param = batch
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def train_step() -> None:
        objective, _ = losses(model(x, grid, pde_param), target)
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()

    for _ in range(3):   # warm-up: cuFFT plans, Warp kernel compilation
        train_step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        train_step()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / steps


def main(overrides: list[str]) -> None:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    device = torch.device("cuda")

    cfg.model.use_warp = False
    torch_model = build_model(cfg).to(device)
    cfg.model.use_warp = True
    warp_model = build_model(cfg).to(device)
    warp_model.load_state_dict(torch_model.state_dict())
    # the random high-frequency input noise would differ between the two forward passes
    torch_model.apply_highfreq_noise = warp_model.apply_highfreq_noise = False

    # 1. same results: in full fp32 (no TF32), the differences are float round-off
    torch.backends.cuda.matmul.allow_tf32 = False
    batch = random_batch(cfg, batch_size=2, device=device)
    torch_output, torch_grads = output_and_grads(torch_model, batch, F.mse_loss)
    warp_output, warp_grads = output_and_grads(warp_model, batch, F.mse_loss)
    grad_errors = {name: relative_error(warp_grads[name], torch_grads[name]) for name in torch_grads}
    worst = max(grad_errors, key=lambda name: grad_errors[name])
    print(f"{cfg.dataset.name}: output relative error {relative_error(warp_output, torch_output):.1e}, "
          f"worst of {len(grad_errors)} parameter gradients {grad_errors[worst]:.1e} ({worst})")

    # 2. speed of a training step at the configured batch size, with TF32 as in training
    torch.set_float32_matmul_precision("high")
    torch_model.apply_highfreq_noise = warp_model.apply_highfreq_noise = cfg.model.apply_highfreq_noise
    batch = random_batch(cfg, batch_size=cfg.train.batch_size, device=device)
    losses = TrainingLosses(cfg, SPATIAL_SHAPES[cfg.dataset.name])
    torch_ms = time_train_step(torch_model, batch, losses)
    warp_ms = time_train_step(warp_model, batch, losses)
    print(f"{cfg.dataset.name}: training step with {cfg.train.batch_size} samples: PyTorch {torch_ms:.0f} ms, "
          f"Warp {warp_ms:.0f} ms ({torch_ms / warp_ms:.2f}x)")


if __name__ == "__main__":
    main(sys.argv[1:])

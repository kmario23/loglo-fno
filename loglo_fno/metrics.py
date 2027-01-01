"""
Evaluation of one-step and autoregressive (rollout) predictions;
pred and target have shape [batch, *spatial, time, channels].

nRMSE  RMSE over space normalized by the RMS of the target (PDEBench)
vRMSE  RMSE over space normalized by the standard deviation of the target (The Well)
Both are computed per sample, time step and channel, and averaged over time steps, channels and samples.
"""
from collections.abc import Iterable, Sequence

import torch
from torch import nn

from loglo_fno.model import rollout

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]   # (xx, yy, grid, pde_param)


def _spatial_dims(target: torch.Tensor) -> tuple[int, ...]:
    return tuple(range(1, target.ndim - 2))


def nrmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """sqrt(mean_x (pred - target)^2) / sqrt(mean_x target^2). Returns [batch, time, channels]"""
    dims = _spatial_dims(target)
    rmse = torch.sqrt(torch.mean((pred - target) ** 2, dim=dims))
    rms = torch.sqrt(torch.mean(target ** 2, dim=dims))
    return rmse / rms


def vrmse(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """sqrt(mean_x (pred - target)^2 / (var_x target + eps)), with the unbiased variance.
    Returns [batch, time, channels]"""
    dims = _spatial_dims(target)
    mse = torch.mean((pred - target) ** 2, dim=dims)
    variance = torch.var(target, dim=dims, correction=1)
    return torch.sqrt(mse / (variance + eps))


@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable[Batch], device: torch.device,
             vrmse_time_windows: Sequence[tuple[int, int]] = ()) -> dict[str, float]:
    """
    nRMSE and vRMSE of the predictions of the states of loader's samples that follow the initial states, predicted
    autoregressively from the initial states: one step for datasets of one-step samples, a rollout for trajectory
    datasets.
    Both are averaged over all samples, so the scores do not depend on the batch size. (PDEBench's metrics averaged
    nRMSE over the batch means instead, which weights the samples of a smaller last batch more.)
    vrmse_time_windows: (first, last) predicted steps (1 is the first prediction; both ends inclusive, as in The Well)
    over which vRMSE is also averaged, reported as "vRMSE[first:last]".
    """
    model.eval()
    sample_nrmse: list[torch.Tensor] = []
    sample_vrmse: list[torch.Tensor] = []
    window_vrmse: list[list[torch.Tensor]] = [[] for _ in vrmse_time_windows]

    for xx, yy, grid, pde_param in loader:
        xx, yy, grid, pde_param = (t.to(device, non_blocking=True) for t in (xx, yy, grid, pde_param))
        target = yy[..., xx.shape[-2]:, :]   # the states after the initial ones
        num_steps = target.shape[-2]
        if any(not 1 <= first <= last <= num_steps for first, last in vrmse_time_windows):
            raise ValueError(f"vRMSE time windows {vrmse_time_windows} must lie within the predicted steps "
                             f"1..{num_steps}")

        pred = rollout(model, xx, grid, pde_param, num_steps)
        sample_nrmse.append(nrmse(pred, target).mean(dim=(1, 2)))
        step_vrmse = vrmse(pred, target)                 # [batch, time, channels]
        sample_vrmse.append(step_vrmse.mean(dim=(1, 2)))
        for values, (first, last) in zip(window_vrmse, vrmse_time_windows):
            values.append(step_vrmse[:, first - 1:last].mean(dim=(1, 2)))

    scores = {"nRMSE": torch.cat(sample_nrmse).mean().item(), "vRMSE": torch.cat(sample_vrmse).mean().item()}
    for values, (first, last) in zip(window_vrmse, vrmse_time_windows):
        scores[f"vRMSE[{first}:{last}]"] = torch.cat(values).mean().item()
    return scores

"""
Implementation of LOGLO-FNO, as introduced in https://arxiv.org/abs/2504.04260
Published in TMLR on Dec 17th 2025, https://openreview.net/forum?id=MQ1dRdHTpi

All building blocks work for 2D and 3D spatial data:
    GlobalSpectralConv  (GlobalSpectralConv2D / GlobalSpectralConv3D)
    LocalSpectralConv   (LocalSpectralConv2D  / LocalSpectralConv3D)
    HighFrequencyPropagation
    LOGLO_FNO           the model: global, local and high-frequency branches in every layer
    rollout             autoregressive prediction with the model

rfftn spectrum layout (the reason for "corners")
------------------------------------------------
For a real input of spatial shape (N_1, ..., N_d), rfftn returns shape
(N_1, ..., N_{d-1}, N_d // 2 + 1):
  * axes 1..d-1 are full FFT axes: low positive frequencies at the start,
    low negative frequencies wrapped to the end,
  * axis d is the rfft half-axis: only non-negative frequencies are stored.
Keeping the lowest frequencies therefore means keeping {start, end} on each
full axis and the start of the half-axis: 2^(d-1) corner blocks.

Weight storage
--------------
Weights are stored as real tensors with a trailing (real, imag) axis and used
through `complex_weight`. Complex dtype parameters would break
AdamW(fused=True) and sign-based optimizers (LION: torch.sign rejects complex;
torch.sgn is a different update rule). SGD/AdamW(foreach) updates and DDP
averaging are identical for both storages.

Warp (use_warp=True)
--------------------
The spectral convs can run with the Warp kernels of warp_spectral.py instead of
einsum and slicing: same parameters and results (up to float round-off), less
memory traffic, ~1.2-1.4x faster training. Without it, warp is not imported.
"""

import itertools
from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

IntOrTuple = int | Sequence[int]


def _expand_to_tuple(value: IntOrTuple, length: int, name: str) -> tuple[int, ...]:
    values = (value,) * length if isinstance(value, int) else tuple(value)
    if len(values) != length:
        raise ValueError(f"{name}={values} must have {length} entries (one per spatial dim).")
    return values


def _spatial_axes(spatial_dims: int) -> tuple[int, ...]:
    """Tensor axes of the spatial dims for a [batch, channels, *spatial] tensor."""
    return tuple(range(-spatial_dims, 0))


# =============================================================================
# Pointwise building blocks
# =============================================================================
class SoftGating(nn.Module):
    """Per-channel scaling x * weight (+ bias); weight has shape (1, C, 1, ..., 1)."""

    def __init__(self, in_channels: int, out_channels: int | None = None, spatial_dims: int = 2, bias: bool = False):
        super().__init__()
        if out_channels is not None and in_channels != out_channels:
            raise ValueError(f"Soft-gating needs in_channels == out_channels, got {in_channels} and {out_channels}.")
        broadcast_shape = (1, in_channels) + (1,) * spatial_dims
        self.weight = nn.Parameter(torch.ones(broadcast_shape))
        self.bias = nn.Parameter(torch.ones(broadcast_shape)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x if self.bias is None else self.weight * x + self.bias


def pointwise_linear(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    """The kernel-size-1 conv `conv` applied at every point of x [batch, channels, *spatial].

    Same as conv(x.flatten(2)).unflatten(2, x.shape[2:]), computed as one matmul: cuDNN's backward
    pass of a 1x1 conv is slow for few channels and many points (~2x slower on 3D fields).
    """
    out = torch.einsum("oi,bi...->bo...", conv.weight.squeeze(-1), x)
    return out if conv.bias is None else out + conv.bias.view(-1, *(1,) * (x.ndim - 2))


class PointwiseLinear(nn.Module):
    """Linear channel mixing applied independently at every spatial location (1x1 conv)."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.pointwise_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pointwise_linear(self.pointwise_conv, x)


def make_skip_connection(in_channels: int, out_channels: int, skip_type: str = "soft-gating",
                         spatial_dims: int = 2, bias: bool = False) -> nn.Module:
    skip_type = skip_type.lower()
    if skip_type == "soft-gating":
        return SoftGating(in_channels, out_channels, spatial_dims=spatial_dims, bias=bias)
    if skip_type == "linear":
        return PointwiseLinear(in_channels, out_channels, bias=bias)
    if skip_type == "identity":
        return nn.Identity()
    raise ValueError(f"skip_type={skip_type!r}; expected 'soft-gating', 'linear' or 'identity'.")


class ChannelMLP(nn.Module):
    """Stack of pointwise linear layers with a nonlinearity between them."""

    def __init__(self, in_channels: int, out_channels: int | None = None, hidden_channels: int | None = None,
                 num_layers: int = 2, non_linearity: Callable = F.gelu, dropout: float = 0.0):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        hidden_channels = in_channels if hidden_channels is None else hidden_channels
        layer_widths = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv1d(layer_widths[i], layer_widths[i + 1], kernel_size=1) for i in range(num_layers)])
        self.non_linearity = non_linearity
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)]) if dropout > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_layer_index = len(self.pointwise_layers) - 1
        for layer_index, pointwise_layer in enumerate(self.pointwise_layers):
            x = pointwise_linear(cast(nn.Conv1d, pointwise_layer), x)
            if layer_index < last_layer_index:
                x = self.non_linearity(x)
            if self.dropouts is not None:
                x = self.dropouts[layer_index](x)
        return x


# =============================================================================
# Global spectral convolution (truncated modes, N-D)
# =============================================================================
class GlobalSpectralConv(nn.Module):
    """Spectral conv on the full field, keeping the lowest `modes` per axis.

    One weight block per spectral corner, stacked as
        weight: [num_corners, in_channels, out_channels, *modes, 2]   (real, imag)
    with num_corners = 2^(spatial_dims - 1). Corner k keeps the low-positive
    ('start') or low-negative ('end') frequencies on each full FFT axis, with
    the first axis varying fastest (2D: start, end; 3D: (start,start),
    (end,start), (start,end), (end,end)).

    The corners must not overlap: 2 * modes[i] <= N_i on every full axis and
    modes[-1] <= N_last // 2 + 1 on the half-axis.

    fft_norm is the torch.fft normalization ('backward', 'forward', 'ortho'). Forward and
    inverse transforms always compose to 1/n, so outputs and gradients do not depend on it;
    only the magnitude of the intermediate spectrum does ('forward' keeps it O(1)).

    use_warp: gather the corners, mix them and write them back with Warp (warp_spectral.py).
    """

    def __init__(self, in_channels: int, out_channels: int, modes: IntOrTuple, spatial_dims: int,
                 fft_norm: str = "backward", use_warp: bool = False):
        super().__init__()
        self.fft_norm = fft_norm
        self.use_warp = use_warp
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_dims = spatial_dims
        self.modes = _expand_to_tuple(modes, spatial_dims, "modes")
        num_full_fft_axes = spatial_dims - 1
        # each corner picks "start" (0) or "end" (1) on every full FFT axis; first axis varies fastest
        self.corner_positions: list[tuple[int, ...]] = [
            positions[::-1] for positions in itertools.product((0, 1), repeat=num_full_fft_axes)]
        init_scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(init_scale * torch.rand(
            len(self.corner_positions), in_channels, out_channels, *self.modes, 2))

    @property
    def complex_weight(self) -> torch.Tensor:
        return torch.view_as_complex(self.weight)

    def _corner_index_slices(self, spatial_shape: tuple[int, ...]) -> list[tuple[slice, ...]]:
        *full_axis_sizes, last_axis_size = spatial_shape
        *full_axis_modes, half_axis_modes = self.modes
        for axis_size, axis_modes in zip(full_axis_sizes, full_axis_modes):
            if 2 * axis_modes > axis_size:
                raise ValueError(f"modes={self.modes} too large for spatial shape {spatial_shape}: "
                                 f"need 2 * modes <= size on full FFT axes, otherwise corners overlap.")
        if half_axis_modes > last_axis_size // 2 + 1:
            raise ValueError(f"modes[-1]={half_axis_modes} exceeds the half-spectrum length {last_axis_size // 2 + 1}.")

        corner_slices = []
        for positions in self.corner_positions:
            full_axis_slices = tuple(
                slice(0, axis_modes) if position == 0 else slice(axis_size - axis_modes, axis_size)
                for position, axis_size, axis_modes in zip(positions, full_axis_sizes, full_axis_modes))
            corner_slices.append(full_axis_slices + (slice(0, half_axis_modes),))
        return corner_slices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_warp:
            return self._forward_warp(x)

        # x: [batch, in_channels, *spatial_shape]
        spatial_shape = tuple(x.shape[2:])
        spatial_axes = _spatial_axes(self.spatial_dims)
        corner_slices = self._corner_index_slices(spatial_shape)

        spectrum = torch.fft.rfftn(x, dim=spatial_axes, norm=self.fft_norm)  # [batch, in_channels, *spectrum_shape]
        # [batch, corner, in_channels, *modes]
        corners = torch.stack([spectrum[(..., *s)] for s in corner_slices], dim=1)
        mixed_corners = torch.einsum(
            "bkim,kiom->bkom", corners.flatten(3), self.complex_weight.flatten(3)
        ).unflatten(3, self.modes)                                            # [batch, corner, out_channels, *modes]

        output_spectrum = spectrum.new_zeros(x.shape[0], self.out_channels, *spectrum.shape[2:])
        for corner_index, corner_slice in enumerate(corner_slices):
            output_spectrum[(slice(None), slice(None), *corner_slice)] = mixed_corners[:, corner_index]
        return torch.fft.irfftn(output_spectrum, s=spatial_shape, dim=spatial_axes, norm=self.fft_norm)

    def _forward_warp(self, x: torch.Tensor) -> torch.Tensor:
        from loglo_fno import warp_spectral

        spatial_shape = tuple(x.shape[2:])
        self._corner_index_slices(spatial_shape)         # only for its checks that the corners do not overlap
        if not warp_spectral.corner_tile_fits(max(self.in_channels, self.out_channels), self.modes[-1]):
            raise ValueError(f"channels x modes[-1] = {max(self.in_channels, self.out_channels)} x {self.modes[-1]} is "
                             f"too large for the Warp corner kernels; use use_warp=False.")
        layout = warp_spectral.CornerLayout(spatial_shape, self.modes, num_corners=len(self.corner_positions))

        # [corner, in_channels, out_channels, *modes] -> [corner, *modes, in_channels, out_channels]
        #   -> [num_modes, in_channels, out_channels]: one matrix per kept mode
        mode_axes = range(3, 3 + self.spatial_dims)
        mode_weight = self.complex_weight.permute(0, *mode_axes, 1, 2).reshape(-1, self.in_channels, self.out_channels)
        return warp_spectral.global_spectral_conv(x, mode_weight, layout, _spatial_axes(self.spatial_dims),
                                                  self.fft_norm)


class GlobalSpectralConv2D(GlobalSpectralConv):
    def __init__(self, in_channels: int, out_channels: int, modes: IntOrTuple, fft_norm: str = "backward",
                 use_warp: bool = False):
        super().__init__(in_channels, out_channels, modes, spatial_dims=2, fft_norm=fft_norm, use_warp=use_warp)


class GlobalSpectralConv3D(GlobalSpectralConv):
    def __init__(self, in_channels: int, out_channels: int, modes: IntOrTuple, fft_norm: str = "backward",
                 use_warp: bool = False):
        super().__init__(in_channels, out_channels, modes, spatial_dims=3, fft_norm=fft_norm, use_warp=use_warp)


# =============================================================================
# Patching (stateless, N-D, non-overlapping)
# =============================================================================
def patchify(x: torch.Tensor, patch_shape: tuple[int, ...]) -> tuple[torch.Tensor, tuple[int, ...]]:
    """[batch, channels, *spatial] -> ([batch * num_patches, channels, *psize], num_patches_per_axis).

    Patches are ordered row-major over the patch grid, batch-major overall.
    """
    batch_size, channels, *spatial_shape = x.shape
    spatial_dims = len(patch_shape)
    if any(size % patch for size, patch in zip(spatial_shape, patch_shape)):
        raise ValueError(f"Spatial shape {tuple(spatial_shape)} is not divisible by patch shape {patch_shape}.")
    num_patches_per_axis = tuple(size // patch for size, patch in zip(spatial_shape, patch_shape))

    # [batch, channels, n_1, p_1, n_2, p_2, ...]
    interleaved_shape = [batch_size, channels]
    for num_patches, patch in zip(num_patches_per_axis, patch_shape):
        interleaved_shape += [num_patches, patch]
    patch_grid_axes = [2 + 2 * axis for axis in range(spatial_dims)]
    within_patch_axes = [3 + 2 * axis for axis in range(spatial_dims)]
    patches = x.reshape(interleaved_shape).permute(0, *patch_grid_axes, 1, *within_patch_axes)
    return patches.reshape(-1, channels, *patch_shape), num_patches_per_axis


def unpatchify(patches: torch.Tensor, batch_size: int, num_patches_per_axis: tuple[int, ...]) -> torch.Tensor:
    """Exact inverse of patchify: [batch * num_patches, channels, *psize] -> [batch, channels, *spatial]."""
    _, channels, *patch_shape = patches.shape
    spatial_dims = len(patch_shape)
    # [batch, n_1, ..., n_d, channels, p_1, ..., p_d]
    patches = patches.reshape(batch_size, *num_patches_per_axis, channels, *patch_shape)
    channel_axis = 1 + spatial_dims
    interleaved_axes = []
    for axis in range(spatial_dims):
        interleaved_axes += [1 + axis, channel_axis + 1 + axis]         # (n_axis, p_axis)
    spatial_shape = [num_patches * patch for num_patches, patch in zip(num_patches_per_axis, patch_shape)]
    return patches.permute(0, channel_axis, *interleaved_axes).reshape(batch_size, channels, *spatial_shape)


# =============================================================================
# Local spectral convolution (full spectrum per patch, N-D)
# =============================================================================
class LocalSpectralConv(nn.Module):
    """Patch-local spectral conv: patchify -> keep the ENTIRE patch spectrum -> unpatchify.

        weight: [in_channels, out_channels, *patch_spectrum_shape, 2]   (real, imag)
    with patch_spectrum_shape = (*psize[:-1], psize[-1] // 2 + 1), psize being the patch size per axis.

    Keeping all modes of a patch leaves no corners to separate: on a full axis
    of length psize, [:psize] and [-psize:] are the same slice, so one weight and one einsum
    cover the whole patch spectrum.

    fft_norm: see GlobalSpectralConv (does not change outputs or gradients).
    use_warp: mix the patch spectrum with Warp transposes and one batched matmul (warp_spectral.py).
    """

    def __init__(self, in_channels: int, out_channels: int, patch_size: IntOrTuple, spatial_dims: int,
                 fft_norm: str = "backward", use_warp: bool = False):
        super().__init__()
        self.fft_norm = fft_norm
        self.use_warp = use_warp
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_dims = spatial_dims
        self.patch_shape = _expand_to_tuple(patch_size, spatial_dims, "patch_size")
        self.patch_spectrum_shape = (*self.patch_shape[:-1], self.patch_shape[-1] // 2 + 1)
        init_scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(init_scale * torch.rand(in_channels, out_channels, *self.patch_spectrum_shape, 2))

    @property
    def complex_weight(self) -> torch.Tensor:
        return torch.view_as_complex(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, in_channels, *spatial_shape]
        spatial_axes = _spatial_axes(self.spatial_dims)
        patches, num_patches_per_axis = patchify(x, self.patch_shape)

        if self.use_warp:
            from loglo_fno import warp_spectral
            # [in_channels, out_channels, *patch_spectrum] -> [num_freq, in_channels, out_channels]:
            # one matrix per patch frequency
            frequency_weight = self.complex_weight.flatten(2).permute(2, 0, 1).contiguous()
            mixed_patches = warp_spectral.local_spectral_conv(patches, frequency_weight, spatial_axes, self.fft_norm)
            return unpatchify(mixed_patches, x.shape[0], num_patches_per_axis)

        # [batch * num_patches, in_channels, *patch_spectrum]
        patch_spectrum = torch.fft.rfftn(patches, dim=spatial_axes, norm=self.fft_norm)
        mixed_spectrum = torch.einsum(
            "bim,iom->bom", patch_spectrum.flatten(2), self.complex_weight.flatten(2)
        ).unflatten(2, self.patch_spectrum_shape)          # [batch * num_patches, out_channels, *patch_spectrum]
        mixed_patches = torch.fft.irfftn(mixed_spectrum, s=self.patch_shape, dim=spatial_axes, norm=self.fft_norm)
        return unpatchify(mixed_patches, x.shape[0], num_patches_per_axis)


class LocalSpectralConv2D(LocalSpectralConv):
    def __init__(self, in_channels: int, out_channels: int, patch_size: IntOrTuple, fft_norm: str = "backward",
                 use_warp: bool = False):
        super().__init__(in_channels, out_channels, patch_size, spatial_dims=2, fft_norm=fft_norm, use_warp=use_warp)


class LocalSpectralConv3D(LocalSpectralConv):
    def __init__(self, in_channels: int, out_channels: int, patch_size: IntOrTuple, fft_norm: str = "backward",
                 use_warp: bool = False):
        super().__init__(in_channels, out_channels, patch_size, spatial_dims=3, fft_norm=fft_norm, use_warp=use_warp)


# =============================================================================
# High-frequency propagation (N-D)
# =============================================================================
_LINEAR_INTERPOLATION_MODES = {1: "linear", 2: "bilinear", 3: "trilinear"}
_AVERAGE_POOLS = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}


class HighFrequencyPropagation(nn.Module):
    """High-frequency residual: x minus a low-pass version of x (Eq. 4 of the paper).

    The low-pass averages x over non-overlapping blocks of `kernel_size` and brings the
    block means back to the input size with `upsample_mode`:

      'nearest' : each block mean is repeated over its block (piecewise-constant low-pass).
                  Every size must be divisible by its kernel. Computed on a reshaped view,
                  so the upsampled tensor is never materialized. Any number of dims.
      'linear'  : the block means are (bi/tri)linearly interpolated to the input size
                  (align_corners=False). Works for any size >= kernel; cells past the last
                  whole block are not averaged, only covered by interpolation. 1 to 3 dims.

    Input [batch, channels, *dims]; the dims may be spatial or (time, *spatial).
    """

    def __init__(self, kernel_size: IntOrTuple = 4, num_dims: int = 2, upsample_mode: str = "nearest"):
        super().__init__()
        if upsample_mode not in ("nearest", "linear"):
            raise ValueError(f"upsample_mode must be 'nearest' or 'linear', got {upsample_mode!r}.")

        if upsample_mode == "linear" and num_dims not in _LINEAR_INTERPOLATION_MODES:
            raise ValueError(f"upsample_mode='linear' supports 1 to 3 dims, got num_dims={num_dims}.")

        self.kernel_shape = _expand_to_tuple(kernel_size, num_dims, "kernel_size")
        self.num_dims = num_dims
        self.upsample_mode = upsample_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims_shape = tuple(x.shape[2:])
        if len(dims_shape) != self.num_dims:
            raise ValueError(f"Expected {self.num_dims} dims after (batch, channels), got shape {tuple(x.shape)}.")

        if self.upsample_mode == "nearest":
            return x - self._blockwise_mean_nearest(x, dims_shape)

        return x - self._blockwise_mean_linear(x, dims_shape)

    def _blockwise_mean_nearest(self, x: torch.Tensor, dims_shape: tuple[int, ...]) -> torch.Tensor:
        blocked_shape = list(x.shape[:2])                 # [batch, channels, n_1, k_1, n_2, k_2, ...]
        for size, kernel in zip(dims_shape, self.kernel_shape):
            if size % kernel:
                raise ValueError(f"Shape {dims_shape} is not divisible by kernel {self.kernel_shape} "
                                 f"(required by upsample_mode='nearest').")
            blocked_shape += [size // kernel, kernel]
        within_block_axes = tuple(3 + 2 * axis for axis in range(self.num_dims))
        block_means = x.reshape(blocked_shape).mean(dim=within_block_axes, keepdim=True)

        # broadcast each block mean over its block, back to the input layout
        return block_means.expand(blocked_shape).reshape(x.shape)

    def _blockwise_mean_linear(self, x: torch.Tensor, dims_shape: tuple[int, ...]) -> torch.Tensor:
        if any(size < kernel for size, kernel in zip(dims_shape, self.kernel_shape)):
            raise ValueError(f"Shape {dims_shape} is smaller than kernel {self.kernel_shape}.")
        average_pool = _AVERAGE_POOLS[self.num_dims]
        block_means = average_pool(x, kernel_size=self.kernel_shape, stride=self.kernel_shape)
        return F.interpolate(block_means, size=dims_shape,
                             mode=_LINEAR_INTERPOLATION_MODES[self.num_dims],
                             align_corners=False)


# =============================================================================
# LOGLO-FNO (2D or 3D spatial data)
# =============================================================================
class LOGLO_FNO(nn.Module):
    """Local-Global FNO on 2D or 3D fields, with time steps stacked into channels.

    Inputs (channels last, as in PDEBench)
        x         : [batch, *spatial, initial_step * in_channels]
        grid      : [batch, *spatial, spatial_dim]
        pde_param : [batch, 1, ..., 1, pde_param_dim] or [batch, pde_param_dim]  (if use_pde_param)
    Output          [batch, *spatial, time_future, out_channels]

    Each layer sums three branches computed from the same hidden state:
      global : GlobalSpectralConv + FNO skip -> activation -> ChannelMLP + ChannelMLP skip
      local  : per patch size, LocalSpectralConv + FNO skip -> activation -> ChannelMLP + ChannelMLP skip
      high-frequency (use_hfp): ChannelMLP applied to the lifted high-frequency residual

    High-frequency propagation (HFP), high-frequency residual of the raw input:
      'spatial'    : block mean over the spatial dims (time stays folded into channels),
                     upsampled with hfp_spatial_upsample (default 'nearest')
      'space_time' : block mean over (time, height, width), upsampled with hfp_space_time_upsample
                     (default 'linear'). 2D spatial data only.
      'auto'       : 3D, or fewer input time steps than the time kernel -> 'spatial'; otherwise chosen
                     from the number of stacked input channels (see _use_space_time_hfp). The PDE
                     parameters are constant in space and time, so they do not count.

    patch_sizes: one entry per local branch; each is an int (cubic/square patch) or one
    size per spatial dim. For domains twice as long along z (e.g. 128 x 128 x 256), use
    p x p x 2p patches: patch_sizes=((p, p, 2 * p),).

    Options that change the model:
      share_local_spectral_convs_across_layers : one local conv per patch size used by every layer
      share_fno_skip_global_local              : global and local branches share the FNO skip
    fft_norm ('backward', 'forward', 'ortho') does not change outputs or gradients.
    use_warp: run the global and local spectral convs with the Warp kernels of warp_spectral.py
              (same parameters and results, faster; needs a CUDA GPU and warp-lang).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        num_layers: int = 4,
        global_modes: IntOrTuple = 12,
        spatial_dim: int = 2,
        non_linearity: Callable = F.gelu,
        patch_sizes: Sequence[IntOrTuple] = (8,),
        use_hfp: bool = True,
        apply_highfreq_noise: bool = False,
        noise_scale_factor: float = 0.025,
        initial_step: int = 10,
        time_future: int = 10,
        use_pde_param: bool = False,
        pde_param_dim: int = 1,
        fno_skip: str = "linear",
        channel_mlp_skip: str = "soft-gating",
        channel_mlp_dropout: float = 0.0,
        channel_mlp_expansion: float = 0.5,
        lifting_channel_ratio: int = 2,
        projection_channel_ratio: int = 2,
        *,
        share_local_spectral_convs_across_layers: bool = True,
        share_fno_skip_global_local: bool = True,
        hfp_mode: str = "auto",
        hfp_kernel_size: int = 4,
        hfp_time_kernel_size: int | None = None,
        hfp_spatial_upsample: str = "nearest",
        hfp_space_time_upsample: str = "linear",
        highfreq_noise_fn: Callable[..., torch.Tensor] | None = None,
        fft_norm: str = "backward",
        use_warp: bool = False,
    ):
        super().__init__()
        if spatial_dim not in (2, 3):
            raise ValueError(f"spatial_dim must be 2 or 3, got {spatial_dim}.")
        if hfp_mode not in ("auto", "spatial", "space_time"):
            raise ValueError(f"hfp_mode must be 'auto', 'spatial' or 'space_time', got {hfp_mode!r}.")
        if hfp_mode == "space_time" and spatial_dim != 2:
            raise ValueError("hfp_mode='space_time' needs (time, *spatial) <= 3 dims, i.e. spatial_dim=2.")
        if apply_highfreq_noise and highfreq_noise_fn is None:
            raise ValueError("apply_highfreq_noise=True needs highfreq_noise_fn "
                             "(e.g. highfreq_dynamic_gaussian_noise).")

        self.spatial_dims = spatial_dim
        self.initial_step = initial_step
        self.time_future = time_future
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.global_modes = global_modes
        self.patch_sizes = tuple(patch_sizes)
        self.non_linearity = non_linearity
        self.use_pde_param = use_pde_param
        self.pde_param_dim = pde_param_dim
        self.use_hfp = use_hfp
        self.hfp_mode = hfp_mode
        self.apply_highfreq_noise = apply_highfreq_noise
        self.noise_scale_factor = noise_scale_factor
        self.highfreq_noise_fn = highfreq_noise_fn
        self.share_local_spectral_convs_across_layers = share_local_spectral_convs_across_layers
        self.share_fno_skip_global_local = share_fno_skip_global_local
        self.use_warp = use_warp

        num_auxiliary_channels = spatial_dim + (pde_param_dim if use_pde_param else 0)   # grid (+ pde params)
        lifting_in_channels = in_channels * initial_step + num_auxiliary_channels
        channel_mlp_hidden_channels = round(hidden_channels * channel_mlp_expansion)

        # ---- high-frequency propagation -----------------------------------------------------
        self.high_frequency_spatial = HighFrequencyPropagation(hfp_kernel_size,
                                                               num_dims=spatial_dim,
                                                               upsample_mode=hfp_spatial_upsample
                                                               )

        if spatial_dim == 2:
            time_kernel_size = hfp_kernel_size if hfp_time_kernel_size is None else hfp_time_kernel_size

            space_time_kernel_size = (time_kernel_size, hfp_kernel_size, hfp_kernel_size)
            self.high_frequency_space_time = HighFrequencyPropagation(space_time_kernel_size,
                                                                      num_dims=3,
                                                                      upsample_mode=hfp_space_time_upsample
                                                                      )

        # ---- lifting / projection -----------------------------------------------------------
        self.lifting = ChannelMLP(lifting_in_channels,
                                  out_channels=hidden_channels,
                                  hidden_channels=lifting_channel_ratio * hidden_channels,
                                  num_layers=2,
                                  non_linearity=non_linearity
                                  )

        self.projection = ChannelMLP(hidden_channels,
                                     out_channels=out_channels * time_future,
                                     hidden_channels=projection_channel_ratio * hidden_channels,
                                     num_layers=2,
                                     non_linearity=non_linearity
                                     )

        # ---- per-layer module lists ---------------------------------------------------------
        def one_per_layer(make_module: Callable[[], nn.Module]) -> nn.ModuleList:
            return nn.ModuleList([make_module() for _ in range(num_layers)])

        def make_channel_mlp() -> ChannelMLP:
            return ChannelMLP(hidden_channels, hidden_channels=channel_mlp_hidden_channels, dropout=channel_mlp_dropout)

        def make_skip(skip_type: str) -> nn.Module:
            return make_skip_connection(hidden_channels, hidden_channels, skip_type, spatial_dims=spatial_dim)

        def make_local_spectral_convs() -> nn.ModuleList:
            return nn.ModuleList([
                LocalSpectralConv(hidden_channels,
                                  hidden_channels,
                                  patch_size,
                                  spatial_dims=spatial_dim,
                                  fft_norm=fft_norm,
                                  use_warp=use_warp)
                for patch_size in self.patch_sizes])

        self.global_spectral_convs = one_per_layer(lambda: GlobalSpectralConv(hidden_channels,
                                                                              hidden_channels,
                                                                              global_modes,
                                                                              spatial_dims=spatial_dim,
                                                                              fft_norm=fft_norm,
                                                                              use_warp=use_warp)
                                                   )

        # shared: ModuleList[patch_size]; unshared: ModuleList[layer][patch_size]
        self.local_spectral_convs = (make_local_spectral_convs() if share_local_spectral_convs_across_layers
                                     else one_per_layer(make_local_spectral_convs))

        self.fno_skips = one_per_layer(lambda: make_skip(fno_skip))

        if not share_fno_skip_global_local:
            self.local_fno_skips = one_per_layer(lambda: make_skip(fno_skip))

        self.global_channel_mlps = one_per_layer(make_channel_mlp)
        self.local_channel_mlps = one_per_layer(make_channel_mlp)          # shared across patch sizes

        if use_hfp:
            self.high_frequency_channel_mlps = one_per_layer(make_channel_mlp)

        self.global_channel_mlp_skips = one_per_layer(lambda: make_skip(channel_mlp_skip))
        self.local_channel_mlp_skips = one_per_layer(lambda: make_skip(channel_mlp_skip))

    # ------------------------------------------------------------------------------------------
    def _local_spectral_convs(self, layer_index: int) -> nn.ModuleList:
        if self.share_local_spectral_convs_across_layers:
            return self.local_spectral_convs
        return cast(nn.ModuleList, self.local_spectral_convs[layer_index])

    def _use_space_time_hfp(self, num_input_channels: int) -> bool:
        """'auto': 3D data, or fewer input time steps than the time kernel -> spatial; otherwise 2D data -> chosen from
        the number of stacked input channels."""
        if self.hfp_mode != "auto":
            return self.hfp_mode == "space_time"

        if self.spatial_dims != 2 or self.initial_step < self.high_frequency_space_time.kernel_shape[0]:
            return False

        return num_input_channels not in (1, 2, 4)

    def _extract_high_frequency_features(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, *spatial, time*channels] -> high-frequency residual, same layout."""
        batch_size, *spatial_shape, num_input_channels = x.shape

        if not self._use_space_time_hfp(num_input_channels):
            return self.high_frequency_spatial(x.movedim(-1, 1)).movedim(1, -1)

        num_steps = self.initial_step
        if num_input_channels % num_steps:
            raise ValueError(f"{num_input_channels} input channels are not divisible by initial_step={num_steps}.")

        spatial_dims = len(spatial_shape)
        space_time = x.reshape(batch_size, *spatial_shape, num_steps, num_input_channels // num_steps)

        # [batch, *spatial, time, channels] -> [batch, channels, time, *spatial]
        space_time = space_time.permute(0, spatial_dims + 2, spatial_dims + 1, *range(1, spatial_dims + 1))
        residual = self.high_frequency_space_time(space_time)

        # [batch, channels, time, *spatial] -> [batch, *spatial, time, channels] -> [batch, *spatial, time*channels]
        return residual.permute(0, *range(3, 3 + spatial_dims), 2, 1).reshape(x.shape)

    def _build_lifting_input(self, x: torch.Tensor, grid: torch.Tensor,
                             pde_param: torch.Tensor | None) -> torch.Tensor:
        """Append grid (and pde params), move channels first: -> [batch, lifting_in_channels, *spatial]."""
        x = torch.cat((x, grid), dim=-1).movedim(-1, 1)

        if self.use_pde_param and pde_param is not None:
            batch_size, spatial_shape = x.shape[0], x.shape[2:]
            # [batch, pde_param_dim, 1, ..., 1]
            pde_param_field = pde_param.reshape(batch_size, -1, *(1,) * self.spatial_dims)
            x = torch.cat((x, pde_param_field.expand(-1, -1, *spatial_shape)), dim=1)
        return x

    def _loglo_fno_layer(self, layer_index: int, hidden: torch.Tensor,
                         hidden_high_frequency: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        is_last_layer = layer_index == self.num_layers - 1

        def activation(t: torch.Tensor) -> torch.Tensor:
            return t if is_last_layer else self.non_linearity(t)

        fno_skip_global = self.fno_skips[layer_index](hidden)
        fno_skip_local = (fno_skip_global if self.share_fno_skip_global_local
                          else self.local_fno_skips[layer_index](hidden))
        channel_mlp_skip_local = self.local_channel_mlp_skips[layer_index](hidden)

        # global branch
        global_features = activation(self.global_spectral_convs[layer_index](hidden) + fno_skip_global)
        fused = (self.global_channel_mlps[layer_index](global_features)
                 + self.global_channel_mlp_skips[layer_index](hidden))

        # high-frequency branch
        if self.use_hfp:
            hidden_high_frequency = self.high_frequency_channel_mlps[layer_index](hidden_high_frequency)
            fused = fused + hidden_high_frequency

        # local branch, one term per patch size
        for local_spectral_conv in self._local_spectral_convs(layer_index):
            local_features = activation(local_spectral_conv(hidden) + fno_skip_local)
            fused = fused + (self.local_channel_mlps[layer_index](local_features) + channel_mlp_skip_local)

        return activation(fused), hidden_high_frequency

    def forward(self, x: torch.Tensor, grid: torch.Tensor, pde_param: torch.Tensor | None = None) -> torch.Tensor:
        # The high-frequency residual of the input has two consumers:
        #   * the HFP branch (use_hfp), in training and evaluation
        #   * high-frequency-scaled input noise (apply_highfreq_noise), in training only
        # It is computed once, from the clean input, and only if one of them needs it.
        add_input_noise = self.training and self.apply_highfreq_noise
        input_high_frequency = None

        if self.use_hfp or add_input_noise:
            input_high_frequency = self._extract_high_frequency_features(x)

        if add_input_noise:
            if self.highfreq_noise_fn is None:
                raise ValueError("apply_highfreq_noise=True needs highfreq_noise_fn.")
            x = x + self.highfreq_noise_fn(input_high_frequency, scale_factor=self.noise_scale_factor)

        hidden = self.lifting(self._build_lifting_input(x, grid, pde_param))
        hidden_high_frequency = None

        if self.use_hfp:
            assert input_high_frequency is not None
            hidden_high_frequency = self.lifting(self._build_lifting_input(input_high_frequency, grid, pde_param))

        for layer_index in range(self.num_layers):
            hidden, hidden_high_frequency = self._loglo_fno_layer(layer_index, hidden, hidden_high_frequency)

        output = self.projection(hidden)                                  # [batch, time*channels, *spatial]
        output = output.unflatten(1, (self.time_future, self.out_channels))

        return output.movedim((1, 2), (-2, -1))                           # [batch, *spatial, time, channels]


def rollout(model: nn.Module, xx: torch.Tensor, grid: torch.Tensor, pde_param: torch.Tensor | None,
            num_steps: int) -> torch.Tensor:
    """
    Autoregressive prediction of num_steps states from the initial states xx [batch, *spatial, initial_step, channels]:
    each prediction replaces the oldest state of the next input. Returns [batch, *spatial, num_steps, channels].
    Gradients flow through all steps; use torch.no_grad() if they are not needed.
    """
    predictions = [model(xx.flatten(-2), grid, pde_param)]    # [batch, *spatial, 1, channels]
    for _ in range(num_steps - 1):
        xx = torch.cat((xx[..., 1:, :], predictions[-1]), dim=-2)
        predictions.append(model(xx.flatten(-2), grid, pde_param))
    return torch.cat(predictions, dim=-2)

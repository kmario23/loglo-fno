"""
Warp kernels for the spectral convolutions of LOGLO-FNO, used when the model is built with use_warp=True.

Why
---
In the PyTorch spectral convs, the FFTs (cuFFT) and the channel mixing (cuBLAS) are less than half of the time.
The rest is memory traffic around them:
  * the einsum of the local conv permutes the patch spectrum [num_patches, in_channels, num_freq] to
    [num_freq, num_patches, in_channels] and back (a strided complex copy that runs at ~0.3 TB/s), and its
    backward pass materializes conj() copies,
  * the global conv stacks the corner slices, writes them into a zero spectrum one corner at a time, and its backward
    pass does the same with zero-filled full-size gradients and slice additions.

What changes
------------
cuFFT (torch.fft) and cuBLAS (torch.bmm, with TF32 when enabled, like the einsum) still do the math.
Warp only moves data, through shared memory so that both reads and writes are coalesced:
  transpose_complex  [rows, cols] -> [cols, rows]                  local conv:
                     [num_patches * channels, num_freq] <-> [num_freq, num_patches * channels]
  gather_corners     spectrum -> the kept modes, [num_modes, batch, channels]              global conv
  scatter_corners    the kept modes -> a spectrum that is zero everywhere else             global conv

Each spectral conv is one autograd Function with the gradients written out (below), which also replaces autograd's
generic FFT backward (zero-padded full spectra and Hermitian scaling passes).

Gradients
---------
Both convs compute   y = irfftn(S(W . P(rfftn(x))))
where P picks the kept modes and S puts them back into a zero spectrum (S is the adjoint of P; for the local conv,
which keeps every mode of a patch, both are the identity). For a loss L with g = dL/dy:

    dL/dx = irfftn(S(W^H . P(rfftn(g))))                           the same conv with the conjugate weights
    dL/dW = (b / a) * h * sum over batch of conj(P(rfftn(x))) P(rfftn(g))

  a, b : scale of the forward / inverse transform for fft_norm, with a * b = 1 / n (n = number of spatial points)
  h    : 2 on the half-axis frequencies that stand for a conjugate pair, 1 on the self-conjugate ones
         (frequency 0 and, for an even length N, frequency N / 2), since irfftn counts the pairs twice

This is exactly what torch's autograd computes for the PyTorch implementation, and outputs and gradients match it
up to float round-off. The parameters are the same, so checkpoints work with both implementations.
Only first-order gradients are supported (the backward passes are once_differentiable, so create_graph=True raises
an error instead of silently dropping second-order terms), and only float32.

Requirements: a CUDA GPU and warp-lang. The default warp-lang wheel is built for CUDA 13 (driver >= 580); with an
older driver install the CUDA 12 wheel (e.g. warp_lang-1.20.1+cu12 from https://github.com/NVIDIA/warp/releases).
"""

import math
from typing import Any

import torch
import warp as wp
from torch.autograd.function import once_differentiable

wp.config.log_level = wp.LOG_WARNING   # no start-up banner or per-kernel load messages in the training logs
wp.init()
if not wp.is_cuda_available():
    raise RuntimeError("Warp finds no CUDA device. If a GPU is present, the warp-lang wheel probably needs a newer "
                       "driver than installed (the default wheel needs CUDA 13); install the +cu12 wheel instead.")

TRANSPOSE_TILE = 32                 # transpose_complex moves 32 x 32 tiles
# bytes; the corner kernels keep one (channels, half_axis_modes) tile in shared memory
SHARED_MEMORY_PER_TILE = 48 * 1024


# =============================================================================
# PyTorch <-> Warp
# =============================================================================
def _complex_to_warp(tensor: torch.Tensor, shape: tuple[int, int]) -> Any:
    """A complex64 tensor as a 2D Warp array of vec2f (real, imag) of the given shape, sharing its memory."""
    real_view = torch.view_as_real(tensor).reshape(*shape, 2)
    return wp.from_torch(real_view.detach(), dtype=wp.vec2f, requires_grad=False, return_ctype=True)


def _launch(kernel: Any, grid: tuple[int, ...], inputs: list[Any], like: torch.Tensor, block_dim: int = 128) -> None:
    """Launch on the GPU and the current CUDA stream of `like`: Warp then runs in order with the PyTorch ops around
    it, and on the right GPU in each DistributedDataParallel process."""
    wp.launch_tiled(kernel, dim=grid, inputs=inputs, block_dim=block_dim,
                    device=wp.device_from_torch(like.device),
                    stream=wp.stream_from_torch(torch.cuda.current_stream(like.device)))


# =============================================================================
# Complex transpose
# =============================================================================
@wp.kernel
def _transpose_complex_kernel(source: wp.array2d(dtype=wp.vec2f), target: wp.array2d(dtype=wp.vec2f)):
    tile_row, tile_col = wp.tid()
    tile = wp.tile_load(source, shape=(TRANSPOSE_TILE, TRANSPOSE_TILE),
                        offset=(tile_row * TRANSPOSE_TILE, tile_col * TRANSPOSE_TILE), storage="shared")
    wp.tile_store(target, wp.tile_transpose(tile), offset=(tile_col * TRANSPOSE_TILE, tile_row * TRANSPOSE_TILE))


def transpose_complex(matrix: torch.Tensor) -> torch.Tensor:
    """[rows, cols] -> [cols, rows] for a contiguous complex64 matrix (tiles at the edges are bounds-checked)."""
    num_rows, num_cols = matrix.shape
    transposed = torch.empty(num_cols, num_rows, dtype=torch.complex64, device=matrix.device)
    grid = ((num_rows + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, (num_cols + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE)
    _launch(_transpose_complex_kernel, grid,
            [_complex_to_warp(matrix, (num_rows, num_cols)), _complex_to_warp(transposed, (num_cols, num_rows))],
            like=matrix)
    return transposed


# =============================================================================
# Corners of the global spectrum
# =============================================================================
class CornerLayout:
    """Where the kept modes of GlobalSpectralConv sit in the rfftn spectrum (see the corners in model.py).

    The spectrum [batch, channels, *full_axes, half_axis] is seen as a matrix [batch * channels, rows * half_axis],
    with one row per position on the full FFT axes (2D: x; 3D: x, y). Every corner keeps
    rows_per_corner = prod(modes[:-1]) rows, and on each of them the first half_axis_modes entries.

    The kept modes are numbered corner by corner, then row-major over modes, i.e. in the order of the weight
    [num_corners, in_channels, out_channels, *modes] once its mode axes are moved to the front and flattened
    (see model.py).
    """

    def __init__(self, spatial_shape: tuple[int, ...], modes: tuple[int, ...], num_corners: int):
        *full_axis_sizes, last_axis_size = spatial_shape
        *full_axis_modes, self.half_axis_modes = modes
        self.half_axis_length = last_axis_size // 2 + 1
        self.num_corners = num_corners

        # 2D data has one full FFT axis; treat it as a second axis of size 1 so the kernels handle 2D and 3D alike
        padding = [1] * (2 - len(full_axis_sizes))
        self.size_1, self.size_2 = full_axis_sizes + padding
        self.modes_1, self.modes_2 = full_axis_modes + padding

        self.num_rows = self.size_1 * self.size_2
        self.rows_per_corner = self.modes_1 * self.modes_2
        self.num_kept_rows = num_corners * self.rows_per_corner
        self.num_modes = self.num_kept_rows * self.half_axis_modes

    def kernel_args(self) -> list[int]:
        return [self.half_axis_length, self.size_1, self.size_2, self.modes_1, self.modes_2]


@wp.func
def _spectrum_row(kept_row: int, size_1: int, size_2: int, modes_1: int, modes_2: int):
    """Row in the spectrum of the kept_row-th kept row. Corner k keeps the 'start' (bit 0) or 'end' (bit 1)
    frequencies of full axis i according to bit i of k (the first axis varies fastest, as in corner_positions)."""
    rows_per_corner = modes_1 * modes_2
    corner = kept_row // rows_per_corner
    row_in_corner = kept_row % rows_per_corner
    index_1 = row_in_corner // modes_2
    index_2 = row_in_corner % modes_2
    if (corner & 1) == 1:
        index_1 = size_1 - modes_1 + index_1
    if ((corner >> 1) & 1) == 1:
        index_2 = size_2 - modes_2 + index_2
    return index_1 * size_2 + index_2


_corner_kernels: dict[tuple[int, int], tuple[Any, Any]] = {}   # (channels, half_axis_modes) -> (gather, scatter)


def _get_corner_kernels(num_channels: int, half_axis_modes: int) -> tuple[Any, Any]:
    """The gather / scatter kernels for one tile shape (tile shapes are compile-time constants in Warp).

    One block per (batch sample, kept row) moves a (channels, half_axis_modes) tile: in the spectrum its rows are
    contiguous along the half axis, in [modes, batch, channels] its rows are contiguous along the channels.
    """
    key = (num_channels, half_axis_modes)
    if key not in _corner_kernels:

        @wp.kernel(module="unique")
        def gather(spectrum: wp.array2d(dtype=wp.vec2f), kept_modes: wp.array2d(dtype=wp.vec2f),
                   half_axis_length: int, size_1: int, size_2: int, modes_1: int, modes_2: int):
            sample, kept_row = wp.tid()
            row = _spectrum_row(kept_row, size_1, size_2, modes_1, modes_2)
            tile = wp.tile_load(spectrum, shape=(num_channels, half_axis_modes),
                                offset=(sample * num_channels, row * half_axis_length), storage="shared")
            wp.tile_store(kept_modes, wp.tile_transpose(tile),
                          offset=(kept_row * half_axis_modes, sample * num_channels))

        @wp.kernel(module="unique")
        def scatter(kept_modes: wp.array2d(dtype=wp.vec2f), spectrum: wp.array2d(dtype=wp.vec2f),
                    half_axis_length: int, size_1: int, size_2: int, modes_1: int, modes_2: int):
            sample, kept_row = wp.tid()
            row = _spectrum_row(kept_row, size_1, size_2, modes_1, modes_2)
            tile = wp.tile_load(kept_modes, shape=(half_axis_modes, num_channels),
                                offset=(kept_row * half_axis_modes, sample * num_channels), storage="shared")
            wp.tile_store(spectrum, wp.tile_transpose(tile), offset=(sample * num_channels, row * half_axis_length))

        _corner_kernels[key] = (gather, scatter)
    return _corner_kernels[key]


def corner_tile_fits(num_channels: int, half_axis_modes: int) -> bool:
    return num_channels * half_axis_modes * 8 <= SHARED_MEMORY_PER_TILE


def gather_corners(spectrum: torch.Tensor, layout: CornerLayout) -> torch.Tensor:
    """[batch, channels, *spectrum_shape] -> the kept modes, [num_modes, batch, channels]."""
    batch_size, num_channels = spectrum.shape[:2]
    kept_modes = torch.empty(layout.num_modes, batch_size, num_channels, dtype=torch.complex64, device=spectrum.device)
    gather, _ = _get_corner_kernels(num_channels, layout.half_axis_modes)
    _launch(gather, (batch_size, layout.num_kept_rows),
            [_complex_to_warp(spectrum, (batch_size * num_channels, layout.num_rows * layout.half_axis_length)),
             _complex_to_warp(kept_modes, (layout.num_modes, batch_size * num_channels))] + layout.kernel_args(),
            like=spectrum)
    return kept_modes


def scatter_corners(kept_modes: torch.Tensor, layout: CornerLayout,
                    spectrum_shape: tuple[int, ...]) -> torch.Tensor:
    """Inverse of gather_corners: [num_modes, batch, channels] -> a spectrum that is zero outside the corners."""
    _, batch_size, num_channels = kept_modes.shape
    spectrum = torch.zeros(batch_size, num_channels, *spectrum_shape, dtype=torch.complex64, device=kept_modes.device)
    _, scatter = _get_corner_kernels(num_channels, layout.half_axis_modes)
    _launch(scatter, (batch_size, layout.num_kept_rows),
            [_complex_to_warp(kept_modes, (layout.num_modes, batch_size * num_channels)),
             _complex_to_warp(spectrum, (batch_size * num_channels, layout.num_rows * layout.half_axis_length))]
            + layout.kernel_args(), like=kept_modes)
    return spectrum


# =============================================================================
# Spectral convolutions with explicit gradients
# =============================================================================
def _weight_grad_scale(fft_norm: str, spatial_shape: tuple[int, ...], half_axis_modes: int,
                       device: torch.device) -> torch.Tensor:
    """(b / a) * h of the weight gradient (module docstring), for the first half_axis_modes half-axis frequencies."""
    n = math.prod(spatial_shape)
    inverse_over_forward = {"backward": 1.0 / n, "forward": float(n), "ortho": 1.0}[fft_norm]
    frequency = torch.arange(half_axis_modes, device=device)
    is_self_conjugate = (frequency == 0) | (2 * frequency == spatial_shape[-1])
    return inverse_over_forward * torch.where(is_self_conjugate, 1.0, 2.0)


class _GlobalSpectralConvFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, mode_weight: torch.Tensor, layout: CornerLayout,
                spatial_axes: tuple[int, ...], fft_norm: str) -> torch.Tensor:
        # x: [batch, in_channels, *spatial_shape]
        # mode_weight: [num_modes, in_channels, out_channels], one complex matrix per kept mode
        spatial_shape = tuple(x.shape[2:])
        spectrum_shape = (*spatial_shape[:-1], layout.half_axis_length)

        # [batch, in_channels, *spectrum_shape] -> [num_modes, batch, in_channels] -> [num_modes, batch, out_channels]
        #   -> [batch, out_channels, *spectrum_shape]
        spectrum = torch.fft.rfftn(x, dim=spatial_axes, norm=fft_norm)
        input_modes = gather_corners(spectrum, layout)
        output_modes = torch.bmm(input_modes, mode_weight)
        output_spectrum = scatter_corners(output_modes, layout, spectrum_shape)

        ctx.save_for_backward(input_modes, mode_weight)
        ctx.layout, ctx.spatial_axes, ctx.fft_norm = layout, spatial_axes, fft_norm
        ctx.spatial_shape, ctx.spectrum_shape = spatial_shape, spectrum_shape
        return torch.fft.irfftn(output_spectrum, s=spatial_shape, dim=spatial_axes, norm=fft_norm)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any,
                 grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        input_modes, mode_weight = ctx.saved_tensors
        layout, spatial_axes, fft_norm = ctx.layout, ctx.spatial_axes, ctx.fft_norm

        grad_spectrum = torch.fft.rfftn(grad_output.contiguous(), dim=spatial_axes, norm=fft_norm)
        grad_modes = gather_corners(grad_spectrum, layout)                        # [num_modes, batch, out_channels]

        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input_modes = torch.bmm(grad_modes, mode_weight.mH)              # [num_modes, batch, in_channels]
            grad_input_spectrum = scatter_corners(grad_input_modes, layout, ctx.spectrum_shape)
            grad_x = torch.fft.irfftn(grad_input_spectrum, s=ctx.spatial_shape, dim=spatial_axes, norm=fft_norm)
        if ctx.needs_input_grad[1]:
            # the half-axis frequency of mode q is q % half_axis_modes
            scale = _weight_grad_scale(fft_norm, ctx.spatial_shape, layout.half_axis_modes, input_modes.device)
            scale = scale.repeat(layout.num_kept_rows).view(-1, 1, 1)
            # [num_modes, in_channels, out_channels]
            grad_weight = torch.bmm(input_modes.mH, grad_modes) * scale
        return grad_x, grad_weight, None, None, None


class _LocalSpectralConvFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, patches: torch.Tensor, frequency_weight: torch.Tensor,
                spatial_axes: tuple[int, ...], fft_norm: str) -> torch.Tensor:
        # patches: [num_patches, in_channels, *psize], num_patches = all patches of all samples in the batch
        # frequency_weight: [num_freq, in_channels, out_channels], one complex matrix per patch frequency,
        #   num_freq = prod(patch_spectrum) with patch_spectrum = (*psize[:-1], psize[-1] // 2 + 1)
        num_patches, in_channels, *patch_shape = patches.shape
        num_frequencies, _, out_channels = frequency_weight.shape

        # [num_patches, in_channels, *patch_spectrum]
        patch_spectrum = torch.fft.rfftn(patches, dim=spatial_axes, norm=fft_norm)
        patch_spectrum_shape = tuple(patch_spectrum.shape[2:])
        # frequency-major, so that the channel mixing is one batched matmul over the frequencies
        input_by_frequency = transpose_complex(patch_spectrum.reshape(num_patches * in_channels, num_frequencies))
        input_by_frequency = input_by_frequency.view(num_frequencies, num_patches, in_channels)
        output_by_frequency = torch.bmm(input_by_frequency, frequency_weight)  # [num_freq, num_patches, out_channels]
        mixed_spectrum = transpose_complex(output_by_frequency.view(num_frequencies, num_patches * out_channels))

        ctx.save_for_backward(input_by_frequency, frequency_weight)
        ctx.spatial_axes, ctx.fft_norm = spatial_axes, fft_norm
        ctx.patch_shape, ctx.patch_spectrum_shape = tuple(patch_shape), patch_spectrum_shape
        return torch.fft.irfftn(mixed_spectrum.view(num_patches, out_channels, *patch_spectrum_shape),
                                s=tuple(patch_shape), dim=spatial_axes, norm=fft_norm)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any,
                 grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        input_by_frequency, frequency_weight = ctx.saved_tensors
        num_frequencies, num_patches, in_channels = input_by_frequency.shape
        out_channels = frequency_weight.shape[-1]
        spatial_axes, fft_norm = ctx.spatial_axes, ctx.fft_norm

        grad_spectrum = torch.fft.rfftn(grad_output.contiguous(), dim=spatial_axes, norm=fft_norm)
        grad_by_frequency = transpose_complex(grad_spectrum.reshape(num_patches * out_channels, num_frequencies))
        grad_by_frequency = grad_by_frequency.view(num_frequencies, num_patches, out_channels)

        grad_patches = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.bmm(grad_by_frequency, frequency_weight.mH)    # [num_freq, num_patches, in_channels]
            grad_input_spectrum = transpose_complex(grad_input.view(num_frequencies, num_patches * in_channels))
            grad_input_spectrum = grad_input_spectrum.view(num_patches, in_channels, *ctx.patch_spectrum_shape)
            grad_patches = torch.fft.irfftn(grad_input_spectrum, s=ctx.patch_shape, dim=spatial_axes, norm=fft_norm)
        if ctx.needs_input_grad[1]:
            # the frequencies are flattened row-major, so the half-axis frequency of f is f % half_axis_length
            half_axis_length = ctx.patch_spectrum_shape[-1]
            scale = _weight_grad_scale(fft_norm, ctx.patch_shape, half_axis_length, input_by_frequency.device)
            scale = scale.repeat(num_frequencies // half_axis_length).view(-1, 1, 1)
            # [num_freq, in_channels, out_channels]
            grad_weight = torch.bmm(input_by_frequency.mH, grad_by_frequency) * scale
        return grad_patches, grad_weight, None, None


def _check_float32(x: torch.Tensor) -> None:
    if x.dtype != torch.float32:
        raise TypeError(f"The Warp spectral convs (use_warp=True) support float32 only, got {x.dtype}; "
                        f"use use_warp=False for other dtypes.")


def global_spectral_conv(x: torch.Tensor, mode_weight: torch.Tensor, layout: CornerLayout,
                         spatial_axes: tuple[int, ...], fft_norm: str) -> torch.Tensor:
    """GlobalSpectralConv.forward with Warp: x [batch, in_channels, *spatial] -> [batch, out_channels, *spatial]."""
    _check_float32(x)
    return _GlobalSpectralConvFunction.apply(x.contiguous(), mode_weight, layout, spatial_axes, fft_norm)


def local_spectral_conv(patches: torch.Tensor, frequency_weight: torch.Tensor,
                        spatial_axes: tuple[int, ...], fft_norm: str) -> torch.Tensor:
    """LocalSpectralConv on patches with Warp:
    [num_patches, in_channels, *psize] -> [num_patches, out_channels, *psize]."""
    _check_float32(patches)
    return _LocalSpectralConvFunction.apply(patches.contiguous(), frequency_weight, spatial_axes, fft_norm)

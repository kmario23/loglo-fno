"""
Losses for one-step and autoregressive training.
pred and target have shape [batch, *spatial, time, channels] (2D or 3D spatial).

RelativeL2Loss            relative L2 error, averaged over the batch
RadialBinnedSpectralLoss  spectral error in bins of the radial wavenumber, by default in the mid and high bins
SPHERELoss2D/3D           spectral error of non-overlapping patches, weighted up at high frequencies
"""
import math
from collections.abc import Sequence

import einops
import torch
import torch.nn.functional as F
from torch import nn


class RelativeL2Loss:
    """
    Relative L2 error ||pred - target|| / ||target|| of each sample, averaged over the batch. The norms run over all
    points, time steps and channels of a sample; eps keeps the loss finite for a target that is 0 everywhere.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        sample_dims = tuple(range(1, target.ndim))
        error_norm = torch.linalg.vector_norm(pred - target, dim=sample_dims)   # [batch]
        target_norm = torch.linalg.vector_norm(target, dim=sample_dims)         # [batch]
        return (error_norm / (target_norm + self.eps)).mean()


class RadialBinnedSpectralLoss:
    """
    Frequency-aware loss of the paper (Section 3.2, Eq. 5):
    spectral error binned by radial wavenumber into low (< i_low), mid (i_low..i_high) and high (>= i_high)
    frequencies, averaged (or summed) over channels and time; the loss is the sum of the errors of the given bands,
    times lambda_weight (lambda in Eq. 6). The paper penalizes the mid and high frequencies; the low band includes the
    mean (wavenumber 0).

    For every spatial axis of length n, the wavenumbers 0..n//2 - 1 are binned by floor(radius). In 2D, the bins go up
    to min(nx, ny) // 2 - 1 (wavenumbers beyond it are left out); in 3D, up to the largest radius.
    domain_lengths: (Lx, Ly, Lz) that scale the error; Lz is only used for 3D data.
    """

    def __init__(self, domain_lengths: Sequence[float] = (1.0, 1.0, 1.0), i_low: int = 4, i_high: int = 12,
                 reduction: str = "mean", lambda_weight: float = 1.0, bands: Sequence[str] = ("mid", "high")):
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
        band_slices = {"low": slice(0, i_low), "mid": slice(i_low, i_high), "high": slice(i_high, None)}
        if isinstance(bands, str) or not bands or not set(bands) <= set(band_slices):
            raise ValueError(f"bands must be a list of one or more of {list(band_slices)}, got {bands!r}")
        self.bands = {name: bins for name, bins in band_slices.items() if name in bands}
        self.domain_lengths = tuple(domain_lengths)
        self.reduction = reduction
        self.lambda_weight = lambda_weight
        self._bins: dict[tuple[tuple[int, ...], torch.device], tuple[torch.Tensor, int]] = {}

    @staticmethod
    def _num_bins(spatial_shape: tuple[int, ...]) -> int:
        """Number of radial bins of a grid (see the class docstring)"""
        if len(spatial_shape) == 2:
            return min(spatial_shape) // 2
        return math.isqrt(sum((size // 2 - 1) ** 2 for size in spatial_shape)) + 1

    def empty_bands(self, spatial_shape: tuple[int, ...]) -> list[str]:
        """The given bands that have no wavenumbers on a grid of this shape; the loss needs a grid without any."""
        return [name for name, band in self.bands.items() if not range(self._num_bins(spatial_shape))[band]]

    def check_grid(self, spatial_shape: tuple[int, ...]) -> None:
        """Raises a ValueError if the grid is too small for the bands."""
        empty_bands = self.empty_bands(spatial_shape)
        if empty_bands:
            raise ValueError(f"The radial binned spectral loss has no wavenumbers in the bands {empty_bands}: a grid "
                             f"of shape {spatial_shape} has the bins 0..{self._num_bins(spatial_shape) - 1}. Lower "
                             f"i_low and i_high, or leave these bands out.")

    def _radial_bins(self, spatial_shape: tuple[int, ...], device: torch.device) -> tuple[torch.Tensor, int]:
        """
        The bin of each wavenumber 0..n//2 - 1 of every axis, flattened, and the number of bins; computed once per grid.
        The wavenumbers that are left out get one extra bin after the last one.
        """
        key = (spatial_shape, device)
        if key not in self._bins:
            self.check_grid(spatial_shape)
            wavenumbers = torch.meshgrid(*(torch.arange(size // 2) for size in spatial_shape), indexing="ij")
            radii = torch.stack(wavenumbers).pow(2).sum(dim=0).sqrt().floor().long().flatten()
            num_bins = self._num_bins(spatial_shape)
            self._bins[key] = radii.clamp(max=num_bins).to(device), num_bins
        return self._bins[key]

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred, target: [batch, *spatial, time, channels]"""
        spatial_dims = target.ndim - 3
        if spatial_dims not in (2, 3):
            raise ValueError(f"Expected 2D or 3D data, i.e. 5 or 6 dims, got shape {tuple(target.shape)}")
        spatial_shape = tuple(target.shape[1:-2])

        # the FFT is linear, so the spectral error is the FFT of the (real) error
        spectrum = torch.fft.rfftn(pred - target, dim=tuple(range(1, 1 + spatial_dims)))
        # the non-negative wavenumbers 0..n//2 - 1 of every spatial axis
        spectrum = spectrum[(slice(None), *(slice(0, size // 2) for size in spatial_shape))]
        # the mean over the batch is taken before the binning, which then has less to sum: [*(n // 2), time, channels]
        squared_error = torch.view_as_real(spectrum).square().sum(dim=-1).mean(dim=0)

        # sum of the Fourier error in each radial bin: [bins, time, channels]
        bins, num_bins = self._radial_bins(spatial_shape, target.device)
        binned_error = squared_error.new_zeros(num_bins + 1, *squared_error.shape[-2:])
        binned_error = binned_error.index_add(0, bins, squared_error.flatten(0, spatial_dims - 1))[:num_bins]

        # the error of each penalized band: mean over its bins, then mean (or sum) over time and channels
        reduce = torch.mean if self.reduction == "mean" else torch.sum
        band_errors = torch.stack([reduce(binned_error[band].sqrt().mean(dim=0)) for band in self.bands.values()])
        scale = math.prod(self.domain_lengths[:spatial_dims]) / math.prod(spatial_shape)
        return self.lambda_weight * scale * band_errors.sum()


class SPHERELoss2D(nn.Module):
    """
    Spectral Patch High-frequency Emphasized Residual Energy (SPHERE) loss of the paper (Appendix D.1):
    the energy of the error spectrum of each patch, weighted up at high frequencies.

    patch_size: size of the square patches
    stride: stride of the patch extraction (None: patch_size, i.e. non-overlapping patches)
    alpha: strength of the high-frequency emphasis
    p: exponent of the frequency weighting
    lambda_spectral: weight of the loss
    reduction: 'mean' or 'sum' over the channels and the frequencies of a patch; batch, time and patches are averaged
    """

    def __init__(self, patch_size: int = 16, stride: int | None = None, alpha: float = 1.0, p: float = 2.0,
                 lambda_spectral: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride if stride else patch_size
        self.alpha = alpha
        self.p = p
        self.lambda_spectral = lambda_spectral
        self.reduction = reduction

        self.freq_weight = self._compute_frequency_weights(patch_size)

    def _compute_frequency_weights(self, size: int) -> torch.Tensor:
        """1 + alpha * |k|^p with the frequency magnitude |k| normalized to [0, 1]: [1, 1, size, size]"""
        kx = torch.fft.fftfreq(size, d=1.0).reshape(1, 1, 1, size).to(torch.float32)
        ky = torch.fft.fftfreq(size, d=1.0).reshape(1, 1, size, 1).to(torch.float32)
        freq_magnitude = torch.sqrt(kx**2 + ky**2)
        freq_magnitude /= (freq_magnitude.max() + 1e-8)
        return 1 + self.alpha * (freq_magnitude ** self.p)

    def extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, nx, ny, time, channels] -> [batch, time, channels, num_patches, patch_size, patch_size]"""
        nb, nx, ny, nt, nc = x.shape
        x_reshaped = x.permute(0, 3, 4, 1, 2).reshape(nb * nt * nc, 1, nx, ny)
        patches = F.unfold(x_reshaped, kernel_size=self.patch_size, stride=self.stride)
        num_patches = patches.shape[-1]
        return patches.view(nb, nt, nc, num_patches, self.patch_size, self.patch_size)

    def spectral_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Weighted error energy of the patches; with reduction='mean', its mean over everything."""
        diff_patches = self.extract_patches(pred) - self.extract_patches(target)

        def fft_and_weight(diff: torch.Tensor) -> torch.Tensor:
            diff_fft = torch.fft.fft2(diff, norm="ortho")
            weight = self.freq_weight.to(diff.device)
            return weight * (diff_fft.real ** 2 + diff_fft.imag ** 2)

        fft_loss = torch.vmap(torch.vmap(fft_and_weight, in_dims=1), in_dims=2)(diff_patches)
        # the vmaps put channels and time first: [channels, time, batch, num_patches, patch_size, patch_size]
        loss = fft_loss.mean(dim=(1, 2, 3))   # mean over time, batch and patches: [channels, patch_size, patch_size]
        return loss.mean() if self.reduction == "mean" else loss.sum()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.lambda_spectral * self.spectral_loss(pred, target)


class SPHERELoss3D(nn.Module):
    """
    3D version of SPHERELoss2D, on non-overlapping patches.

    patch_size: (px, py, pz), or an int for cubic patches; must divide (nx, ny, nz)
    reduction: 'mean' or 'sum' over the batch, the channels and the z frequencies of a patch; the patches and their
        x and y frequencies are averaged
    alpha, p and lambda_spectral are those of SPHERELoss2D.
    """

    def __init__(self, patch_size: int | Sequence[int] = (8, 8, 16), alpha: float = 1.0, p: float = 2.0,
                 lambda_spectral: float = 1.0, reduction: str = "mean"):
        super().__init__()
        px, py, pz = (patch_size,) * 3 if isinstance(patch_size, int) else patch_size
        self.patch_size = (px, py, pz)
        self.alpha = alpha
        self.p = p
        self.lambda_spectral = lambda_spectral
        self.reduction = reduction

        self.freq_weight = self._compute_3d_frequency_weights(self.patch_size)

    def _compute_3d_frequency_weights(self, patch_size: tuple[int, int, int]) -> torch.Tensor:
        """1 + alpha * |k|^p with the frequency magnitude |k| normalized to [0, 1]: [1, 1, px, py, pz]"""
        px, py, pz = patch_size

        kx = torch.fft.fftfreq(px).reshape(1, 1, px, 1, 1)
        ky = torch.fft.fftfreq(py).reshape(1, 1, 1, py, 1)
        kz = torch.fft.fftfreq(pz).reshape(1, 1, 1, 1, pz)

        freq_magnitude = torch.sqrt(kx**2 + ky**2 + kz**2)
        freq_magnitude /= (freq_magnitude.max() + 1e-8)
        return 1 + self.alpha * (freq_magnitude ** self.p)

    def extract_patches_3d(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, channels, nx, ny, nz] -> [batch, channels, num_patches, px, py, pz]"""
        nx, ny, nz = x.shape[2:]
        px, py, pz = self.patch_size
        if nx % px or ny % py or nz % pz:
            raise ValueError(f"Patch size {self.patch_size} must divide the spatial shape {(nx, ny, nz)}")
        return einops.rearrange(x, "nb nc (nx px) (ny py) (nz pz) -> nb nc (nx ny nz) px py pz", px=px, py=py, pz=pz)

    def spectral_loss_3d(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred, target: [batch, nx, ny, nz, time, channels]; time and channels are treated as one channel axis."""
        if pred.ndim != 6 or target.ndim != 6:
            raise ValueError("Input tensors must have shape (nb, nx, ny, nz, nt, nc) for 3D spectral loss.")
        nb, nx, ny, nz = pred.shape[:4]
        pred = pred.reshape(nb, nx, ny, nz, -1).permute(0, 4, 1, 2, 3)
        target = target.reshape(nb, nx, ny, nz, -1).permute(0, 4, 1, 2, 3)

        # [nb, nc, num_patches, px, py, pz]
        diff_patches = self.extract_patches_3d(pred) - self.extract_patches_3d(target)

        # FFT along the 3 spatial dimensions of the patches
        spectral_energy = torch.fft.fftn(diff_patches, dim=(-3, -2, -1), norm="ortho").abs().pow(2)
        weighted_loss = spectral_energy * self.freq_weight.to(spectral_energy.device)

        loss = weighted_loss.mean(dim=(2, 3, 4))   # mean over patches, px and py: [batch, channels, pz]
        return loss.mean() if self.reduction == "mean" else loss.sum()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.lambda_spectral * self.spectral_loss_3d(pred, target)

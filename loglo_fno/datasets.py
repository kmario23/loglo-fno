"""
Datasets of (state at t, state at t+1) pairs for one-step training, and of trajectories for autoregressive training and
evaluation.

Every sample is a tuple (xx, yy, grid, pde_param):
    xx         [*spatial, initial_step, channels]   the initial state(s)
    yy         [*spatial, time, channels]           the whole sample, starting with the initial state(s)
    grid       [*spatial, spatial_dim]              coordinates of the grid points
    pde_param  PDE parameter(s) of the trajectory (Reynolds number, Mach number and viscosities, or cooling time);
               0 for the datasets in which they do not vary (Wave-Gauss, CE-RP and Diffusion-Reaction)

CNS2DTurbPDEBench_*      2D compressible Navier-Stokes turbulence (PDEBench), one HDF5 file
KolmogorovFlow2DMNO_*    2D Kolmogorov flow (Li et al., 2022), one .npy file
TheWellTurbRad3D_*       3D turbulent radiative layer (The Well), one HDF5 file per cooling time
WaveGauss2DPoseidon_*    2D wave equation in a spatially varying medium (Wave-Gauss, Poseidon), NetCDF files
CERP2DPoseidon_*         2D compressible Euler four-quadrant Riemann problem (CE-RP, Poseidon), NetCDF files
DiffReact2DPDEBench_*    2D Diffusion-Reaction (PDEBench), one HDF5 file
"""
import bisect
import glob
import itertools
import math
import os
import re
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

Sample = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]   # (xx, yy, grid, pde_param)


class SampleDataset(Dataset[Sample]):
    """Base of the datasets below: a sized dataset of (xx, yy, grid, pde_param) samples."""
    grid: torch.Tensor   # the same for all samples: [*spatial, spatial_dim]

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Sample:
        raise NotImplementedError


def _check_index(idx: int, length: int) -> None:
    if not 0 <= idx < length:
        raise IndexError(f"index {idx} is out of range for a dataset of size {length}")


def _check_one_input_state(initial_step: int) -> None:
    """For the datasets of (state at t, state at t+1) pairs, whose samples have no room for more input states."""
    if initial_step != 1:
        raise ValueError(f"One-step samples have one input state (initial_step=1), got initial_step={initial_step}")


def _check_num_timesteps(num_timesteps: int, initial_step: int, num_available: int) -> None:
    """Checks that there is a state to predict after the initial ones, and that the trajectories are long enough."""
    if not initial_step < num_timesteps <= num_available:
        raise ValueError(f"Requested {num_timesteps} timesteps of each trajectory (rollout_steps), but it must be "
                         f"between {initial_step + 1} (one prediction) and {num_available} (all available timesteps)")


class _HDF5HandlesMixin:
    """
    Keeps HDF5 files open for the on-demand reads of __getitem__.
    Handles are per process: a DataLoader worker never reuses a handle inherited from its parent via fork,
    and handles are dropped when the dataset is pickled (e.g., for spawn/forkserver DataLoader workers).
    """
    _handles: dict[str, Any] | None = None    # open h5py.File handles, keyed by path
    _handles_pid: int | None = None           # process that opened them

    def _get_file(self, path: str) -> Any:
        if self._handles is None or self._handles_pid != os.getpid():
            self._handles = {}
            self._handles_pid = os.getpid()
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def close(self) -> None:
        """Close the HDF5 handles opened by this process"""
        if self._handles and self._handles_pid == os.getpid():
            for hf in self._handles.values():
                hf.close()
        self._handles = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handles"] = None
        state["_handles_pid"] = None
        return state

    def __del__(self) -> None:
        self.close()


# =============================================================================
# 2D compressible Navier-Stokes turbulence (PDEBench)
# =============================================================================
class _CNS2DTurbPDEBench_Base(_HDF5HandlesMixin, SampleDataset):
    """
    2D compressible Navier-Stokes turbulence data of PDEBench, stored as one HDF5 file with a (nb, nt, nx, ny) dataset
    per field. The first ntrain trajectories are used for training and the last ntest for testing.
    Samples are read from the file on demand, so memory use does not grow with the dataset size or resolution.
    """
    ntrain = 900
    ntest = 100
    fields = ("density", "pressure", "Vx", "Vy")

    def __init__(self, datapath: str, n_steps: int | None = None, reduced_resolution: int = 1, initial_step: int = 1,
                 if_test: bool = False):
        """
        Args:
            datapath: path to the HDF5 file
            n_steps: number of timesteps to keep from each trajectory, starting at timestep 0 (None: all timesteps)
            reduced_resolution: spatial downsampling factor (1: full resolution)
            initial_step: number of initial states in xx
            if_test: the last ntest trajectories instead of the first ntrain
        """
        self.datapath = datapath
        self.initial_step = initial_step
        self.reduced_resolution = reduced_resolution
        self.nc = len(self.fields)  # number of channels: density, pressure, Vx, Vy

        with h5py.File(datapath, "r") as hf:
            missing = [field for field in self.fields if field not in hf]
            if missing:
                raise ValueError(f"{datapath} has no datasets {missing}; "
                                 f"expecting one (nb, nt, nx, ny) dataset per field")
            nb, nt = hf["density"].shape[:2]
            self.n_steps: int = nt if n_steps is None else n_steps
            if nb < self.ntrain + self.ntest:
                raise ValueError(f"Expected at least {self.ntrain + self.ntest} trajectories, got {nb}")
            _check_num_timesteps(self.n_steps, initial_step, num_available=nt)

            x = torch.tensor(hf["x-coordinate"][()], dtype=torch.float)
            y = torch.tensor(hf["y-coordinate"][()], dtype=torch.float)
            X, Y = torch.meshgrid(x, y, indexing="ij")
            self.grid = torch.stack((X, Y), dim=-1)[::reduced_resolution, ::reduced_resolution]   # (nx, ny, 2)

            # Mach number, shear and bulk viscosities: (1, 1, 3)
            self.pde_param = torch.tensor([hf.attrs["M"], hf.attrs["eta"], hf.attrs["zeta"]],
                                          dtype=torch.float32)[None, None, :]

        # trajectories of the split: index of the first one in the file, and their number
        self.first_traj = nb - self.ntest if if_test else 0
        self.n_traj = self.ntest if if_test else self.ntrain
        print(f"CNS2D {'test' if if_test else 'train'} split: {self.n_traj} trajectories of {self.n_steps} timesteps "
              f"on a {tuple(self.grid.shape[:-1])} grid, read on demand from {datapath}")

    def _load_traj(self, b: int, t_start: int, t_end: int) -> torch.Tensor:
        """All fields of trajectory b of the split over timesteps [t_start, t_end), downsampled: (nx, ny, nt, nc=4)"""
        hf = self._get_file(self.datapath)
        r = self.reduced_resolution
        traj = np.stack([hf[field][self.first_traj + b, t_start:t_end][:, ::r, ::r] for field in self.fields],
                        axis=-1)   # (nt, nx, ny, nc)
        return torch.from_numpy(traj.astype(np.float32, copy=False)).permute(1, 2, 0, 3)


class CNS2DTurbPDEBench_1StepDataset(_CNS2DTurbPDEBench_Base):
    """(state at t, state at t+1) pairs of all trajectories of the split; initial_step must be 1."""

    def __init__(self, datapath: str, reduced_resolution: int = 1, initial_step: int = 1, if_test: bool = False):
        _check_one_input_state(initial_step)
        super().__init__(datapath, reduced_resolution=reduced_resolution, initial_step=initial_step, if_test=if_test)
        self.n_pairs = self.n_steps - 1   # pairs per trajectory

    def __len__(self) -> int:
        return self.n_traj * self.n_pairs

    def __getitem__(self, idx: int) -> Sample:
        _check_index(idx, len(self))
        b, t = divmod(idx, self.n_pairs)
        data = self._load_traj(b, t, t + 2)   # (nx, ny, nt=2, nc=4): states at t and t+1
        return data[..., :self.initial_step, :], data, self.grid, self.pde_param


class CNS2DTurbPDEBench_AutoRegDataset(_CNS2DTurbPDEBench_Base):
    """The first rollout_steps timesteps of each trajectory of the split."""

    def __init__(self, datapath: str, reduced_resolution: int = 1, initial_step: int = 1, if_test: bool = False,
                 rollout_steps: int = 6):
        super().__init__(datapath, rollout_steps, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         if_test=if_test)
        self.rollout_steps = rollout_steps

    def __len__(self) -> int:
        return self.n_traj

    def __getitem__(self, idx: int) -> Sample:
        _check_index(idx, len(self))
        data = self._load_traj(idx, 0, self.n_steps)   # (nx, ny, nt, nc=4)
        return data[..., :self.initial_step, :], data, self.grid, self.pde_param


# =============================================================================
# 2D Kolmogorov flow (Li et al., 2022)
# =============================================================================
class _KolmogorovFlow2DMNO_Base(SampleDataset):
    """
    Kolmogorov flow data of Li et al. (2022, https://arxiv.org/abs/2106.06898), stored as a single .npy array of shape
    (nb, nt, nx, ny). The first ntrain trajectories are used for training and the last ntest for testing.
    The array is memory-mapped and only the timesteps of the split are loaded.
    """
    ntrain = 90
    ntest = 10
    T_start = 100           # the first 100 timesteps are left out, as in incremental FNO

    def __init__(self, datapath: str, n_steps: int, reduced_resolution: int = 1, initial_step: int = 1,
                 if_test: bool = False):
        """
        Args:
            datapath: path to the .npy file; its name must contain the Reynolds number
                (e.g., 2D_NS_Kolmogorov_Re5000.npy)
            n_steps: number of timesteps to keep from each trajectory, starting at timestep T_start - 1
            reduced_resolution: spatial downsampling factor (e.g. for zero-shot super-resolution experiments)
            initial_step: number of initial states in xx
            if_test: the last ntest trajectories instead of the first ntrain
        """
        self.initial_step = initial_step

        # Reynolds number as the PDE parameter
        match = re.search(r"Re(\d+(?:\.\d+)?)", os.path.basename(datapath))
        if match is None:
            raise ValueError(f"Cannot parse the Reynolds number from the file name: {datapath}")
        self.pde_param = torch.tensor(float(match.group(1)), dtype=torch.float32)

        sol_u = np.load(datapath, mmap_mode="r")   # (nb, nt, nx, ny)
        nb, nt, nx, ny = sol_u.shape
        t_end = self.T_start - 1 + n_steps
        if nb < self.ntrain + self.ntest:
            raise ValueError(f"Expected at least {self.ntrain + self.ntest} trajectories, got {nb}")
        _check_num_timesteps(n_steps, initial_step, num_available=nt - (self.T_start - 1))
        print(f"Loading KFlow dataset with sol_u shape: {sol_u.shape}, pde_param: {self.pde_param.item()}")

        split = slice(nb - self.ntest, nb) if if_test else slice(0, self.ntrain)
        traj = sol_u[split, self.T_start - 1:t_end, ::reduced_resolution, ::reduced_resolution]
        # (ntrain or ntest, n_steps, nx, ny)
        self.traj = torch.from_numpy(np.ascontiguousarray(traj, dtype=np.float32))

        grid_x = torch.linspace(0, 2 * np.pi, nx, dtype=torch.float32)
        grid_y = torch.linspace(0, 2 * np.pi, ny, dtype=torch.float32)
        X, Y = torch.meshgrid(grid_x, grid_y, indexing="ij")
        self.grid = torch.stack((X, Y), dim=-1)[::reduced_resolution, ::reduced_resolution]   # (nx, ny, 2)


class KolmogorovFlow2DMNO_1StepDataset(_KolmogorovFlow2DMNO_Base):
    """
    (state at t, state at t+1) pairs over the T timesteps after T_start of every trajectory of the split;
    initial_step must be 1.
    """
    T = 400                 # pairs per trajectory

    def __init__(self, datapath: str, reduced_resolution: int = 1, initial_step: int = 1, if_test: bool = False):
        _check_one_input_state(initial_step)
        # T + 1 states give T pairs
        super().__init__(datapath, self.T + 1, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         if_test=if_test)

    def __len__(self) -> int:
        return self.traj.shape[0] * self.T

    def __getitem__(self, idx: int) -> Sample:
        _check_index(idx, len(self))
        b, t = divmod(idx, self.T)
        data = self.traj[b, t:t + 2].permute(1, 2, 0)[..., None]   # (nx, ny, nt=2, nc=1): states at t and t+1
        return data[..., :self.initial_step, :], data, self.grid, self.pde_param


class KolmogorovFlow2DMNO_AutoRegDataset(_KolmogorovFlow2DMNO_Base):
    """rollout_steps timesteps of each trajectory of the split, from timestep T_start - 1."""

    def __init__(self, datapath: str, reduced_resolution: int = 1, initial_step: int = 1, if_test: bool = False,
                 rollout_steps: int = 400):
        super().__init__(datapath, rollout_steps, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         if_test=if_test)

    def __len__(self) -> int:
        return self.traj.shape[0]

    def __getitem__(self, idx: int) -> Sample:
        _check_index(idx, len(self))
        data = self.traj[idx].permute(1, 2, 0)[..., None]   # (nx, ny, nt, nc=1)
        return data[..., :self.initial_step, :], data, self.grid, self.pde_param


# =============================================================================
# 3D turbulent radiative layer (The Well)
# =============================================================================
class _TheWellTurbRad3D_MultiHDF5Base(_HDF5HandlesMixin, SampleDataset):
    """
    The Well's turbulent_radiative_layer_3D, stored as one HDF5 file per cooling time tcool.
    Fields are returned channels-last in the order (density, pressure, velocity_x, velocity_y, velocity_z).
    """
    # mean and std of each field over the training data, from
    # https://github.com/PolymathicAI/the_well/blob/master/datasets/turbulent_radiative_layer_3D/stats.yaml
    normalization_constants: ClassVar[dict[str, dict[str, float]]] = {
        "density": {"mean": 51.731807691915535, "std": 48.52033675753217},
        "pressure": {"mean": 0.9996479958965209, "std": 0.006013127948868812},
        "velocity_x": {"mean": -0.003852603517572648, "std": 0.037846706865762636},
        "velocity_y": {"mean": -9.648920464892393e-06, "std": 0.006450078892276761},
        "velocity_z": {"mean": -0.015510097878632383, "std": 0.023156755334309474},
    }
    means = torch.tensor([c["mean"] for c in normalization_constants.values()], dtype=torch.float32)
    stds = torch.tensor([c["std"] for c in normalization_constants.values()], dtype=torch.float32)

    # HDF5 datasets and the output channels they fill
    fields: tuple[tuple[str, int | slice], ...] = (("t0_fields/density", 0), ("t0_fields/pressure", 1),
                                                    ("t1_fields/velocity", slice(2, 5)))
    # max size of a single HDF5 read; bounds the temporary memory needed to load a sample
    read_block_bytes = 16 * 2**20

    samples: Sequence[tuple[int, ...]]   # set by the subclasses: (file index, trajectory, ...) of every sample

    def __init__(self, file_patterns: Sequence[str], initial_step: int = 1, reduced_resolution: int = 1,
                 reduced_resolution_t: int = 1, transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
                 normalize_data: bool = True):
        """
        Args:
            file_patterns: glob patterns of the HDF5 files (e.g., ['train/*.hdf5'])
            initial_step: number of initial states in xx
            reduced_resolution: spatial downsampling factor (1: full resolution)
            reduced_resolution_t: temporal downsampling factor (1: full resolution)
            transform: optional transform of the states, before normalization
            normalize_data: z-score every field with normalization_constants
        """
        self.initial_step = initial_step
        self.reduced_resolution = reduced_resolution
        self.reduced_resolution_t = reduced_resolution_t
        self.transform = transform
        self.normalize_data = normalize_data

        self.files: list[str] = []
        for pattern in file_patterns:
            self.files.extend(sorted(glob.glob(pattern)))
        if not self.files:
            raise FileNotFoundError(f"No HDF5 files match the patterns: {file_patterns}")

        # the grid is the same in every file
        with h5py.File(self.files[0], "r") as hf:
            x_grid = hf["dimensions/x"][()]
            y_grid = hf["dimensions/y"][()]
            z_grid = hf["dimensions/z"][()]
        grid = np.stack(np.meshgrid(x_grid[::reduced_resolution],
                                    y_grid[::reduced_resolution],
                                    z_grid[::reduced_resolution],
                                    indexing="ij"), axis=-1)   # (nx, ny, nz, 3)
        self.grid = torch.from_numpy(grid).float()

        # number of trajectories and timesteps (nb, nt) of each file, and its PDE parameter (cooling time tcool)
        self.file_shapes: list[tuple[int, int]] = []
        self.file_pde_params: list[float] = []
        for filepath in self.files:
            with h5py.File(filepath, "r") as hf:
                nb, nt = hf["t0_fields/density"].shape[:2]
                self.file_shapes.append((nb, nt))
                self.file_pde_params.append(float(hf["scalars/tcool"][()]))

    def __len__(self) -> int:
        return len(self.samples)

    def _load_traj(self, file_idx: int, b: int, t_start: int, t_stop: int) -> torch.Tensor:
        """
        All fields of trajectory b at timesteps range(t_start, t_stop, reduced_resolution_t), downsampled in space:
        (nx, ny, nz, nt, nc=5). The output is filled one block of x-planes at a time, so only the downsampled sample
        and one block are in memory.
        """
        hf = self._get_file(self.files[file_idx])
        r = self.reduced_resolution
        time_idx = range(t_start, t_stop, self.reduced_resolution_t)
        nx, ny, nz = self.grid.shape[:3]

        traj = np.empty((len(time_idx), nx, ny, nz, 5), dtype=np.float32)
        for name, channels in self.fields:
            dset = hf[name]
            plane_bytes = dset.dtype.itemsize * math.prod(dset.shape[3:])   # one full-resolution x-plane
            planes_per_block = max(1, self.read_block_bytes // plane_bytes)
            for k, t in enumerate(time_idx):
                for j0 in range(0, nx, planes_per_block):
                    j1 = min(j0 + planes_per_block, nx)
                    # every r-th x-plane is read from the file; y and z are subsampled in memory
                    traj[k, j0:j1, ..., channels] = dset[b, t, j0 * r:(j1 - 1) * r + 1:r][:, ::r, ::r]

        return torch.from_numpy(traj).permute(1, 2, 3, 0, 4)  # (nx, ny, nz, nt, nc=5)

    def _normalize(self, traj: torch.Tensor) -> torch.Tensor:
        """z-score traj in place, after setting near-zero velocities (|v| < 1e-5) to zero"""
        vel = traj[..., 2:]
        # a few x-planes at a time, since large temporary masks fragment the heap and make the memory of long-running
        # DataLoader workers grow
        planes = max(1, 2**20 // vel[0].numel())
        for i in range(0, vel.shape[0], planes):
            v = vel[i:i + planes]
            v.masked_fill_((v > -1e-5) & (v < 1e-5), 0.0)
        return traj.sub_(self.means).div_(self.stds)

    def _pde_param(self, file_idx: int) -> torch.Tensor:
        return torch.tensor(self.file_pde_params[file_idx], dtype=torch.float32)


class TheWellTurbRad3D_1StepMultiHDF5Dataset(_TheWellTurbRad3D_MultiHDF5Base):
    """(state at t, state at t+1) pairs of all trajectories in the files; initial_step must be 1."""

    def __init__(self, file_patterns: Sequence[str], initial_step: int = 1, reduced_resolution: int = 1,
                 transform: Callable[[torch.Tensor], torch.Tensor] | None = None, normalize_data: bool = True):
        _check_one_input_state(initial_step)
        super().__init__(file_patterns,
                         initial_step=initial_step,
                         reduced_resolution=reduced_resolution,
                         transform=transform,
                         normalize_data=normalize_data)

        # (file index, trajectory, timestep t) of every pair
        self.samples = [(file_idx, b, t)
                        for file_idx, (nb, nt) in enumerate(self.file_shapes)
                        for b in range(nb)
                        for t in range(nt - 1)]

    def __getitem__(self, idx: int) -> Sample:
        file_idx, b, t = self.samples[idx]
        data = self._load_traj(file_idx, b, t, t + 2)  # (nx, ny, nz, nt=2, nc=5): states at t and t+1

        if self.transform:
            # the input and target states are transformed separately
            data = torch.stack([self.transform(data[..., 0, :]), self.transform(data[..., 1, :])], dim=-2)
        if self.normalize_data:
            data = self._normalize(data)

        return data[..., :self.initial_step, :], data, self.grid, self._pde_param(file_idx)


class TheWellTurbRad3D_AutoregEvalMultiHDF5Dataset(_TheWellTurbRad3D_MultiHDF5Base):
    """The first rollout_steps timesteps (before temporal downsampling) of every trajectory in the files."""

    def __init__(self, file_patterns: Sequence[str], initial_step: int = 1, reduced_resolution: int = 1,
                 reduced_resolution_t: int = 1, transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
                 normalize_data: bool = True, rollout_steps: int = 101):
        super().__init__(file_patterns,
                         initial_step=initial_step,
                         reduced_resolution=reduced_resolution,
                         reduced_resolution_t=reduced_resolution_t,
                         transform=transform,
                         normalize_data=normalize_data)
        self.rollout_steps = rollout_steps
        # only every reduced_resolution_t-th timestep is loaded, so the initial states span that many more timesteps
        _check_num_timesteps(rollout_steps, initial_step * reduced_resolution_t,
                             num_available=min(nt for nb, nt in self.file_shapes))

        # (file index, trajectory) of every trajectory
        self.samples = [(file_idx, b)
                        for file_idx, (nb, nt) in enumerate(self.file_shapes)
                        for b in range(nb)]

    def __getitem__(self, idx: int) -> Sample:
        file_idx, b = self.samples[idx]
        data = self._load_traj(file_idx, b, 0, self.rollout_steps)  # (nx, ny, nz, nt, nc=5)

        if self.transform:
            data = self.transform(data)
        if self.normalize_data:
            data = self._normalize(data)

        return data[..., :self.initial_step, :], data, self.grid, self._pde_param(file_idx)


# =============================================================================
# Shared by the 2D datasets below
# =============================================================================
class _Trajectories2D_Base(_HDF5HandlesMixin, SampleDataset):
    """
    Trajectories of 2D fields, read from HDF5 files on demand, so memory use does not grow with the dataset size.
    Without rollout_steps, the samples are all initial_step + 1 consecutive states of every trajectory of the split;
    with rollout_steps, they are the first rollout_steps states of every trajectory of the split.
    Subclasses set name and splits, and implement _load_traj.
    """
    name: ClassVar[str]
    splits: ClassVar[dict[str, tuple[int, int]]]   # index of the first trajectory of each split, and its end

    def __init__(self, split: str, nt: int, grid: torch.Tensor, reduced_resolution: int = 1, initial_step: int = 1,
                 rollout_steps: int | None = None):
        """
        Args:
            split: one of the splits of the dataset
            nt: number of timesteps of each trajectory in the files
            grid: coordinates of the grid points at full resolution, (nx, ny, 2)
            reduced_resolution: spatial downsampling factor (1: full resolution)
            initial_step: number of initial states in xx
            rollout_steps: number of timesteps to keep from each trajectory (None: one-step samples)
        """
        if split not in self.splits:
            raise ValueError(f"{self.name} has the splits {list(self.splits)}, got {split!r}")
        if rollout_steps is not None:
            _check_num_timesteps(rollout_steps, initial_step, num_available=nt)
        self.initial_step = initial_step
        self.reduced_resolution = reduced_resolution
        self.grid = grid[::reduced_resolution, ::reduced_resolution]
        self.pde_param = torch.tensor(0.0)   # these datasets have no varying PDE parameter

        # trajectories of the split: index of the first one in the files, and their number
        self.first_traj, end_traj = self.splits[split]
        self.n_traj = end_traj - self.first_traj
        self.n_steps = initial_step + 1 if rollout_steps is None else rollout_steps   # states per sample
        self.n_samples = nt - initial_step if rollout_steps is None else 1            # samples per trajectory
        print(f"{self.name} {split} split: {self.n_traj} trajectories on a {tuple(self.grid.shape[:-1])} grid, read on "
              f"demand; {len(self)} samples of {self.n_steps} timesteps")

    def _load_traj(self, b: int, t_start: int, t_end: int) -> torch.Tensor:
        """Trajectory b of the files over timesteps [t_start, t_end), downsampled: (nx, ny, nt, nc)"""
        raise NotImplementedError

    def __len__(self) -> int:
        return self.n_traj * self.n_samples

    def __getitem__(self, idx: int) -> Sample:
        _check_index(idx, len(self))
        b, t = divmod(idx, self.n_samples)
        data = self._load_traj(self.first_traj + b, t, t + self.n_steps).contiguous()   # (nx, ny, nt, nc)
        return data[..., :self.initial_step, :], data, self.grid, self.pde_param


class _PoseidonVariable:
    """
    A variable of a Poseidon dataset (Herde et al., 2024, https://camlab-ethz.github.io/poseidon), stored either in the
    downloaded files <name>_0.nc, <name>_1.nc, ... of a directory, or in one file with all trajectories.
    The splits of the datasets refer to the files in alphabetical order (data_0, data_1, data_10, ...).
    """

    def __init__(self, datapath: str, name: str, n_traj: int):
        """
        Args:
            datapath: path to the directory, or to the file with all trajectories
            name: name of the variable, (nb, ...)
            n_traj: number of trajectories of the dataset
        """
        self.files = [datapath]
        if os.path.isdir(datapath):
            self.files = sorted(glob.glob(os.path.join(datapath, f"{name}_*.nc")))
        if not self.files:
            raise FileNotFoundError(f"No files {name}_*.nc in {datapath}")

        file_shapes = []
        for filepath in self.files:
            with h5py.File(filepath, "r") as hf:   # NetCDF-4 files are HDF5 files
                file_shapes.append(hf[name].shape)
        self.shape: tuple[int, ...] = file_shapes[0][1:]   # of one trajectory
        self.file_ends = list(itertools.accumulate(shape[0] for shape in file_shapes))   # trajectories up to each file
        if self.file_ends[-1] != n_traj:
            raise ValueError(f"Expected {n_traj} trajectories of {name!r} in {datapath}, got {self.file_ends[-1]}; "
                             f"are all files downloaded?")

    def locate(self, b: int) -> tuple[str, int]:
        """The file of trajectory b, and its index in this file"""
        file_idx = bisect.bisect_right(self.file_ends, b)
        return self.files[file_idx], b - (self.file_ends[file_idx - 1] if file_idx > 0 else 0)


def _unit_square_grid(nx: int, ny: int) -> torch.Tensor:
    """Grid of nx x ny points on [0, 1]^2, ends included: (nx, ny, 2). The coordinates in Poseidon's files are all 0."""
    X, Y = torch.meshgrid(torch.linspace(0, 1, nx), torch.linspace(0, 1, ny), indexing="ij")
    return torch.stack((X, Y), dim=-1)


# =============================================================================
# 2D wave equation (Wave-Gauss, Poseidon)
# =============================================================================
class _WaveGauss2DPoseidon_Base(_Trajectories2D_Base):
    """
    Wave-Gauss of Poseidon: the 2D wave equation in a spatially varying medium. Fields are returned in the order
    (displacement u, propagation field c). c does not change in time; it is repeated at every timestep.
    """
    name = "Wave-Gauss"
    splits: ClassVar[dict[str, tuple[int, int]]] = {"train": (0, 10212), "val": (10212, 10272), "test": (10272, 10512)}
    # mean and std of each field, from https://github.com/camlab-ethz/poseidon
    means = torch.tensor([0.0334376316, 2618.4593933], dtype=torch.float32)
    stds = torch.tensor([0.1171879068, 601.51658913], dtype=torch.float32)

    def __init__(self, datapath: str, split: str = "train", reduced_resolution: int = 1, initial_step: int = 1,
                 normalize_data: bool = True, rollout_steps: int | None = None):
        """
        Args:
            datapath: path to the directory of solution_*.nc and c_0.nc, or to one file with both variables
            normalize_data: z-score every field with means and stds
            The others are those of _Trajectories2D_Base.
        """
        n_traj = self.splits["test"][1]
        self.solution = _PoseidonVariable(datapath, "solution", n_traj)   # (nt, nx, ny) per trajectory
        self.c = _PoseidonVariable(datapath, "c", n_traj)                 # (nx, ny) per trajectory
        self.normalize_data = normalize_data
        nt, nx, ny = self.solution.shape
        super().__init__(split, nt, _unit_square_grid(nx, ny), reduced_resolution=reduced_resolution,
                         initial_step=initial_step, rollout_steps=rollout_steps)

    def _load_traj(self, b: int, t_start: int, t_end: int) -> torch.Tensor:
        """Both fields of trajectory b over timesteps [t_start, t_end), downsampled: (nx, ny, nt, nc=2)"""
        r = self.reduced_resolution
        filepath, i = self.solution.locate(b)
        u = torch.from_numpy(self._get_file(filepath)["solution"][i, t_start:t_end][:, ::r, ::r])   # (nt, nx, ny)
        filepath, i = self.c.locate(b)
        c = torch.from_numpy(self._get_file(filepath)["c"][i][::r, ::r])                            # (nx, ny)
        traj = torch.stack((u, c.expand_as(u)), dim=-1).permute(1, 2, 0, 3)
        return (traj - self.means) / self.stds if self.normalize_data else traj


class WaveGauss2DPoseidon_1StepDataset(_WaveGauss2DPoseidon_Base):
    """(state at t, state at t+1) pairs of all trajectories of the split."""

    def __init__(self, datapath: str, split: str = "train", reduced_resolution: int = 1, initial_step: int = 1,
                 normalize_data: bool = True):
        super().__init__(datapath, split, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         normalize_data=normalize_data)


class WaveGauss2DPoseidon_AutoRegDataset(_WaveGauss2DPoseidon_Base):
    """The first rollout_steps timesteps of each trajectory of the split."""

    def __init__(self, datapath: str, split: str = "train", reduced_resolution: int = 1, initial_step: int = 1,
                 normalize_data: bool = True, rollout_steps: int = 16):
        super().__init__(datapath, split, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         normalize_data=normalize_data, rollout_steps=rollout_steps)


# =============================================================================
# 2D compressible Euler four-quadrant Riemann problem (CE-RP, Poseidon)
# =============================================================================
class _CERP2DPoseidon_Base(_Trajectories2D_Base):
    """
    CE-RP of Poseidon: the 2D compressible Euler four-quadrant Riemann problem. Fields are returned in the order
    (density, horizontal velocity, vertical velocity, pressure); the energy, the last field in the files, is left out.
    """
    name = "CE-RP"
    splits: ClassVar[dict[str, tuple[int, int]]] = {"train": (0, 9640), "val": (9640, 9760), "test": (9760, 10000)}
    # mean and std of each field, from https://github.com/camlab-ethz/poseidon
    means = torch.tensor([0.80, 0.0, 0.0, 0.215], dtype=torch.float32)
    stds = torch.tensor([0.31, 0.391, 0.356, 0.185], dtype=torch.float32)

    def __init__(self, datapath: str, split: str = "train", reduced_resolution: int = 1, initial_step: int = 1,
                 normalize_data: bool = True, rollout_steps: int | None = None):
        """
        Args:
            datapath: path to the directory of data_*.nc, or to one file with all trajectories
            normalize_data: z-score every field with means and stds
            The others are those of _Trajectories2D_Base.
        """
        self.data = _PoseidonVariable(datapath, "data", self.splits["test"][1])   # (nt, 5, nx, ny) per trajectory
        self.normalize_data = normalize_data
        nt, _, nx, ny = self.data.shape
        super().__init__(split, nt, _unit_square_grid(nx, ny), reduced_resolution=reduced_resolution,
                         initial_step=initial_step, rollout_steps=rollout_steps)

    def _load_traj(self, b: int, t_start: int, t_end: int) -> torch.Tensor:
        """The four fields of trajectory b over timesteps [t_start, t_end), downsampled: (nx, ny, nt, nc=4)"""
        r = self.reduced_resolution
        filepath, i = self.data.locate(b)
        states = self._get_file(filepath)["data"][i, t_start:t_end, :4][..., ::r, ::r]   # (nt, nc, nx, ny)
        traj = torch.from_numpy(states).permute(2, 3, 0, 1)
        return (traj - self.means) / self.stds if self.normalize_data else traj


class CERP2DPoseidon_1StepDataset(_CERP2DPoseidon_Base):
    """(state at t, state at t+1) pairs of all trajectories of the split."""

    def __init__(self, datapath: str, split: str = "train", reduced_resolution: int = 1, initial_step: int = 1,
                 normalize_data: bool = True):
        super().__init__(datapath, split, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         normalize_data=normalize_data)


class CERP2DPoseidon_AutoRegDataset(_CERP2DPoseidon_Base):
    """The first rollout_steps timesteps of each trajectory of the split."""

    def __init__(self, datapath: str, split: str = "train", reduced_resolution: int = 1, initial_step: int = 1,
                 normalize_data: bool = True, rollout_steps: int = 21):
        super().__init__(datapath, split, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         normalize_data=normalize_data, rollout_steps=rollout_steps)


# =============================================================================
# 2D Diffusion-Reaction (PDEBench)
# =============================================================================
class _DiffReact2DPDEBench_Base(_Trajectories2D_Base):
    """
    2D Diffusion-Reaction data of PDEBench, stored as one HDF5 file with a group "0000", "0001", ... per trajectory.
    Fields are returned in the order (activator, inhibitor).
    The first 100 trajectories are used for testing and the other 900 for training.
    """
    name = "Diffusion-Reaction"
    splits: ClassVar[dict[str, tuple[int, int]]] = {"train": (100, 1000), "test": (0, 100)}

    def __init__(self, datapath: str, if_test: bool = False, reduced_resolution: int = 1, initial_step: int = 10,
                 rollout_steps: int | None = None):
        """
        Args:
            datapath: path to the HDF5 file
            if_test: the test trajectories instead of the training trajectories
            The others are those of _Trajectories2D_Base.
        """
        self.datapath = datapath
        with h5py.File(datapath, "r") as hf:
            nt = hf["0000/data"].shape[0]
            # the grid is the same for every trajectory
            x = torch.tensor(hf["0000/grid/x"][()], dtype=torch.float32)
            y = torch.tensor(hf["0000/grid/y"][()], dtype=torch.float32)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        super().__init__("test" if if_test else "train", nt, torch.stack((X, Y), dim=-1),
                         reduced_resolution=reduced_resolution, initial_step=initial_step, rollout_steps=rollout_steps)

    def _load_traj(self, b: int, t_start: int, t_end: int) -> torch.Tensor:
        """Both fields of trajectory b over timesteps [t_start, t_end), downsampled: (nx, ny, nt, nc=2)"""
        r = self.reduced_resolution
        states = self._get_file(self.datapath)[f"{b:04d}/data"][t_start:t_end]   # (nt, nx, ny, nc)
        return torch.from_numpy(states[:, ::r, ::r]).permute(1, 2, 0, 3)


class DiffReact2DPDEBench_1StepDataset(_DiffReact2DPDEBench_Base):
    """(initial_step states, next state) samples of all trajectories of the split."""

    def __init__(self, datapath: str, reduced_resolution: int = 1, initial_step: int = 10, if_test: bool = False):
        super().__init__(datapath, if_test, reduced_resolution=reduced_resolution, initial_step=initial_step)


class DiffReact2DPDEBench_AutoRegDataset(_DiffReact2DPDEBench_Base):
    """The first rollout_steps timesteps of each trajectory of the split."""

    def __init__(self, datapath: str, reduced_resolution: int = 1, initial_step: int = 10, if_test: bool = False,
                 rollout_steps: int = 101):
        super().__init__(datapath, if_test, reduced_resolution=reduced_resolution, initial_step=initial_step,
                         rollout_steps=rollout_steps)

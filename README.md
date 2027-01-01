<p align="center">
  <img src="https://raw.githubusercontent.com/kmario23/loglo-fno/main/assets/logo.svg" alt="LOGLO-FNO logo" width="120">
</p>

<h1 align="center">LOGLO-FNO: Efficient Learning of Local and Global Features in Fourier Neural Operators</h1>

<p align="center">
  <a href="https://kmario23.github.io"><b>Marimuthu Kalimuthu</b></a>,
  <a href="https://dholzmueller.github.io"><b>David Holzmüller</b></a>,
  <a href="https://matlog.net"><b>Mathias Niepert</b></a>
</p>

<p align="center">
  Transactions on Machine Learning Research (TMLR), December 2025<br>
  J2C (Journal-to-Conference) Certification, ICLR 2027
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=MQ1dRdHTpi"><img alt="TMLR 12/2025 paper" src="https://img.shields.io/badge/TMLR_12%2F2025-paper-1f6feb"></a>
  <a href="https://openreview.net/forum?id=MQ1dRdHTpi"><img alt="ICLR 2027 J2C Certification" src="https://img.shields.io/badge/ICLR_2027-J2C_Certification-8250df"></a>
  <a href="https://arxiv.org/abs/2504.04260"><img alt="arXiv 2504.04260" src="https://img.shields.io/badge/arXiv-2504.04260-b31b1b"></a>
  <a href="https://kmario23.github.io/loglo-fno/"><img alt="Project page" src="https://img.shields.io/badge/project-page-2da44e"></a>
  <a href="https://kmario23.github.io/loglo-fno/docs"><img alt="Documentation" src="https://img.shields.io/badge/docs-online-2da44e"></a>
  <a href="https://pypi.org/project/loglo-fno/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/loglo-fno"></a>
  <a href="https://github.com/kmario23/loglo-fno/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

LOGLO-FNO predicts the next state of a time-dependent PDE from the current one (or from several previous ones), on 2D or
3D regular grids. It extends the popular [Fourier Neural Operator (FNO)](https://github.com/neuraloperator/neuraloperator)
with a local branch and a high-frequency branch, so that it also learns the small-scale structures that the FNO drops
when it truncates the Fourier modes. This repository is the official PyTorch implementation, with the training and
evaluation code for six PDE datasets.

[Installation](#-installation) | [Quick Start](#-quick-start) | [Datasets](#-datasets) | [Training](#-training) | [Evaluation](#-evaluation) |
[Sample Commands](#-sample-commands) | [Warp](#-faster-spectral-convolutions-with-warp) | [How It Works](#-how-loglo-fno-works) | [Repository Layout](#-repository-layout) | [Citation](#-citation)

## 📦 Installation

To use the model, losses, metrics and datasets in your own code:

```bash
pip install loglo-fno
```

The same with the [faster spectral convolutions in Warp](#-faster-spectral-convolutions-with-warp):

```bash
pip install "loglo-fno[warp]"
```

> [!IMPORTANT]
> The pip package does not contain the training and evaluation scripts and their configs. To train and evaluate, clone
> the repository.

```bash
git clone https://github.com/kmario23/loglo-fno.git
cd loglo-fno
```

Then create the environment, with Python 3.13, PyTorch 2.16 and CUDA 13.2:

```bash
mamba env create -f environment.yml
mamba activate loglofno
```

Or, in an existing environment with PyTorch, install the package from the repository, here with the optional parts:

```bash
pip install -e ".[wandb,warp]"
```

## 🚀 Quick Start

### 2D: one field

```python
import torch
from loglo_fno.model import LOGLO_FNO

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LOGLO_FNO(in_channels=1, out_channels=1, hidden_channels=65, global_modes=40, spatial_dim=2,
                  patch_sizes=(16,), initial_step=1, time_future=1).to(device)

x = torch.randn(4, 128, 128, 1, device=device)       # [batch, nx, ny, channels]: the state at time t
grid = torch.rand(4, 128, 128, 2, device=device)     # [batch, nx, ny, 2]: the coordinates of the grid points
y = model(x, grid)                                   # [4, 128, 128, 1, 1] = [batch, nx, ny, time, channels]: t+1
```

### 3D: five fields and one PDE parameter

```python
import torch
from loglo_fno.model import LOGLO_FNO

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LOGLO_FNO(in_channels=5, out_channels=5, hidden_channels=52, global_modes=12, spatial_dim=3,
                  patch_sizes=((16, 16, 32),), initial_step=1, time_future=1,
                  use_pde_param=True, pde_param_dim=1).to(device)

x = torch.randn(1, 64, 64, 128, 5, device=device)    # [batch, nx, ny, nz, channels]
grid = torch.rand(1, 64, 64, 128, 3, device=device)  # [batch, nx, ny, nz, 3]
pde_param = torch.rand(1, 1, device=device)          # [batch, pde_param_dim]
y = model(x, grid, pde_param)                        # [1, 64, 64, 128, 1, 5]
```

> [!IMPORTANT]
> The grid must fit the model:
> - every spatial size must be divisible by the patch size and, with `use_hfp=True`, by 4,
> - `global_modes` can be at most half of every spatial size.

## 🌊 Datasets

| config | dataset | size | expected path (`dataset.path`) |
|---|---|---|---|
| `cns_turb2d` | 2D compressible Navier-Stokes, turbulent, M = 1.0, from [PDEBench](https://github.com/pdebench/PDEBench) | 88 GB | `data/pdebench/2D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_512_Train.hdf5` |
| `kflow2d` | 2D Kolmogorov flow at Re = 5000, from the [Markov neural operator](https://github.com/neuraloperator/markov_neural_operator) | 3.3 GB | `data/mno/2D_NS_Kolmogorov_Re5000.npy` |
| `wave_gauss2d` | 2D wave equation in a spatially varying medium (Wave-Gauss), from [Poseidon](https://camlab-ethz.github.io/poseidon) | 12 GB | `data/poseidon/Wave-Gauss/{solution_*,c_0}.nc` |
| `ce_rp2d` | 2D compressible Euler four-quadrant Riemann problem (CE-RP), from [Poseidon](https://camlab-ethz.github.io/poseidon) | 69 GB | `data/poseidon/CE-RP/data_*.nc` |
| `diff_react2d` | 2D Diffusion-Reaction, from [PDEBench](https://github.com/pdebench/PDEBench) | 13 GB | `data/pdebench/2D_diff-react_NA_NA.h5` |
| `trl3d` | 3D turbulent radiative layer, from [The Well](https://github.com/PolymathicAI/the_well) | 763 GB | `data/the_well/turbulent_radiative_layer_3D/{train,valid,test}/*.hdf5` |

Put the files there (or symlink `data/`), or pass another location, e.g. `dataset.path=/my/data/file.hdf5`.
The splits are described at the top of each file in `configs/dataset/`.

> [!NOTE]
> Please also cite the datasets that you use. Wave-Gauss and CE-RP are under the CC BY-NC 4.0 license, which does not
> allow commercial use.

### Download

Click on a dataset for its URLs and download commands, and run them in the root of this repository. If a download is
interrupted, run the same command again: `wget -c` continues it.

<details>
<summary><b>cns_turb2d</b> (88 GB)</summary>

One file of the [PDEBench datasets](https://doi.org/10.18419/darus-2986) on DaRUS:

```bash
mkdir -p data/pdebench
wget -c https://darus.uni-stuttgart.de/api/access/datafile/164686 -O data/pdebench/2D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_512_Train.hdf5
```

Check the download (88 GB, so this takes about 3 minutes):

```bash
echo "3f2c7376cde5fb072db0f9814f1c6992  data/pdebench/2D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_512_Train.hdf5" | md5sum -c
```

</details>

<details>
<summary><b>kflow2d</b> (3.3 GB)</summary>

One file of the [Markov neural operator datasets](https://zenodo.org/records/7495555) on Zenodo:

```bash
mkdir -p data/mno
wget -c https://zenodo.org/records/7495555/files/2D_NS_Re5000.npy -O data/mno/2D_NS_Kolmogorov_Re5000.npy
```

Check the download:

```bash
echo "f47cddf489020eb157e77ac1af24fc4d  data/mno/2D_NS_Kolmogorov_Re5000.npy" | md5sum -c
```

If you rename the file, keep the Reynolds number (`Re5000`) in its name, since it is read from there.

</details>

<details>
<summary><b>wave_gauss2d</b> (12 GB)</summary>

Four files of Poseidon's [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss) on Hugging Face:

```bash
mkdir -p data/poseidon/Wave-Gauss
wget -c https://huggingface.co/datasets/camlab-ethz/Wave-Gauss/resolve/main/solution_0.nc -O data/poseidon/Wave-Gauss/solution_0.nc
wget -c https://huggingface.co/datasets/camlab-ethz/Wave-Gauss/resolve/main/solution_1.nc -O data/poseidon/Wave-Gauss/solution_1.nc
wget -c https://huggingface.co/datasets/camlab-ethz/Wave-Gauss/resolve/main/solution_2.nc -O data/poseidon/Wave-Gauss/solution_2.nc
wget -c https://huggingface.co/datasets/camlab-ethz/Wave-Gauss/resolve/main/c_0.nc -O data/poseidon/Wave-Gauss/c_0.nc
```

The files are read directly. A file joined with the `assemble_data.py` of the dataset works too: set `dataset.path` to
this file.

</details>

<details>
<summary><b>ce_rp2d</b> (69 GB)</summary>

The 14 files (4.9 GB each) of Poseidon's [CE-RP](https://huggingface.co/datasets/camlab-ethz/CE-RP) on Hugging Face:

```bash
mkdir -p data/poseidon/CE-RP
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_0.nc -O data/poseidon/CE-RP/data_0.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_1.nc -O data/poseidon/CE-RP/data_1.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_2.nc -O data/poseidon/CE-RP/data_2.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_3.nc -O data/poseidon/CE-RP/data_3.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_4.nc -O data/poseidon/CE-RP/data_4.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_5.nc -O data/poseidon/CE-RP/data_5.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_6.nc -O data/poseidon/CE-RP/data_6.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_7.nc -O data/poseidon/CE-RP/data_7.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_8.nc -O data/poseidon/CE-RP/data_8.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_9.nc -O data/poseidon/CE-RP/data_9.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_10.nc -O data/poseidon/CE-RP/data_10.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_11.nc -O data/poseidon/CE-RP/data_11.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_12.nc -O data/poseidon/CE-RP/data_12.nc
wget -c https://huggingface.co/datasets/camlab-ethz/CE-RP/resolve/main/data_13.nc -O data/poseidon/CE-RP/data_13.nc
```

The files are read directly. A file joined with the `assemble_data.py` of the dataset works too: set `dataset.path` to
this file.

</details>

<details>
<summary><b>diff_react2d</b> (13 GB)</summary>

One file of the [PDEBench datasets](https://doi.org/10.18419/darus-2986) on DaRUS:

```bash
mkdir -p data/pdebench
wget -c https://darus.uni-stuttgart.de/api/access/datafile/133017 -O data/pdebench/2D_diff-react_NA_NA.h5
```

Check the download:

```bash
echo "b8d0b86064193195ddc30c33be5dc949  data/pdebench/2D_diff-react_NA_NA.h5" | md5sum -c
```

</details>

<details>
<summary><b>trl3d</b> (763 GB)</summary>

The Well's [turbulent_radiative_layer_3D](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D) on
Hugging Face, with one file per cooling time in each split. To only evaluate a checkpoint, the test files are enough.

Training (9 files of 68 GB, 610 GB in total):

```bash
mkdir -p data/the_well/turbulent_radiative_layer_3D/train
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_0.03.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_0.03.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_0.06.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_0.06.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_0.10.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_0.10.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_0.18.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_0.18.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_0.32.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_0.32.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_0.56.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_0.56.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_1.00.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_1.00.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_1.78.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_1.78.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/train/turbulent_radiative_layer_tcool_3.16.hdf5 -O data/the_well/turbulent_radiative_layer_3D/train/turbulent_radiative_layer_tcool_3.16.hdf5
```

Validation (9 files of 8.5 GB, 76 GB in total):

```bash
mkdir -p data/the_well/turbulent_radiative_layer_3D/valid
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_0.03.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_0.03.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_0.06.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_0.06.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_0.10.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_0.10.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_0.18.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_0.18.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_0.32.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_0.32.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_0.56.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_0.56.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_1.00.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_1.00.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_1.78.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_1.78.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/valid/turbulent_radiative_layer_tcool_3.16.hdf5 -O data/the_well/turbulent_radiative_layer_3D/valid/turbulent_radiative_layer_tcool_3.16.hdf5
```

Test (9 files of 8.5 GB, 76 GB in total):

```bash
mkdir -p data/the_well/turbulent_radiative_layer_3D/test
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_0.03.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_0.03.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_0.06.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_0.06.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_0.10.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_0.10.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_0.18.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_0.18.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_0.32.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_0.32.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_0.56.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_0.56.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_1.00.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_1.00.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_1.78.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_1.78.hdf5
wget -c https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/resolve/main/data/test/turbulent_radiative_layer_tcool_3.16.hdf5 -O data/the_well/turbulent_radiative_layer_3D/test/turbulent_radiative_layer_tcool_3.16.hdf5
```

</details>

## 🎯 Training

On one GPU:

```bash
python scripts/train.py dataset=kflow2d
```

With other settings than in the config; any field can be changed this way:

```bash
python scripts/train.py dataset=kflow2d optim.lr=1e-3 model.modes=32
```

On several GPUs, here 2, with DistributedDataParallel:

```bash
torchrun --nproc_per_node=2 scripts/train.py dataset=trl3d
```

The commands for the other datasets are under [Sample commands](#-sample-commands).

The shared defaults are in `configs/train.yaml`; `configs/dataset/<name>.yaml` sets the data and what differs per
dataset. `train.batch_size` is the total batch size, split evenly over the GPUs. Every epoch the model is validated and
two checkpoints are kept in `checkpoints/<dataset>/`: `<run_name>.pt` with the lowest validation MSE and
`<run_name>_freq.pt` with the lowest validation frequency error. Datasets with a test split (wave_gauss2d, ce_rp2d and
trl3d) evaluate both on it after training.

> [!WARNING]
> A run overwrites the checkpoints of earlier runs with the same name. Without `run_name`, the name is built from the main
> settings, such as the modes, width, patch size, learning rate and seed. Runs that differ only in another setting, e.g.
> the batch size, get the same name, so set `run_name` for them.

> [!NOTE]
> If the loss becomes NaN, training stops and keeps the checkpoints saved until then. A lower `optim.lr` or gradient
> clipping (`train.grad_clip_value`, `train.grad_clip_norm`) can help.

> [!TIP]
> To log to [Weights & Biases](https://wandb.ai), add `wandb.enabled=true` and, for a team, `wandb.entity=<team>`.

There are two ways of training (the "Train Type" in Table 33 of the paper):

- **1-step**, the default: the model predicts the state at t+1 from the state at t,
- **autoregressive (AR)**, used for diff_react2d: the model gets the first 10 states of a trajectory and predicts the
  other 91 one at a time, with its own predictions as input. The loss is the sum of the MSE of all predicted steps, plus
  the radial binned spectral loss averaged over them, and its gradient flows through the whole rollout. To train on other
  datasets this way, set `train.rollout_steps` to the number of states per trajectory, including the initial ones, and
  reduce the batch size, since GPU memory grows with the number of steps.

## 📈 Evaluation

One-step predictions and autoregressive rollouts of a checkpoint, here of a run with `run_name=kflow`:

```bash
python scripts/evaluate.py checkpoints/kflow2d/kflow.pt
```

Only rollouts, of other lengths than in the config:

```bash
python scripts/evaluate.py checkpoints/kflow2d/kflow.pt --mode rollout "eval.rollout_steps=[6,11,21]"
```

nRMSE (PDEBench) and vRMSE (The Well) of one-step predictions and of autoregressive rollouts; the scores are printed and
written next to the checkpoint. Datasets with a test split (wave_gauss2d, ce_rp2d and trl3d) are evaluated on it, the
others on their held-out trajectories; `--split val` selects the validation split.

> [!NOTE]
> `eval.rollout_steps` counts the initial state, so a rollout of 31 states has 30 predicted steps, numbered 1 to 30. For
> diff_react2d, which starts from 10 initial states, a rollout of 101 states has 91 predicted steps.

`eval.vrmse_time_windows` averages vRMSE over ranges of these steps, with both ends included. For trl3d, the defaults
are the windows `[6, 12]` and `[13, 30]`, as in The Well.

## 📋 Sample Commands

Training with the settings of each config, and evaluation of the checkpoint with the lowest validation MSE.

> [!IMPORTANT]
> [Download](#download) the dataset first, and run the commands in the root of this repository.

> [!WARNING]
> Training again with the same `run_name` overwrites the checkpoints of the earlier run.

> [!TIP]
> With less GPU memory, split the batch over several GPUs: replace `python` by `torchrun --nproc_per_node=2` in the
> training command. Or lower `train.batch_size`; the results can then differ from those in the paper.

> [!TIP]
> With Warp installed, `model.use_warp=true` makes training faster on all datasets except diff_react2d.

### cns_turb2d

One-step training on one GPU (65 GB of GPU memory):

```bash
python scripts/train.py dataset=cns_turb2d run_name=cns
```

Evaluation (1, 5 and 20 predicted steps):

```bash
python scripts/evaluate.py checkpoints/cns_turb2d/cns.pt "eval.rollout_steps=[6,21]"
```

### kflow2d

One-step training on one GPU (66 GB of GPU memory):

```bash
python scripts/train.py dataset=kflow2d run_name=kflow
```

Evaluation (1, 5 and 25 predicted steps):

```bash
python scripts/evaluate.py checkpoints/kflow2d/kflow.pt "eval.rollout_steps=[6,26]"
```

### wave_gauss2d

One-step training on one GPU (31 GB of GPU memory):

```bash
python scripts/train.py dataset=wave_gauss2d run_name=wave_gauss
```

Evaluation (1, 5 and 15 predicted steps):

```bash
python scripts/evaluate.py checkpoints/wave_gauss2d/wave_gauss.pt
```

### ce_rp2d

One-step training on one GPU (66 GB of GPU memory):

```bash
python scripts/train.py dataset=ce_rp2d run_name=ce_rp
```

Evaluation (1, 5, 10, 15 and 20 predicted steps):

```bash
python scripts/evaluate.py checkpoints/ce_rp2d/ce_rp.pt
```

### diff_react2d

Autoregressive training on one GPU (67 GB of GPU memory):

```bash
python scripts/train.py dataset=diff_react2d run_name=diff_react
```

Evaluation (91 predicted steps from the first 10 states):

```bash
python scripts/evaluate.py checkpoints/diff_react2d/diff_react.pt --mode rollout
```

### trl3d

One-step training on two GPUs (54 GB of GPU memory on each):

```bash
torchrun --nproc_per_node=2 scripts/train.py dataset=trl3d run_name=trl
```

Evaluation (1 and 30 predicted steps, on one GPU):

```bash
python scripts/evaluate.py checkpoints/trl3d/trl.pt
```

## ⚡ Faster Spectral Convolutions with Warp

With `model.use_warp=true`, the global and local spectral convolutions run with the [NVIDIA Warp](https://nvidia.github.io/warp/)
kernels in `loglo_fno/warp_spectral.py`. The FFTs (cuFFT) and channel mixing (cuBLAS) are unchanged; Warp replaces the
memory-bound reordering around them (einsum permutes, corner slicing, zero-filled spectra), and the gradients are written
out instead of going through autograd's generic FFT backward. The parameters are the same, so checkpoints work with
both settings, and outputs and gradients agree up to float round-off.

> [!NOTE]
> The Warp convs support float32 and first-order gradients; for other dtypes or double backward (`create_graph=True`), use
> the PyTorch convs.

Expect training steps to be 1.1x to 1.4x faster, depending on the GPU and the dataset. Time per training step on one GPU
(TF32, per-GPU batch size of the configs):

| dataset (batch size x grid) | GPU | PyTorch | Warp | speedup |
|---|---|---|---|---|
| cns_turb2d (64 x 256 x 256) | H100 80GB | 467 ms | 409 ms | 1.14x |
| kflow2d (256 x 128 x 128) | H100 80GB | 483 ms | 418 ms | 1.16x |
| wave_gauss2d (256 x 128 x 128) | H100 80GB | 212 ms | 183 ms | 1.16x |
| ce_rp2d (256 x 128 x 128) | H100 80GB | 485 ms | 419 ms | 1.16x |
| trl3d (8 x 64 x 64 x 128) | H100 80GB | 379 ms | 325 ms | 1.17x |
| cns_turb2d (64 x 256 x 256), patch size 32 x 32 | A100 80GB | 830 ms | 630 ms | 1.32x |
| kflow2d (256 x 128 x 128) | A100 80GB | 970 ms | 709 ms | 1.37x |
| trl3d (8 x 64 x 64 x 128), 16 modes | A100 80GB | 719 ms | 588 ms | 1.22x |

For the small model and batches of diff_react2d, the PyTorch convs are faster.

Training with Warp:

```bash
python scripts/train.py dataset=kflow2d model.use_warp=true
```

Comparison of the gradients and the speed with the PyTorch convs; this needs no data:

```bash
python scripts/check_warp.py dataset=kflow2d
```

> [!IMPORTANT]
> Warp is optional and needs an NVIDIA GPU. `pip install "loglo-fno[warp]"` installs it; for the supported GPUs, drivers
> and CUDA versions, see its page on [PyPI](https://pypi.org/project/warp-lang/) or
> [GitHub](https://github.com/NVIDIA/warp).

## 🧠 How LOGLO-FNO Works

A pointwise MLP lifts the input to `width` hidden channels, `num_layers` LOGLO Fourier layers follow, and a second
pointwise MLP projects the result to the output channels. Every layer sums three branches (Eq. 2 of the paper):

- **global**: a spectral convolution on the whole field that keeps the lowest Fourier modes, as in the FNO,
- **local**: a spectral convolution on non-overlapping patches that keeps all Fourier modes of each patch,
- **high-frequency propagation (HFP)**: a channel MLP on the lifted high-frequency part of the input, i.e. the input minus
  its block means over 4 x 4 (x 4) points (Eq. 4). Each layer passes the output of this branch on to the next one.

Two more parts are only active in training:

- **radial binned spectral loss**: the error in the mid and high radial wavenumber bins is added to the MSE (Eq. 5 and 6);
  to penalize the low bins too, add `"train.radial_binned_spectral_loss_bands=[low,mid,high]"` to the training command,
- **adaptive Gaussian noise**: noise that follows the high-frequency content of the input is added to the input
  (Appendix E).

### Settings

The most important fields of `model` in `configs/train.yaml`:

| field | meaning |
|---|---|
| `width` | number of hidden channels |
| `num_layers` | number of LOGLO Fourier layers |
| `modes` | Fourier modes per axis that the global branch keeps |
| `patch_sizes` | one local branch per entry: a patch size, or one size per axis, e.g. `[[16, 16, 32]]` |
| `use_hfp` | use the high-frequency propagation branch |
| `apply_highfreq_noise`, `noise_scale_factor` | adaptive Gaussian noise on the training inputs, and its scale |
| `use_pde_param` | append the PDE parameters to the input as extra channels |
| `share_local_spectral_convs_across_layers` | use the same local spectral convolution in every layer |

The configs in `configs/dataset/` all have 4 layers and a learning rate that is halved by a step schedule. It starts at
4.4e-3 (`trl3d`: 4.0e-3) with AdamW, and for `diff_react2d` at 8.0e-4 with Adam:

| config | grid | modes (global) | width | patch size | parameters | epochs | batch size | GPU memory for training |
|---|---|---|---|---|---|---|---|---|
| `cns_turb2d` | 256 x 256 | 40 | 65 | 16 x 16 | 109.5 M | 136 | 64 | 65 GB |
| `kflow2d` | 128 x 128 | 40 | 65 | 16 x 16 | 109.5 M | 136 | 256 | 66 GB |
| `wave_gauss2d` | 128 x 128 | 20 | 32 | 16 x 16 | 6.9 M | 136 | 256 | 31 GB |
| `ce_rp2d` | 128 x 128 | 40 | 65 | 16 x 16 | 109.5 M | 136 | 256 | 66 GB |
| `diff_react2d` | 128 x 128 | 10 | 24 | 8 x 8 | 1.0 M | 500 | 8 trajectories | 67 GB |
| `trl3d` | 64 x 64 x 128 | 12 | 52 | 16 x 16 x 32 | 173.1 M | 50 | 16 | 54 GB on each of 2 GPUs |

The hyperparameters behind the results in the paper are in its Table 33.

## 📁 Repository Layout

```
loglo_fno/
  model.py          # LOGLO_FNO and its building blocks (global/local spectral convs, high-frequency propagation)
  warp_spectral.py  # Warp kernels for the spectral convs (model.use_warp=true)
  datasets.py       # one-step and autoregressive datasets of the six benchmarks
  losses.py         # relative L2, radial binned spectral and SPHERE losses
  metrics.py        # nRMSE and vRMSE of one-step predictions and rollouts
  training.py       # one-step and autoregressive training, also with DistributedDataParallel
  utils.py          # seeding, parameter counting, high-frequency input noise, GPU memory tracking
scripts/
  train.py          # training (Hydra)
  evaluate.py       # evaluation of a checkpoint
  check_warp.py     # Warp vs PyTorch spectral convs: gradients and speed
configs/            # Hydra configs: train.yaml and one file per dataset
assets/             # logo
CITATION.cff        # citation metadata, used by GitHub's "Cite this repository"
```

## 📝 Citation

```bibtex
@article{loglo-fno-kalimuthu:2025,
  title={{LOGLO}-{FNO}: Efficient Learning of Local and Global Features in Fourier Neural Operators},
  author={Marimuthu Kalimuthu and David Holzm{\"u}ller and Mathias Niepert},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2025},
  url={https://openreview.net/forum?id=MQ1dRdHTpi},
  note={J2C Certification. Project: https://kmario23.github.io/loglo-fno/, Code: https://github.com/kmario23/loglo-fno}
}
```

## 🙏 Acknowledgments

The authors are thankful for the suggestions and questions of the anonymous reviewers on OpenReview, which have been
helpful in improving the manuscript. We thank Miguel Liu-Schiaffini for the correspondence on NO-LIDK and Julius Berner
for the initial discussions on local convolutions. Furthermore, we thank Artur Petrov Toshev for the insightful
discussions on operator learning and brainstorming ideas in general. Moreover, we thank Julius Herb for the discussions
and feedback on the initial draft. In addition, we thank Makoto Takamoto for the fruitful discussions during the
rebuttal phase. Marimuthu Kalimuthu and Mathias Niepert are funded by Deutsche Forschungsgemeinschaft (DFG, German
Research Foundation) under Germany's Excellence Strategy - EXC 2075 – 390740016. We acknowledge the support of the
Stuttgart Center for Simulation Science (SimTech). The authors thank the International Max Planck Research School for
Intelligent Systems (IMPRS-IS) for supporting Marimuthu Kalimuthu and Mathias Niepert. Last but not least, the authors
gratefully acknowledge the computing time provided to them at the NHR Center NHR4CES at RWTH Aachen University (project
number p0021158). This is funded by the Federal Ministry of Education and Research, and the state governments
participating on the basis of the resolutions of the GWK for national high-performance computing at universities
(<http://www.nhr-verein.de/unsere-partner>).

## 📄 License

MIT, see [LICENSE](https://github.com/kmario23/loglo-fno/blob/main/LICENSE).

## 🔗 Related Projects

- [NeuralOperator](https://github.com/neuraloperator/neuraloperator): PyTorch library for neural operators, with the
  official implementation of the Fourier Neural Operator.
